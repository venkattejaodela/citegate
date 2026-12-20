"""Quality gate checker for Phase 1, Phase 2, and Phase 3 evaluation reports."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals.run_eval import EvalReport

DEFAULT_MIN_FAITHFULNESS = 0.80


class GateThresholds(BaseModel):
    """Minimum quality thresholds enforced by the CI/release gate."""

    model_config = ConfigDict(extra="forbid")

    min_recall_at_5: float = Field(default=0.80, ge=0.0, le=1.0)
    min_citation_validity_rate: float = Field(default=0.98, ge=0.0, le=1.0)
    min_abstention_accuracy: float = Field(default=0.85, ge=0.0, le=1.0)
    min_faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)


class MetricCheckResult(BaseModel):
    """Outcome of checking a single metric against its gate threshold."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    actual: float | None
    threshold: float
    passed: bool


class GateResult(BaseModel):
    """Aggregate quality gate result across all checked metrics."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    checks: list[MetricCheckResult]


def evaluate_gate(report: EvalReport, thresholds: GateThresholds) -> GateResult:
    """Evaluate an EvalReport against GateThresholds."""
    summary = report.summary
    checks: list[MetricCheckResult] = [
        MetricCheckResult(
            metric="recall_at_5",
            actual=summary.recall_at_5,
            threshold=thresholds.min_recall_at_5,
            passed=summary.recall_at_5 >= thresholds.min_recall_at_5,
        ),
        MetricCheckResult(
            metric="citation_validity_rate",
            actual=summary.citation_validity_rate,
            threshold=thresholds.min_citation_validity_rate,
            passed=summary.citation_validity_rate >= thresholds.min_citation_validity_rate,
        ),
        MetricCheckResult(
            metric="abstention_accuracy",
            actual=summary.abstention_accuracy,
            threshold=thresholds.min_abstention_accuracy,
            passed=summary.abstention_accuracy >= thresholds.min_abstention_accuracy,
        ),
    ]

    ragas_scores = summary.ragas_scores or {}
    has_faithfulness = "faithfulness" in ragas_scores
    if thresholds.min_faithfulness is not None or has_faithfulness:
        required_faithfulness = (
            thresholds.min_faithfulness
            if thresholds.min_faithfulness is not None
            else DEFAULT_MIN_FAITHFULNESS
        )
        actual_faithfulness = ragas_scores.get("faithfulness")
        checks.append(
            MetricCheckResult(
                metric="faithfulness",
                actual=actual_faithfulness,
                threshold=required_faithfulness,
                passed=(
                    actual_faithfulness is not None
                    and actual_faithfulness >= required_faithfulness
                ),
            )
        )

    return GateResult(
        passed=all(check.passed for check in checks),
        checks=checks,
    )


def format_gate_table(result: GateResult, report_path: Path) -> str:
    """Format a clean PASS/FAIL summary table for all checked metrics."""
    header = f"{'Metric':<24} | {'Actual':>8} | {'Threshold':>9} | {'Status':<6}"
    divider = "-" * len(header)
    lines = [
        f"Quality Gate Report: {report_path}",
        divider,
        header,
        divider,
    ]
    for check in result.checks:
        actual_str = f"{check.actual:.3f}" if check.actual is not None else "MISSING"
        status_str = "PASS" if check.passed else "FAIL"
        lines.append(
            f"{check.metric:<24} | {actual_str:>8} | {check.threshold:>9.3f} | {status_str:<6}"
        )
    lines.append(divider)
    overall = "PASS" if result.passed else "FAIL"
    lines.append(f"Overall Gate Status: {overall}")
    return "\n".join(lines)


def load_eval_report(report_path: Path) -> EvalReport:
    """Load and validate an EvalReport JSON file."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Evaluation report not found: {report_path}")
    raw_text = report_path.read_text(encoding="utf-8")
    return EvalReport.model_validate_json(raw_text)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for checking an evaluation report against quality thresholds."""
    parser = argparse.ArgumentParser(
        description="Check an evaluation report against quality gate thresholds."
    )
    parser.add_argument(
        "--report",
        type=Path,
        required=True,
        help="Path to the JSON evaluation report.",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=None,
        help="Override minimum recall@5 threshold (default: 0.80).",
    )
    parser.add_argument(
        "--min-citation-validity",
        type=float,
        default=None,
        help="Override minimum citation validity rate threshold (default: 0.98).",
    )
    parser.add_argument(
        "--min-abstention",
        type=float,
        default=None,
        help="Override minimum abstention accuracy threshold (default: 0.85).",
    )
    parser.add_argument(
        "--min-faithfulness",
        type=float,
        default=None,
        help="Minimum RAGAS faithfulness threshold (fails if missing when specified).",
    )
    args = parser.parse_args(argv)

    try:
        defaults = GateThresholds()
        thresholds = GateThresholds(
            min_recall_at_5=(
                args.min_recall if args.min_recall is not None else defaults.min_recall_at_5
            ),
            min_citation_validity_rate=(
                args.min_citation_validity
                if args.min_citation_validity is not None
                else defaults.min_citation_validity_rate
            ),
            min_abstention_accuracy=(
                args.min_abstention
                if args.min_abstention is not None
                else defaults.min_abstention_accuracy
            ),
            min_faithfulness=args.min_faithfulness,
        )
        report = load_eval_report(args.report)
    except (FileNotFoundError, OSError, ValidationError, ValueError) as exc:
        print(f"Quality Gate Error: {exc}", file=sys.stderr)
        return 1

    gate_result = evaluate_gate(report, thresholds)
    print(format_gate_table(gate_result, args.report))
    return 0 if gate_result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
