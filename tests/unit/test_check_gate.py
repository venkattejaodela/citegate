"""Offline unit tests for evals/check_gate.py and RAGAS sample building."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.check_gate import GateThresholds
from evals.check_gate import main as check_gate_main
from evals.run_eval import (
    EvalReport,
    EvalSummary,
    RagasEvalRecord,
    build_ragas_samples,
)


def _make_report(
    *,
    recall_at_5: float = 0.85,
    citation_validity_rate: float = 1.0,
    abstention_accuracy: float = 0.90,
    ragas_scores: dict[str, float] | None = None,
) -> EvalReport:
    summary = EvalSummary(
        total_cases=15,
        answerable_cases=12,
        unanswerable_cases=3,
        recall_at_5=recall_at_5,
        citation_validity_rate=citation_validity_rate,
        total_citations=20,
        valid_citations=int(round(20 * citation_validity_rate)),
        abstention_accuracy=abstention_accuracy,
        p50_latency_ms=100.0,
        p95_latency_ms=250.0,
        ragas_scores=ragas_scores,
    )
    return EvalReport(
        dataset_path="evals/golden_dataset.jsonl",
        top_k=5,
        mode="hybrid",
        summary=summary,
        results=[],
    )


def _write_report(path: Path, report: EvalReport) -> Path:
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path


def test_gate_thresholds_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        GateThresholds.model_validate({"unknown_field": 0.5})


def test_check_gate_all_thresholds_passing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_path = _write_report(tmp_path / "report.json", _make_report())
    exit_code = check_gate_main(["--report", str(report_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "PASS" in captured.out
    assert "Overall Gate Status: PASS" in captured.out


@pytest.mark.parametrize(
    ("overrides", "failed_metric"),
    [
        ({"recall_at_5": 0.70}, "recall_at_5"),
        ({"citation_validity_rate": 0.95}, "citation_validity_rate"),
        ({"abstention_accuracy": 0.80}, "abstention_accuracy"),
    ],
)
def test_check_gate_fails_when_core_metric_below_threshold(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    overrides: dict[str, float],
    failed_metric: str,
) -> None:
    report_path = _write_report(tmp_path / "report.json", _make_report(**overrides))
    exit_code = check_gate_main(["--report", str(report_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert failed_metric in captured.out
    assert "FAIL" in captured.out
    assert "Overall Gate Status: FAIL" in captured.out


def test_check_gate_cli_overrides(tmp_path: Path) -> None:
    report_path = _write_report(
        tmp_path / "report.json",
        _make_report(recall_at_5=0.75, citation_validity_rate=0.95, abstention_accuracy=0.80),
    )
    exit_code = check_gate_main(
        [
            "--report",
            str(report_path),
            "--min-recall",
            "0.75",
            "--min-citation-validity",
            "0.95",
            "--min-abstention",
            "0.80",
        ]
    )
    assert exit_code == 0


def test_check_gate_ragas_faithfulness_passes_and_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    passing_path = _write_report(
        tmp_path / "passing_ragas.json",
        _make_report(ragas_scores={"faithfulness": 0.88}),
    )
    assert (
        check_gate_main(["--report", str(passing_path), "--min-faithfulness", "0.85"])
        == 0
    )

    failing_path = _write_report(
        tmp_path / "failing_ragas.json",
        _make_report(ragas_scores={"faithfulness": 0.72}),
    )
    assert (
        check_gate_main(["--report", str(failing_path), "--min-faithfulness", "0.80"])
        == 1
    )
    captured = capsys.readouterr()
    assert "faithfulness" in captured.out
    assert "Overall Gate Status: FAIL" in captured.out


def test_check_gate_fails_when_faithfulness_required_but_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_path = _write_report(tmp_path / "no_ragas.json", _make_report(ragas_scores=None))
    exit_code = check_gate_main(["--report", str(report_path), "--min-faithfulness", "0.80"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "MISSING" in captured.out
    assert "Overall Gate Status: FAIL" in captured.out


def test_check_gate_missing_or_malformed_report_returns_one(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    assert check_gate_main(["--report", str(missing_path)]) == 1

    malformed_path = tmp_path / "malformed.json"
    malformed_path.write_text("{not valid json", encoding="utf-8")
    assert check_gate_main(["--report", str(malformed_path)]) == 1

    captured = capsys.readouterr()
    assert "Quality Gate Error:" in captured.err


def test_build_ragas_samples_offline_filters_unanswerable_and_maps_fields() -> None:
    records = [
        RagasEvalRecord(
            question="What is FastAPI?",
            answer="FastAPI is a modern web framework.",
            retrieved_contexts=["FastAPI is a modern, fast web framework for Python."],
            reference_answer="FastAPI is a Python web framework.",
            expected_is_answerable=True,
        ),
        RagasEvalRecord(
            question="What is the secret password?",
            answer="I cannot answer this based on the provided documents.",
            retrieved_contexts=["Unrelated chunk text."],
            reference_answer="",
            expected_is_answerable=False,
        ),
    ]

    samples = build_ragas_samples(records)

    assert len(samples) == 1
    sample = samples[0]
    assert sample.user_input == "What is FastAPI?"
    assert sample.response == "FastAPI is a modern web framework."
    assert sample.retrieved_contexts == [
        "FastAPI is a modern, fast web framework for Python."
    ]
    assert sample.reference == "FastAPI is a Python web framework."
