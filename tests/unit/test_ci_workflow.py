"""Unit tests for the GitHub Actions CI merge gate workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

WORKFLOW_PATH = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "rag-eval-gate.yml"
)


def _load_workflow() -> dict[Any, Any]:
    assert WORKFLOW_PATH.is_file(), f"Missing CI workflow file: {WORKFLOW_PATH}"
    parsed = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    return parsed


def test_ci_workflow_triggers() -> None:
    """Verify push, pull_request (to main), and workflow_dispatch triggers are configured."""
    workflow = _load_workflow()
    triggers = workflow.get("on") or workflow.get(True)
    assert isinstance(triggers, dict)

    assert "push" in triggers
    assert "pull_request" in triggers
    assert "workflow_dispatch" in triggers
    assert "main" in triggers["push"]["branches"]
    assert "main" in triggers["pull_request"]["branches"]


def test_ci_workflow_quality_gate_commands() -> None:
    """Verify the workflow runs ruff check, pytest, and evals.check_gate in order."""
    workflow = _load_workflow()
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict) and jobs

    all_runs: list[str] = []
    for job in jobs.values():
        assert isinstance(job, dict)
        for step in job.get("steps", []):
            if isinstance(step, dict) and "run" in step:
                all_runs.append(str(step["run"]))

    joined = "\n".join(all_runs)
    assert "uv sync --frozen --dev" in joined
    assert "ruff check" in joined
    assert "pytest" in joined
    assert "evals.check_gate" in joined

    ruff_idx = next(i for i, cmd in enumerate(all_runs) if "ruff check" in cmd)
    pytest_idx = next(i for i, cmd in enumerate(all_runs) if "pytest" in cmd)
    gate_idx = next(i for i, cmd in enumerate(all_runs) if "evals.check_gate" in cmd)
    assert ruff_idx < pytest_idx < gate_idx
