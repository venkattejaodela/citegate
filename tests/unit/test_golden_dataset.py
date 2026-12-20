"""Integrity and schema validation tests for the golden evaluation dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.run_eval import load_golden_dataset

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GOLDEN_DATASET_PATH = _REPO_ROOT / "evals" / "golden_dataset.jsonl"
_PROCESSED_CHUNKS_PATH = _REPO_ROOT / "data" / "processed" / "chunks.jsonl"


def test_golden_dataset_size_uniqueness_and_trap_ratio() -> None:
    """Verify dataset has >= 50 cases, unique questions, and 15-25% unanswerable traps."""
    cases = load_golden_dataset(_GOLDEN_DATASET_PATH)

    assert len(cases) >= 50

    questions = [case.question for case in cases]
    assert len(questions) == len(set(questions)), "Duplicate questions found in golden dataset"

    unanswerable_cases = [case for case in cases if not case.is_answerable]
    trap_ratio = len(unanswerable_cases) / len(cases)
    assert 0.15 <= trap_ratio <= 0.25, (
        f"Expected 15-25% unanswerable traps, got {len(unanswerable_cases)}/{len(cases)} "
        f"({trap_ratio:.1%})"
    )


def test_golden_dataset_answerable_and_trap_fields() -> None:
    """Verify answerable cases have expected chunks/reference answers and traps have none."""
    cases = load_golden_dataset(_GOLDEN_DATASET_PATH)

    for case in cases:
        if case.is_answerable:
            assert case.expected_chunk_ids, (
                f"Answerable case missing expected_chunk_ids: {case.question}"
            )
            assert case.reference_answer.strip(), (
                f"Answerable case missing reference_answer: {case.question}"
            )
        else:
            assert case.expected_chunk_ids == [], (
                f"Unanswerable case must have empty expected_chunk_ids: {case.question}"
            )


def test_golden_dataset_expected_chunk_ids_exist_in_processed_chunks() -> None:
    """Verify every expected_chunk_id exists in data/processed/chunks.jsonl when present."""
    if not _PROCESSED_CHUNKS_PATH.exists():
        pytest.skip("data/processed/chunks.jsonl is not present in this environment")

    chunk_ids = {
        json.loads(line)["chunk_id"]
        for line in _PROCESSED_CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    cases = load_golden_dataset(_GOLDEN_DATASET_PATH)

    missing: list[tuple[str, str]] = []
    for case in cases:
        if not case.is_answerable:
            continue
        for chunk_id in case.expected_chunk_ids:
            if chunk_id not in chunk_ids:
                missing.append((case.question, chunk_id))

    assert not missing, f"Missing expected_chunk_ids in chunks.jsonl: {missing}"
