"""Offline unit tests for evaluation metrics and runner logic."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from google.genai import errors

from evals.run_eval import (
    EvalReport,
    GoldenCase,
    QueryEvalResult,
    _generate_with_retry,
    compute_citation_validity_rate,
    compute_eval_summary,
    compute_percentile,
    compute_query_recall_at_k,
    evaluate_case,
    load_golden_dataset,
    run_evaluation,
)
from rag_app.schemas.documents import DocumentChunk, DocumentMetadata, RetrievedChunk
from rag_app.schemas.generation import Citation, Claim, GeneratedAnswer


def _make_retrieved_chunk(chunk_id: str, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            doc_id="doc_1",
            text=f"Content for {chunk_id}",
            token_count=10,
            content_hash=f"hash_{chunk_id}",
            metadata=DocumentMetadata(source_path="test.md"),
        ),
        score=1.0 / rank,
        rank=rank,
        retriever="dense",
    )


class _FakeRetriever:
    def __init__(self, mapping: dict[str, list[RetrievedChunk]]) -> None:
        self._mapping = mapping

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        chunks = self._mapping.get(query, [])
        return chunks[:top_k] if top_k is not None else chunks


class _FakeGenerator:
    def __init__(self, responses: dict[str, GeneratedAnswer]) -> None:
        self._responses = responses

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        return self._responses[question]


def test_compute_query_recall_at_k() -> None:
    assert compute_query_recall_at_k(["c1", "c2"], ["c3", "c1", "c4", "c2", "c5"], k=5) == 1.0
    assert compute_query_recall_at_k(["c1", "c2"], ["c3", "c1", "c4", "c5", "c6"], k=5) == 0.5
    # Chunk at index 5 (rank 6) must not count for k=5.
    assert compute_query_recall_at_k(["c6"], ["c1", "c2", "c3", "c4", "c5", "c6"], k=5) == 0.0
    assert compute_query_recall_at_k([], ["c1"], k=5) == 1.0


def test_compute_citation_validity_rate_handles_zero_citations() -> None:
    assert compute_citation_validity_rate(0, 0) == 1.0
    assert compute_citation_validity_rate(3, 4) == pytest.approx(0.75)
    assert compute_citation_validity_rate(0, 2) == 0.0


def test_compute_percentile() -> None:
    assert compute_percentile([], 50.0) == 0.0
    assert compute_percentile([42.0], 95.0) == 42.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)
    with pytest.raises(ValueError, match="percentile"):
        compute_percentile([1.0, 2.0], 101.0)


def test_compute_eval_summary_aggregates_metrics() -> None:
    results = [
        QueryEvalResult(
            question="Q1",
            expected_is_answerable=True,
            predicted_is_answerable=True,
            expected_chunk_ids=["c1"],
            retrieved_chunk_ids=["c1", "c2"],
            cited_chunk_ids=["c1", "c999"],
            invalid_cited_chunk_ids=["c999"],
            recall_at_5=1.0,
            abstention_correct=True,
            latency_ms=100.0,
            answer="A1",
        ),
        QueryEvalResult(
            question="Q2",
            expected_is_answerable=True,
            predicted_is_answerable=True,
            expected_chunk_ids=["c3"],
            retrieved_chunk_ids=["c4", "c5"],
            cited_chunk_ids=["c4"],
            invalid_cited_chunk_ids=[],
            recall_at_5=0.0,
            abstention_correct=True,
            latency_ms=200.0,
            answer="A2",
        ),
        QueryEvalResult(
            question="Q3 trap",
            expected_is_answerable=False,
            predicted_is_answerable=True,
            expected_chunk_ids=[],
            retrieved_chunk_ids=["c1"],
            cited_chunk_ids=["c1"],
            invalid_cited_chunk_ids=[],
            recall_at_5=None,
            abstention_correct=False,
            latency_ms=300.0,
            answer="Hallucinated",
        ),
    ]

    summary = compute_eval_summary(results)
    assert summary.total_cases == 3
    assert summary.answerable_cases == 2
    assert summary.unanswerable_cases == 1
    assert summary.recall_at_5 == pytest.approx(0.5)
    assert summary.total_citations == 4
    assert summary.valid_citations == 3
    assert summary.citation_validity_rate == pytest.approx(0.75)
    assert summary.abstention_accuracy == pytest.approx(2.0 / 3.0)
    assert summary.p50_latency_ms == pytest.approx(200.0)
    assert summary.p95_latency_ms == pytest.approx(290.0)


def test_compute_eval_summary_empty() -> None:
    summary = compute_eval_summary([])
    assert summary.total_cases == 0
    assert summary.recall_at_5 == 0.0
    assert summary.citation_validity_rate == 1.0
    assert summary.abstention_accuracy == 0.0
    assert summary.p50_latency_ms == 0.0
    assert summary.p95_latency_ms == 0.0


def test_evaluate_case_and_run_evaluation_offline(tmp_path: Path) -> None:
    dataset_path = tmp_path / "golden.jsonl"
    cases = [
        GoldenCase(
            question="What is Depends?",
            is_answerable=True,
            expected_chunk_ids=["c1"],
            reference_answer="Dependency injection helper.",
        ),
        GoldenCase(
            question="What is Django ORM?",
            is_answerable=False,
            expected_chunk_ids=[],
            reference_answer="",
        ),
    ]
    dataset_path.write_text(
        "\n".join(c.model_dump_json() for c in cases) + "\n",
        encoding="utf-8",
    )

    retriever = _FakeRetriever(
        {
            "What is Depends?": [_make_retrieved_chunk("c1", 1)],
            "What is Django ORM?": [_make_retrieved_chunk("c2", 1)],
        }
    )
    generator = _FakeGenerator(
        {
            "What is Depends?": GeneratedAnswer(
                answer="Depends declares a dependency.",
                is_answerable=True,
                claims=[
                    Claim(
                        statement="Depends declares a dependency.",
                        citations=[Citation(chunk_id="c1", quote="Depends")],
                    )
                ],
            ),
            "What is Django ORM?": GeneratedAnswer(
                answer="Not in the provided documentation.",
                is_answerable=False,
                claims=[],
                abstention_reason="Django is not covered in the FastAPI docs.",
            ),
        }
    )

    single = evaluate_case(cases[0], retriever=retriever, generator=generator, top_k=5)
    assert single.recall_at_5 == 1.0
    assert single.invalid_cited_chunk_ids == []
    assert single.abstention_correct is True

    output_path = tmp_path / "nested" / "reports" / "baseline.json"
    report = run_evaluation(
        dataset_path=dataset_path,
        output_path=output_path,
        top_k=5,
        retriever=retriever,
        generator=generator,
    )
    assert output_path.exists()
    loaded = EvalReport.model_validate_json(output_path.read_text(encoding="utf-8"))
    assert loaded.summary.total_cases == 2
    assert loaded.summary.recall_at_5 == 1.0
    assert loaded.summary.citation_validity_rate == 1.0
    assert loaded.summary.abstention_accuracy == 1.0
    assert report.summary == loaded.summary


def test_golden_dataset_is_valid_and_matches_chunks() -> None:
    dataset_path = Path("evals/golden_dataset.jsonl")
    cases = load_golden_dataset(dataset_path)
    assert len(cases) == 15
    assert sum(1 for c in cases if c.is_answerable) == 12
    assert sum(1 for c in cases if not c.is_answerable) == 3

    chunks_path = Path("data/processed/chunks.jsonl")
    if chunks_path.exists():
        chunk_ids = {
            json.loads(line)["chunk_id"]
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for case in cases:
            if case.is_answerable:
                assert case.expected_chunk_ids
                assert case.reference_answer.strip()
                for cid in case.expected_chunk_ids:
                    assert cid in chunk_ids
            else:
                assert case.expected_chunk_ids == []


class _FlakyGenerator:
    def __init__(self, failures: list[Exception], success: GeneratedAnswer) -> None:
        self._failures = list(failures)
        self._success = success
        self.calls = 0

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        self.calls += 1
        if self._failures:
            raise self._failures.pop(0)
        return self._success


def test_generate_with_retry_retries_429_and_503(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr("evals.run_eval.time.sleep", sleep_calls.append)

    success = GeneratedAnswer(
        answer="Recovered answer.",
        is_answerable=False,
        claims=[],
        abstention_reason="No context.",
    )
    generator = _FlakyGenerator(
        failures=[
            errors.APIError(429, {"error": {"message": "rate limit"}}),
            errors.APIError(503, {"error": {"message": "unavailable"}}),
        ],
        success=success,
    )

    result = _generate_with_retry(generator, "Q?", [], max_retries=3, base_backoff_seconds=10.0)
    assert result == success
    assert generator.calls == 3
    assert sleep_calls == [10.0, 20.0]


def test_generate_with_retry_does_not_retry_non_transient_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr("evals.run_eval.time.sleep", sleep_calls.append)

    success = GeneratedAnswer(
        answer="Unused.",
        is_answerable=False,
        claims=[],
        abstention_reason="No context.",
    )
    generator = _FlakyGenerator(
        failures=[errors.APIError(400, {"error": {"message": "bad request"}})],
        success=success,
    )

    with pytest.raises(errors.APIError) as exc_info:
        _generate_with_retry(generator, "Q?", [], max_retries=3, base_backoff_seconds=10.0)
    assert exc_info.value.code == 400
    assert generator.calls == 1
    assert sleep_calls == []


def test_run_evaluation_delay_and_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr("evals.run_eval.time.sleep", sleep_calls.append)

    dataset_path = tmp_path / "golden.jsonl"
    cases = [
        GoldenCase(question="Q1?", is_answerable=False),
        GoldenCase(question="Q2?", is_answerable=False),
    ]
    dataset_path.write_text(
        "\n".join(c.model_dump_json() for c in cases) + "\n",
        encoding="utf-8",
    )

    retriever = _FakeRetriever({"Q1?": [], "Q2?": []})
    abstain = GeneratedAnswer(
        answer="Cannot answer.",
        is_answerable=False,
        claims=[],
        abstention_reason="No context.",
    )
    generator = _FakeGenerator({"Q1?": abstain, "Q2?": abstain})

    run_evaluation(
        dataset_path=dataset_path,
        output_path=tmp_path / "report.json",
        top_k=5,
        delay_seconds=4.5,
        retriever=retriever,
        generator=generator,
    )

    assert sleep_calls == [4.5]
    stdout = capsys.readouterr().out
    assert "[1/2] Evaluated:" in stdout
    assert "[2/2] Evaluated:" in stdout
