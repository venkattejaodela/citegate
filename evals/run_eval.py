"""Phase 1 baseline evaluation runner and offline metric helpers."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from google.genai import errors
from pydantic import BaseModel, ConfigDict, Field

from rag_app.generation.generator import AnswerGenerator
from rag_app.retrieval.vector_store import ChromaVectorStore
from rag_app.schemas.documents import RetrievedChunk
from rag_app.schemas.generation import GeneratedAnswer
from rag_app.settings import load_settings


class RetrieverProtocol(Protocol):
    """Minimal retrieval interface required by the evaluation runner."""

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Return ranked chunks for a query."""
        ...


class GeneratorProtocol(Protocol):
    """Minimal generation interface required by the evaluation runner."""

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        """Generate a grounded answer for a question."""
        ...


class GoldenCase(BaseModel):
    """Single golden evaluation example loaded from JSONL."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    is_answerable: bool
    expected_chunk_ids: list[str] = Field(default_factory=list)
    reference_answer: str = ""


class QueryEvalResult(BaseModel):
    """Per-query evaluation outcome and diagnostics."""

    model_config = ConfigDict(extra="forbid")

    question: str
    expected_is_answerable: bool
    predicted_is_answerable: bool
    expected_chunk_ids: list[str]
    retrieved_chunk_ids: list[str]
    cited_chunk_ids: list[str]
    invalid_cited_chunk_ids: list[str]
    recall_at_5: float | None = Field(default=None, ge=0.0, le=1.0)
    abstention_correct: bool
    latency_ms: float = Field(ge=0.0)
    answer: str
    abstention_reason: str | None = None


class EvalSummary(BaseModel):
    """Aggregate evaluation metrics across the dataset."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int = Field(ge=0)
    answerable_cases: int = Field(ge=0)
    unanswerable_cases: int = Field(ge=0)
    recall_at_5: float = Field(ge=0.0, le=1.0)
    citation_validity_rate: float = Field(ge=0.0, le=1.0)
    total_citations: int = Field(ge=0)
    valid_citations: int = Field(ge=0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)


class EvalReport(BaseModel):
    """Full JSON evaluation report including summary and per-query results."""

    model_config = ConfigDict(extra="forbid")

    dataset_path: str
    top_k: int = Field(ge=1)
    summary: EvalSummary
    results: list[QueryEvalResult]


def compute_query_recall_at_k(
    expected_chunk_ids: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Compute recall@k for a single query given expected and retrieved chunk IDs."""
    if not expected_chunk_ids:
        return 1.0
    expected_set = set(expected_chunk_ids)
    retrieved_top_k = set(retrieved_chunk_ids[:k])
    hits = len(expected_set & retrieved_top_k)
    return hits / len(expected_set)


def compute_citation_validity_rate(valid_citations: int, total_citations: int) -> float:
    """Compute citation validity rate, returning 1.0 cleanly when total_citations is 0."""
    if total_citations <= 0:
        return 1.0
    return valid_citations / total_citations


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a sequence of numeric values."""
    if not values:
        return 0.0
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must be between 0 and 100, got {percentile}")

    sorted_vals = sorted(float(v) for v in values)
    if len(sorted_vals) == 1:
        return sorted_vals[0]

    rank = (percentile / 100.0) * (len(sorted_vals) - 1)
    lower_idx = math.floor(rank)
    upper_idx = math.ceil(rank)
    if lower_idx == upper_idx:
        return sorted_vals[lower_idx]

    weight = rank - lower_idx
    return sorted_vals[lower_idx] * (1.0 - weight) + sorted_vals[upper_idx] * weight


def compute_eval_summary(results: Sequence[QueryEvalResult]) -> EvalSummary:
    """Aggregate per-query evaluation results into summary metrics."""
    total_cases = len(results)
    answerable_recalls = [
        r.recall_at_5
        for r in results
        if r.expected_is_answerable and r.recall_at_5 is not None
    ]
    answerable_cases = sum(1 for r in results if r.expected_is_answerable)
    unanswerable_cases = total_cases - answerable_cases

    recall_at_5 = (
        sum(answerable_recalls) / len(answerable_recalls)
        if answerable_recalls
        else 0.0
    )

    total_citations = sum(len(r.cited_chunk_ids) for r in results)
    invalid_citations = sum(len(r.invalid_cited_chunk_ids) for r in results)
    valid_citations = total_citations - invalid_citations
    citation_validity_rate = compute_citation_validity_rate(valid_citations, total_citations)

    abstention_accuracy = (
        sum(1 for r in results if r.abstention_correct) / total_cases
        if total_cases > 0
        else 0.0
    )

    latencies = [r.latency_ms for r in results]
    p50_latency_ms = compute_percentile(latencies, 50.0)
    p95_latency_ms = compute_percentile(latencies, 95.0)

    return EvalSummary(
        total_cases=total_cases,
        answerable_cases=answerable_cases,
        unanswerable_cases=unanswerable_cases,
        recall_at_5=recall_at_5,
        citation_validity_rate=citation_validity_rate,
        total_citations=total_citations,
        valid_citations=valid_citations,
        abstention_accuracy=abstention_accuracy,
        p50_latency_ms=p50_latency_ms,
        p95_latency_ms=p95_latency_ms,
    )


def load_golden_dataset(dataset_path: Path) -> list[GoldenCase]:
    """Load and validate golden evaluation cases from a JSONL file."""
    cases: list[GoldenCase] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                cases.append(GoldenCase.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(
                    f"Invalid golden dataset entry at {dataset_path}:{line_num}: {exc}"
                ) from exc
    return cases


_RETRYABLE_STATUS_CODES = frozenset({429, 503})


def _generate_with_retry(
    generator: GeneratorProtocol,
    question: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    max_retries: int = 3,
    base_backoff_seconds: float = 10.0,
) -> GeneratedAnswer:
    """Call generator.generate with exponential backoff on transient 429/503 API errors."""
    for attempt in range(max_retries + 1):
        try:
            return generator.generate(question, retrieved_chunks)
        except errors.APIError as exc:
            if exc.code not in _RETRYABLE_STATUS_CODES or attempt >= max_retries:
                raise
            wait_seconds = base_backoff_seconds * (2**attempt)
            print(
                f"Transient APIError {exc.code}; retrying in {wait_seconds:.1f}s "
                f"(attempt {attempt + 1}/{max_retries})..."
            )
            time.sleep(wait_seconds)
    raise RuntimeError("Unreachable retry loop exit.")  # pragma: no cover


def evaluate_case(
    case: GoldenCase,
    retriever: RetrieverProtocol,
    generator: GeneratorProtocol,
    top_k: int = 5,
) -> QueryEvalResult:
    """Run retrieval and generation for a single golden case and score it."""
    start = time.perf_counter()
    retrieved_chunks = retriever.search(case.question, top_k=top_k)
    generated = _generate_with_retry(generator, case.question, retrieved_chunks)
    latency_ms = (time.perf_counter() - start) * 1000.0

    retrieved_ids = [item.chunk.chunk_id for item in retrieved_chunks]
    retrieved_id_set = set(retrieved_ids)

    cited_ids = [
        citation.chunk_id
        for claim in generated.claims
        for citation in claim.citations
    ]
    invalid_cited_ids = [cid for cid in cited_ids if cid not in retrieved_id_set]

    recall_at_5 = (
        compute_query_recall_at_k(case.expected_chunk_ids, retrieved_ids, k=5)
        if case.is_answerable
        else None
    )

    return QueryEvalResult(
        question=case.question,
        expected_is_answerable=case.is_answerable,
        predicted_is_answerable=generated.is_answerable,
        expected_chunk_ids=case.expected_chunk_ids,
        retrieved_chunk_ids=retrieved_ids,
        cited_chunk_ids=cited_ids,
        invalid_cited_chunk_ids=invalid_cited_ids,
        recall_at_5=recall_at_5,
        abstention_correct=(generated.is_answerable == case.is_answerable),
        latency_ms=latency_ms,
        answer=generated.answer,
        abstention_reason=generated.abstention_reason,
    )


def run_evaluation(
    dataset_path: Path,
    output_path: Path,
    *,
    top_k: int | None = None,
    delay_seconds: float = 0.0,
    retriever: RetrieverProtocol | None = None,
    generator: GeneratorProtocol | None = None,
) -> EvalReport:
    """Run the Phase 1 evaluation pipeline and write the JSON report."""
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative")

    settings = load_settings()
    resolved_top_k = top_k if top_k is not None else settings.pipeline.retrieval.top_k

    resolved_retriever: RetrieverProtocol = (
        retriever
        if retriever is not None
        else ChromaVectorStore(
            persist_directory=settings.pipeline.vector_store.persist_directory,
            collection_name=settings.pipeline.vector_store.collection_name,
            embeddings_config=settings.pipeline.embeddings,
            retrieval_config=settings.pipeline.retrieval,
        )
    )
    resolved_generator: GeneratorProtocol = (
        generator if generator is not None else AnswerGenerator(settings=settings)
    )

    cases = load_golden_dataset(dataset_path)
    results: list[QueryEvalResult] = []
    total_cases = len(cases)
    for idx, case in enumerate(cases, start=1):
        result = evaluate_case(
            case,
            retriever=resolved_retriever,
            generator=resolved_generator,
            top_k=resolved_top_k,
        )
        results.append(result)
        print(
            f"[{idx}/{total_cases}] Evaluated: {case.question[:60]} "
            f"(answerable={result.predicted_is_answerable}, {result.latency_ms:.0f}ms)"
        )
        if delay_seconds > 0 and idx < total_cases:
            time.sleep(delay_seconds)
    summary = compute_eval_summary(results)
    report = EvalReport(
        dataset_path=str(dataset_path),
        top_k=resolved_top_k,
        summary=summary,
        results=results,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Phase 1 baseline evaluation."""
    parser = argparse.ArgumentParser(description="Run Phase 1 RAG baseline evaluation.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/golden_dataset.jsonl"),
        help="Path to the golden evaluation JSONL file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/reports/phase1_baseline.json"),
        help="Path to write the JSON evaluation report.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override retrieval top_k from configs/pipeline.yaml.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=4.5,
        help="Seconds to pause between queries (default: 4.5 for Gemini Free Tier 15 RPM).",
    )
    args = parser.parse_args(argv)

    report = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        top_k=args.top_k,
        delay_seconds=args.delay_seconds,
    )
    s = report.summary
    print(
        f"Evaluated {s.total_cases} cases "
        f"(answerable={s.answerable_cases}, unanswerable={s.unanswerable_cases}): "
        f"recall@5={s.recall_at_5:.3f}, "
        f"citation_validity={s.citation_validity_rate:.3f}, "
        f"abstention_accuracy={s.abstention_accuracy:.3f}, "
        f"p50={s.p50_latency_ms:.1f}ms, p95={s.p95_latency_ms:.1f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
