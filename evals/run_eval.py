"""Phase 1 & Phase 2 evaluation runner, offline metrics, and comparison helpers."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from google.genai import errors
from pydantic import BaseModel, ConfigDict, Field

from rag_app.generation.generator import AnswerGenerator
from rag_app.orchestration.graph import RAGPipeline, RerankerProtocol
from rag_app.retrieval.bm25_store import BM25Store
from rag_app.retrieval.hybrid import HybridRetriever
from rag_app.retrieval.reranker import CrossEncoderReranker
from rag_app.retrieval.vector_store import ChromaVectorStore
from rag_app.schemas.documents import RetrievedChunk
from rag_app.schemas.generation import GeneratedAnswer
from rag_app.settings import AppSettings, load_settings

if TYPE_CHECKING:
    from ragas.dataset_schema import SingleTurnSample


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
    evidence_sufficient: bool | None = None
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)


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
    evidence_gate_short_circuits: int = Field(default=0, ge=0)
    stage_avg_latencies_ms: dict[str, float] = Field(default_factory=dict)
    ragas_scores: dict[str, float] | None = None


class EvalReport(BaseModel):
    """Full JSON evaluation report including summary and per-query results."""

    model_config = ConfigDict(extra="forbid")

    dataset_path: str
    top_k: int = Field(ge=1)
    mode: Literal["baseline", "hybrid"] = "baseline"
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
    evidence_gate_short_circuits = sum(
        1 for r in results if r.evidence_sufficient is False
    )

    stage_totals: dict[str, float] = {}
    stage_counts: dict[str, int] = {}
    for r in results:
        for stage_name, duration_ms in r.stage_timings_ms.items():
            stage_totals[stage_name] = stage_totals.get(stage_name, 0.0) + duration_ms
            stage_counts[stage_name] = stage_counts.get(stage_name, 0) + 1
    stage_avg_latencies_ms = {
        stage_name: stage_totals[stage_name] / stage_counts[stage_name]
        for stage_name in sorted(stage_totals)
    }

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
        evidence_gate_short_circuits=evidence_gate_short_circuits,
        stage_avg_latencies_ms=stage_avg_latencies_ms,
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


class _RetryGeneratorAdapter:
    """Wraps a GeneratorProtocol with transient 429/503 exponential backoff."""

    def __init__(
        self,
        generator: GeneratorProtocol,
        *,
        max_retries: int = 3,
        base_backoff_seconds: float = 10.0,
    ) -> None:
        self._generator = generator
        self._max_retries = max_retries
        self._base_backoff_seconds = base_backoff_seconds

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        return _generate_with_retry(
            self._generator,
            question,
            retrieved_chunks,
            max_retries=self._max_retries,
            base_backoff_seconds=self._base_backoff_seconds,
        )


def _build_query_eval_result(
    case: GoldenCase,
    *,
    retrieved_chunks: Sequence[RetrievedChunk],
    generated: GeneratedAnswer,
    latency_ms: float,
    evidence_sufficient: bool | None = None,
    stage_timings_ms: dict[str, float] | None = None,
) -> QueryEvalResult:
    """Score a single evaluated case and construct QueryEvalResult."""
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
        evidence_sufficient=evidence_sufficient,
        stage_timings_ms=stage_timings_ms or {},
    )


class RagasEvalRecord(BaseModel):
    """Evaluated answerable case paired with retrieved chunk texts for RAGAS."""

    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str
    retrieved_contexts: list[str]
    reference_answer: str = ""
    expected_is_answerable: bool = True


def build_ragas_samples(
    records: Sequence[RagasEvalRecord],
) -> list[SingleTurnSample]:
    """Build RAGAS SingleTurnSample objects from answerable evaluated cases."""
    from ragas.dataset_schema import SingleTurnSample

    samples: list[SingleTurnSample] = []
    for record in records:
        if not record.expected_is_answerable:
            continue
        samples.append(
            SingleTurnSample(
                user_input=record.question,
                response=record.answer,
                retrieved_contexts=list(record.retrieved_contexts),
                reference=record.reference_answer,
            )
        )
    return samples


def evaluate_with_ragas(
    samples: Sequence[SingleTurnSample],
    *,
    settings: AppSettings | None = None,
    model_name: str | None = None,
    llm: Any | None = None,
) -> dict[str, float]:
    """Score RAGAS SingleTurnSample objects using Faithfulness and ContextPrecision."""
    if not samples:
        return {}

    from google import genai
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecisionWithReference, Faithfulness

    resolved_llm = llm
    if resolved_llm is None:
        resolved_settings = settings or load_settings()
        resolved_model = model_name or resolved_settings.pipeline.generation.model_name
        client = genai.Client(api_key=resolved_settings.gemini_api_key)
        resolved_llm = llm_factory(
            model=resolved_model,
            provider="google",
            client=client,
        )

    metrics = [
        Faithfulness(llm=resolved_llm),
        ContextPrecisionWithReference(llm=resolved_llm),
    ]
    dataset = EvaluationDataset(samples=list(samples))
    ragas_result = evaluate(dataset=dataset, metrics=metrics)

    raw_scores = getattr(ragas_result, "scores", None)
    if isinstance(raw_scores, list) and raw_scores:
        metric_totals: dict[str, float] = {}
        metric_counts: dict[str, int] = {}
        for row in raw_scores:
            if not isinstance(row, dict):
                continue
            for key, value in row.items():
                if isinstance(value, (int, float)) and not math.isnan(float(value)):
                    metric_totals[key] = metric_totals.get(key, 0.0) + float(value)
                    metric_counts[key] = metric_counts.get(key, 0) + 1
        return {
            key: metric_totals[key] / metric_counts[key]
            for key in sorted(metric_totals)
            if metric_counts[key] > 0
        }

    df = ragas_result.to_pandas()
    averages: dict[str, float] = {}
    for col in df.select_dtypes(include="number").columns:
        mean_val = float(df[col].mean())
        if not math.isnan(mean_val):
            averages[str(col)] = mean_val
    return averages


def _evaluate_case_with_contexts(
    case: GoldenCase,
    retriever: RetrieverProtocol,
    generator: GeneratorProtocol,
    top_k: int = 5,
) -> tuple[QueryEvalResult, list[str]]:
    """Run baseline retrieval and generation, returning result and chunk texts."""
    start = time.perf_counter()
    retrieved_chunks = retriever.search(case.question, top_k=top_k)
    generated = _generate_with_retry(generator, case.question, retrieved_chunks)
    latency_ms = (time.perf_counter() - start) * 1000.0
    result = _build_query_eval_result(
        case,
        retrieved_chunks=retrieved_chunks,
        generated=generated,
        latency_ms=latency_ms,
    )
    return result, [item.chunk.text for item in retrieved_chunks]


def evaluate_case(
    case: GoldenCase,
    retriever: RetrieverProtocol,
    generator: GeneratorProtocol,
    top_k: int = 5,
) -> QueryEvalResult:
    """Run baseline retrieval and generation for a single golden case and score it."""
    result, _ = _evaluate_case_with_contexts(
        case,
        retriever=retriever,
        generator=generator,
        top_k=top_k,
    )
    return result


def _evaluate_case_hybrid_with_contexts(
    case: GoldenCase,
    pipeline: RAGPipeline,
    top_k: int = 5,
) -> tuple[QueryEvalResult, list[str]]:
    """Run Phase 2 RAGPipeline, returning result and reranked chunk texts."""
    start = time.perf_counter()
    state = pipeline.run(case.question, top_k=top_k)
    latency_ms = (time.perf_counter() - start) * 1000.0

    final_answer = state["final_answer"]
    if final_answer is None:
        raise RuntimeError("RAGPipeline completed without producing a final_answer.")

    reranked = state["reranked_chunks"]
    result = _build_query_eval_result(
        case,
        retrieved_chunks=reranked,
        generated=final_answer,
        latency_ms=latency_ms,
        evidence_sufficient=state["evidence_sufficient"],
        stage_timings_ms=dict(state["stage_timings_ms"]),
    )
    return result, [item.chunk.text for item in reranked]


def evaluate_case_hybrid(
    case: GoldenCase,
    pipeline: RAGPipeline,
    top_k: int = 5,
) -> QueryEvalResult:
    """Run Phase 2 RAGPipeline for a single golden case and score it."""
    result, _ = _evaluate_case_hybrid_with_contexts(
        case,
        pipeline=pipeline,
        top_k=top_k,
    )
    return result


def run_evaluation(
    dataset_path: Path,
    output_path: Path,
    *,
    mode: Literal["baseline", "hybrid"] = "baseline",
    top_k: int | None = None,
    delay_seconds: float = 0.0,
    with_ragas: bool = False,
    retriever: RetrieverProtocol | None = None,
    reranker: RerankerProtocol | None = None,
    generator: GeneratorProtocol | None = None,
    pipeline: RAGPipeline | None = None,
    ragas_evaluator: Callable[[Sequence[Any]], dict[str, float]] | None = None,
) -> EvalReport:
    """Run the Phase 1 or Phase 2 evaluation pipeline and write the JSON report."""
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative")

    settings = load_settings()
    resolved_top_k = top_k if top_k is not None else settings.pipeline.retrieval.top_k

    resolved_pipeline: RAGPipeline | None = pipeline
    resolved_retriever: RetrieverProtocol | None = retriever
    resolved_generator: GeneratorProtocol | None = generator

    if mode == "hybrid":
        if resolved_pipeline is None:
            if resolved_retriever is None:
                dense_store = ChromaVectorStore(
                    persist_directory=settings.pipeline.vector_store.persist_directory,
                    collection_name=settings.pipeline.vector_store.collection_name,
                    embeddings_config=settings.pipeline.embeddings,
                    retrieval_config=settings.pipeline.retrieval,
                )
                bm25_store = BM25Store.from_jsonl(
                    jsonl_path=settings.pipeline.retrieval.chunks_jsonl_path,
                    retrieval_config=settings.pipeline.retrieval,
                )
                resolved_retriever = HybridRetriever(
                    vector_store=dense_store,
                    bm25_store=bm25_store,
                    retrieval_config=settings.pipeline.retrieval,
                )
            resolved_reranker: RerankerProtocol = (
                reranker
                if reranker is not None
                else CrossEncoderReranker(reranker_config=settings.pipeline.reranker)
            )
            base_generator: GeneratorProtocol = (
                resolved_generator
                if resolved_generator is not None
                else AnswerGenerator(settings=settings)
            )
            resolved_pipeline = RAGPipeline(
                retriever=resolved_retriever,
                reranker=resolved_reranker,
                generator=_RetryGeneratorAdapter(base_generator),
                config=settings.pipeline,
            )
    else:
        if resolved_retriever is None:
            resolved_retriever = ChromaVectorStore(
                persist_directory=settings.pipeline.vector_store.persist_directory,
                collection_name=settings.pipeline.vector_store.collection_name,
                embeddings_config=settings.pipeline.embeddings,
                retrieval_config=settings.pipeline.retrieval,
            )
        if resolved_generator is None:
            resolved_generator = AnswerGenerator(settings=settings)

    cases = load_golden_dataset(dataset_path)
    results: list[QueryEvalResult] = []
    ragas_records: list[RagasEvalRecord] = []
    total_cases = len(cases)
    for idx, case in enumerate(cases, start=1):
        if mode == "hybrid":
            assert resolved_pipeline is not None
            result, retrieved_texts = _evaluate_case_hybrid_with_contexts(
                case,
                pipeline=resolved_pipeline,
                top_k=resolved_top_k,
            )
        else:
            assert resolved_retriever is not None
            assert resolved_generator is not None
            result, retrieved_texts = _evaluate_case_with_contexts(
                case,
                retriever=resolved_retriever,
                generator=resolved_generator,
                top_k=resolved_top_k,
            )
        results.append(result)
        if with_ragas and case.is_answerable:
            ragas_records.append(
                RagasEvalRecord(
                    question=case.question,
                    answer=result.answer,
                    retrieved_contexts=retrieved_texts,
                    reference_answer=case.reference_answer,
                    expected_is_answerable=case.is_answerable,
                )
            )
        print(
            f"[{idx}/{total_cases}] Evaluated: {case.question[:60]} "
            f"(answerable={result.predicted_is_answerable}, {result.latency_ms:.0f}ms)"
        )
        should_sleep = (
            delay_seconds > 0
            and idx < total_cases
            and result.evidence_sufficient is not False
        )
        if should_sleep:
            time.sleep(delay_seconds)

    summary = compute_eval_summary(results)
    if with_ragas:
        samples = build_ragas_samples(ragas_records)
        if ragas_evaluator is not None:
            summary.ragas_scores = ragas_evaluator(samples)
        else:
            summary.ragas_scores = evaluate_with_ragas(samples, settings=settings)

    report = EvalReport(
        dataset_path=str(dataset_path),
        top_k=resolved_top_k,
        mode=mode,
        summary=summary,
        results=results,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def format_comparison_table(baseline: EvalReport, current: EvalReport) -> str:
    """Format a side-by-side Phase 1 vs. Phase 2 comparison table."""
    b = baseline.summary
    c = current.summary
    rows: list[tuple[str, str, str, str]] = [
        (
            "Recall@5",
            f"{b.recall_at_5:.3f}",
            f"{c.recall_at_5:.3f}",
            f"{c.recall_at_5 - b.recall_at_5:+.3f}",
        ),
        (
            "Citation Validity",
            f"{b.citation_validity_rate:.3f}",
            f"{c.citation_validity_rate:.3f}",
            f"{c.citation_validity_rate - b.citation_validity_rate:+.3f}",
        ),
        (
            "Abstention Accuracy",
            f"{b.abstention_accuracy:.3f}",
            f"{c.abstention_accuracy:.3f}",
            f"{c.abstention_accuracy - b.abstention_accuracy:+.3f}",
        ),
        (
            "p50 Latency (ms)",
            f"{b.p50_latency_ms:.1f}",
            f"{c.p50_latency_ms:.1f}",
            f"{c.p50_latency_ms - b.p50_latency_ms:+.1f}",
        ),
        (
            "p95 Latency (ms)",
            f"{b.p95_latency_ms:.1f}",
            f"{c.p95_latency_ms:.1f}",
            f"{c.p95_latency_ms - b.p95_latency_ms:+.1f}",
        ),
        (
            "Gate Short-Circuits",
            f"{b.evidence_gate_short_circuits}",
            f"{c.evidence_gate_short_circuits}",
            f"{c.evidence_gate_short_circuits - b.evidence_gate_short_circuits:+d}",
        ),
    ]
    header = (
        f"{'Metric':<22} | {baseline.mode:<10} | {current.mode:<10} | {'Delta':>10}"
    )
    divider = "-" * len(header)
    lines = [
        "",
        "Phase Comparison",
        divider,
        header,
        divider,
    ]
    for metric, base_val, curr_val, delta in rows:
        lines.append(f"{metric:<22} | {base_val:>10} | {curr_val:>10} | {delta:>10}")
    lines.append(divider)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Phase 1 & Phase 2 RAG evaluation."""
    parser = argparse.ArgumentParser(description="Run RAG evaluation benchmark.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "hybrid"],
        default="hybrid",
        help="Evaluation mode: 'baseline' (Phase 1 dense) or 'hybrid' (Phase 2 pipeline).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/golden_dataset.jsonl"),
        help="Path to the golden evaluation JSONL file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Path to write the JSON evaluation report "
            "(defaults to evals/reports/phase2_hybrid.json or phase1_baseline.json)."
        ),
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
        help="Seconds to pause between LLM calls (default: 4.5 for Gemini Free Tier 15 RPM).",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Optional path to a baseline JSON report for side-by-side delta comparison.",
    )
    parser.add_argument(
        "--with-ragas",
        action="store_true",
        default=False,
        help="Run RAGAS evaluation metrics (Faithfulness, ContextPrecision) on answerable cases.",
    )
    args = parser.parse_args(argv)

    output_path = (
        args.output
        if args.output is not None
        else Path(
            "evals/reports/phase2_hybrid.json"
            if args.mode == "hybrid"
            else "evals/reports/phase1_baseline.json"
        )
    )

    report = run_evaluation(
        dataset_path=args.dataset,
        output_path=output_path,
        mode=args.mode,
        top_k=args.top_k,
        delay_seconds=args.delay_seconds,
        with_ragas=args.with_ragas,
    )
    s = report.summary
    print(
        f"Evaluated {s.total_cases} cases [{report.mode}] "
        f"(answerable={s.answerable_cases}, unanswerable={s.unanswerable_cases}): "
        f"recall@5={s.recall_at_5:.3f}, "
        f"citation_validity={s.citation_validity_rate:.3f}, "
        f"abstention_accuracy={s.abstention_accuracy:.3f}, "
        f"gate_short_circuits={s.evidence_gate_short_circuits}, "
        f"p50={s.p50_latency_ms:.1f}ms, p95={s.p95_latency_ms:.1f}ms"
    )
    if s.stage_avg_latencies_ms:
        stage_str = ", ".join(
            f"{name}={val:.1f}ms" for name, val in s.stage_avg_latencies_ms.items()
        )
        print(f"Stage avg latencies: {stage_str}")

    if s.ragas_scores:
        ragas_str = ", ".join(f"{name}={val:.3f}" for name, val in s.ragas_scores.items())
        print(f"RAGAS scores: {ragas_str}")

    if args.compare is not None:
        baseline_report = EvalReport.model_validate_json(
            args.compare.read_text(encoding="utf-8")
        )
        print(format_comparison_table(baseline_report, report))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
