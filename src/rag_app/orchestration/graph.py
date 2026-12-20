"""LangGraph orchestration for the Phase 2 RAG pipeline."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal, Protocol, TypedDict, cast

from langgraph.graph import END, START, StateGraph

from rag_app.generation.citation_verifier import (
    CitationVerificationResult,
    verify_citations,
)
from rag_app.schemas.documents import RetrievedChunk
from rag_app.schemas.generation import GeneratedAnswer
from rag_app.settings import PipelineConfig, load_pipeline_config


class RetrieverProtocol(Protocol):
    """Interface for dense or hybrid chunk retrieval."""

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Return top-k retrieved chunks for a query string."""
        ...


class RerankerProtocol(Protocol):
    """Interface for cross-encoder reranking."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Rerank candidate chunks and return top-k chunks."""
        ...


class GeneratorProtocol(Protocol):
    """Interface for grounded answer generation."""

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        """Generate a schema-validated answer from retrieved chunks."""
        ...


class RAGState(TypedDict):
    """Typed LangGraph state passed across all RAG orchestration nodes."""

    query: str
    top_k: int | None
    candidates: list[RetrievedChunk]
    reranked_chunks: list[RetrievedChunk]
    evidence_sufficient: bool
    draft_answer: GeneratedAnswer | None
    final_answer: GeneratedAnswer | None
    verification_result: CitationVerificationResult | None
    stage_timings_ms: dict[str, float]


class RAGPipeline:
    """Orchestrates retrieval, reranking, evidence gating, generation, and verification."""

    def __init__(
        self,
        retriever: RetrieverProtocol,
        reranker: RerankerProtocol,
        generator: GeneratorProtocol,
        config: PipelineConfig | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.config = config if config is not None else load_pipeline_config()
        self.graph = self._build_graph()

    def _retrieve_node(self, state: RAGState) -> dict[str, Any]:
        start = time.perf_counter()
        candidates = self.retriever.search(
            state["query"],
            top_k=self.config.reranker.candidate_top_k,
        )
        timings = dict(state.get("stage_timings_ms", {}))
        timings["retrieve"] = (time.perf_counter() - start) * 1000.0
        return {
            "candidates": candidates,
            "stage_timings_ms": timings,
        }

    def _rerank_node(self, state: RAGState) -> dict[str, Any]:
        start = time.perf_counter()
        requested_top_k = state.get("top_k")
        effective_top_k = (
            requested_top_k if requested_top_k is not None else self.config.reranker.top_k
        )
        reranked = self.reranker.rerank(
            state["query"],
            state["candidates"],
            top_k=effective_top_k,
        )
        evidence_sufficient = (
            bool(reranked)
            and reranked[0].score >= self.config.reranker.min_score_threshold
        )
        timings = dict(state.get("stage_timings_ms", {}))
        timings["rerank"] = (time.perf_counter() - start) * 1000.0
        return {
            "reranked_chunks": reranked,
            "evidence_sufficient": evidence_sufficient,
            "stage_timings_ms": timings,
        }

    def _evidence_gate(self, state: RAGState) -> Literal["generate", "abstain"]:
        reranked = state.get("reranked_chunks", [])
        if reranked and reranked[0].score >= self.config.reranker.min_score_threshold:
            return "generate"
        return "abstain"

    def _abstain_node(self, state: RAGState) -> dict[str, Any]:
        start = time.perf_counter()
        abstention = GeneratedAnswer(
            answer=(
                "I cannot answer this question because the retrieved evidence "
                "does not meet the confidence threshold."
            ),
            is_answerable=False,
            claims=[],
            abstention_reason="Insufficient evidence: top rerank score below threshold.",
        )
        timings = dict(state.get("stage_timings_ms", {}))
        timings["abstain"] = (time.perf_counter() - start) * 1000.0
        return {
            "evidence_sufficient": False,
            "draft_answer": None,
            "final_answer": abstention,
            "verification_result": None,
            "stage_timings_ms": timings,
        }

    def _generate_node(self, state: RAGState) -> dict[str, Any]:
        start = time.perf_counter()
        draft_answer = self.generator.generate(
            state["query"],
            state["reranked_chunks"],
        )
        timings = dict(state.get("stage_timings_ms", {}))
        timings["generate"] = (time.perf_counter() - start) * 1000.0
        return {
            "evidence_sufficient": True,
            "draft_answer": draft_answer,
            "stage_timings_ms": timings,
        }

    def _verify_citations_node(self, state: RAGState) -> dict[str, Any]:
        start = time.perf_counter()
        draft_answer = state.get("draft_answer")
        if draft_answer is None:
            raise ValueError("draft_answer must be set before verify_citations")
        verification_result = verify_citations(
            draft_answer,
            state["reranked_chunks"],
            strict_abstention_on_failure=True,
        )
        timings = dict(state.get("stage_timings_ms", {}))
        timings["verify_citations"] = (time.perf_counter() - start) * 1000.0
        return {
            "verification_result": verification_result,
            "final_answer": verification_result.verified_answer,
            "stage_timings_ms": timings,
        }

    def _build_graph(self) -> Any:
        builder = StateGraph(RAGState)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("rerank", self._rerank_node)
        builder.add_node("abstain", self._abstain_node)
        builder.add_node("generate", self._generate_node)
        builder.add_node("verify_citations", self._verify_citations_node)

        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "rerank")
        builder.add_conditional_edges(
            "rerank",
            self._evidence_gate,
            {
                "generate": "generate",
                "abstain": "abstain",
            },
        )
        builder.add_edge("generate", "verify_citations")
        builder.add_edge("verify_citations", END)
        builder.add_edge("abstain", END)
        return builder.compile()

    def run(self, query: str, top_k: int | None = None) -> RAGState:
        """Execute the full RAG orchestration graph for a query."""
        if not query.strip():
            raise ValueError("query must not be empty")

        initial_state: RAGState = {
            "query": query,
            "top_k": top_k,
            "candidates": [],
            "reranked_chunks": [],
            "evidence_sufficient": False,
            "draft_answer": None,
            "final_answer": None,
            "verification_result": None,
            "stage_timings_ms": {},
        }
        final_state = self.graph.invoke(initial_state)
        return cast(RAGState, final_state)
