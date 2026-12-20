"""Hybrid retrieval combining dense vector search and BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from rag_app.schemas.documents import DocumentChunk, RetrievedChunk
from rag_app.settings import RetrievalConfig, load_pipeline_config


class ChunkRetriever(Protocol):
    """Protocol for a single-stage chunk retriever."""

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Return top-k retrieved chunks for the given query."""
        ...


def reciprocal_rank_fusion(
    dense_results: Sequence[RetrievedChunk],
    bm25_results: Sequence[RetrievedChunk],
    k: int = 60,
    top_k: int = 25,
) -> list[RetrievedChunk]:
    """Fuse dense and BM25 ranked lists using Reciprocal Rank Fusion (RRF).

    Deduplicates chunks by ``chunk_id``, computes ``sum(1 / (k + rank))`` across
    result lists, and returns the top ``top_k`` chunks sorted by descending RRF
    score with deterministic tie-breaking.
    """
    if k <= 0:
        raise ValueError(f"rrf k must be positive, got {k}")
    if top_k <= 0:
        return []

    chunks_by_id: dict[str, DocumentChunk] = {}
    scores_by_id: dict[str, float] = {}
    best_rank_by_id: dict[str, int] = {}

    for result_list in (dense_results, bm25_results):
        seen_in_list: set[str] = set()
        for item in result_list:
            chunk_id = item.chunk.chunk_id
            if chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)

            chunks_by_id.setdefault(chunk_id, item.chunk)
            scores_by_id[chunk_id] = scores_by_id.get(chunk_id, 0.0) + (1.0 / (k + item.rank))
            prev_best = best_rank_by_id.get(chunk_id)
            if prev_best is None or item.rank < prev_best:
                best_rank_by_id[chunk_id] = item.rank

    ranked = sorted(
        scores_by_id.items(),
        key=lambda entry: (-entry[1], best_rank_by_id[entry[0]], entry[0]),
    )

    return [
        RetrievedChunk(
            chunk=chunks_by_id[chunk_id],
            score=rrf_score,
            rank=rank,
            retriever="hybrid",
        )
        for rank, (chunk_id, rrf_score) in enumerate(ranked[:top_k], start=1)
    ]


class HybridRetriever:
    """Combines dense ChromaDB search and BM25 lexical search with RRF."""

    def __init__(
        self,
        vector_store: ChunkRetriever,
        bm25_store: ChunkRetriever,
        retrieval_config: RetrievalConfig | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self._retrieval_config = (
            retrieval_config
            if retrieval_config is not None
            else load_pipeline_config().retrieval
        )

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve and fuse dense and BM25 candidates using RRF."""
        if not query.strip():
            return []

        final_k = top_k if top_k is not None else self._retrieval_config.final_top_k
        if final_k <= 0:
            return []

        dense_results = self.vector_store.search(
            query,
            top_k=self._retrieval_config.dense_top_k,
        )
        bm25_results = self.bm25_store.search(
            query,
            top_k=self._retrieval_config.bm25_top_k,
        )
        return reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            k=self._retrieval_config.rrf_k,
            top_k=final_k,
        )
