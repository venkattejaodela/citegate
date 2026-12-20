"""Cross-encoder reranking for retrieved document chunks."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

from rag_app.schemas.documents import RetrievedChunk
from rag_app.settings import RerankerConfig, load_pipeline_config

logger = logging.getLogger(__name__)

PairScorer = Callable[[list[tuple[str, str]]], Sequence[float]]


class CrossEncoderReranker:
    """Reranks candidate chunks using a sentence-transformers CrossEncoder."""

    def __init__(
        self,
        reranker_config: RerankerConfig | None = None,
        scorer: PairScorer | None = None,
    ) -> None:
        self.config = (
            reranker_config
            if reranker_config is not None
            else load_pipeline_config().reranker
        )
        self._scorer = scorer
        self._model: Any = None
        self.last_latency_ms: float | None = None

    def _get_model(self) -> Any:
        """Lazy-load the CrossEncoder model on first use."""
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.config.model_name,
                activation_fn=torch.nn.Sigmoid(),
            )
        return self._model

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> Sequence[float]:
        """Score (query, text) pairs using the injected scorer or CrossEncoder."""
        if self._scorer is not None:
            return self._scorer(pairs)
        model = self._get_model()
        return model.predict(pairs, batch_size=self.config.batch_size)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Rerank candidates for a query and return top-k chunks."""
        k = top_k if top_k is not None else self.config.top_k
        if not candidates or k <= 0:
            self.last_latency_ms = 0.0
            return []

        start = time.perf_counter()
        pairs = [(query, candidate.chunk.text) for candidate in candidates]
        raw_scores = self._score_pairs(pairs)
        scores = [float(score) for score in raw_scores]

        if len(scores) != len(candidates):
            raise ValueError(
                f"Expected {len(candidates)} reranker scores, got {len(scores)}"
            )

        ranked_items = sorted(
            zip(scores, candidates, strict=True),
            key=lambda item: (-item[0], item[1].rank, item[1].chunk.chunk_id),
        )

        reranked = [
            RetrievedChunk(
                chunk=candidate.chunk,
                score=score,
                rank=rank,
                retriever="reranker",
            )
            for rank, (score, candidate) in enumerate(ranked_items[:k], start=1)
        ]

        latency_ms = (time.perf_counter() - start) * 1000.0
        self.last_latency_ms = latency_ms
        top_score = reranked[0].score if reranked else 0.0
        logger.info(
            "Reranked %d candidates to top %d in %.2f ms (top_score=%.4f)",
            len(candidates),
            len(reranked),
            latency_ms,
            top_score,
        )
        return reranked
