"""Unit tests for CrossEncoderReranker (offline, using injected fake scorer)."""

from __future__ import annotations

import logging
from typing import Literal

import pytest

from rag_app.retrieval.reranker import CrossEncoderReranker
from rag_app.schemas.documents import DocumentChunk, DocumentMetadata, RetrievedChunk
from rag_app.settings import RerankerConfig


def _make_candidate(
    chunk_id: str,
    text: str,
    rank: int,
    score: float = 0.5,
    retriever: Literal["dense", "bm25", "hybrid", "reranker"] = "hybrid",
) -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        doc_id="doc-1",
        text=text,
        token_count=max(1, len(text.split())),
        content_hash=f"hash-{chunk_id}",
        metadata=DocumentMetadata(source_path="docs/sample.md"),
    )
    return RetrievedChunk(chunk=chunk, score=score, rank=rank, retriever=retriever)


def test_rerank_orders_descending_slices_top_k_and_reassigns_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reranker sorts descending, slices top_k, sets retriever='reranker', and ranks 1..k."""
    candidates = [
        _make_candidate("c1", "first text", rank=1, score=0.9),
        _make_candidate("c2", "second text", rank=2, score=0.8),
        _make_candidate("c3", "third text", rank=3, score=0.7),
    ]
    score_map = {
        "first text": 0.25,
        "second text": 0.92,
        "third text": 0.61,
    }

    def fake_scorer(pairs: list[tuple[str, str]]) -> list[float]:
        assert all(query == "test query" for query, _ in pairs)
        return [score_map[text] for _, text in pairs]

    config = RerankerConfig(top_k=2)
    reranker = CrossEncoderReranker(reranker_config=config, scorer=fake_scorer)

    with caplog.at_level(logging.INFO):
        results = reranker.rerank("test query", candidates)

    assert [r.chunk.chunk_id for r in results] == ["c2", "c3"]
    assert [r.score for r in results] == [0.92, 0.61]
    assert [r.rank for r in results] == [1, 2]
    assert all(r.retriever == "reranker" for r in results)
    assert reranker.last_latency_ms is not None
    assert reranker.last_latency_ms >= 0.0
    assert "top_score=0.9200" in caplog.text


def test_rerank_explicit_top_k_overrides_config() -> None:
    """Explicit top_k argument overrides RerankerConfig.top_k."""
    candidates = [
        _make_candidate("c1", "alpha", rank=1),
        _make_candidate("c2", "beta", rank=2),
        _make_candidate("c3", "gamma", rank=3),
    ]
    reranker = CrossEncoderReranker(
        reranker_config=RerankerConfig(top_k=1),
        scorer=lambda pairs: [0.1, 0.9, 0.5],
    )

    results = reranker.rerank("q", candidates, top_k=2)

    assert [r.chunk.chunk_id for r in results] == ["c2", "c3"]
    assert [r.rank for r in results] == [1, 2]


def test_rerank_empty_candidates_returns_empty_without_calling_scorer() -> None:
    """Empty candidate list returns [] and skips scoring."""
    called = False

    def fail_if_called(pairs: list[tuple[str, str]]) -> list[float]:
        nonlocal called
        called = True
        return [0.0 for _ in pairs]

    reranker = CrossEncoderReranker(
        reranker_config=RerankerConfig(),
        scorer=fail_if_called,
    )

    results = reranker.rerank("query", [])

    assert results == []
    assert not called
    assert reranker.last_latency_ms == 0.0


def test_rerank_deterministic_tie_breaking() -> None:
    """Equal rerank scores break ties by original rank, then chunk_id."""
    candidates = [
        _make_candidate("c_b", "text b", rank=2),
        _make_candidate("c_a", "text a", rank=2),
        _make_candidate("c_c", "text c", rank=1),
    ]
    reranker = CrossEncoderReranker(
        reranker_config=RerankerConfig(top_k=3),
        scorer=lambda pairs: [0.75 for _ in pairs],
    )

    results = reranker.rerank("query", candidates)

    assert [r.chunk.chunk_id for r in results] == ["c_c", "c_a", "c_b"]
    assert [r.rank for r in results] == [1, 2, 3]


def test_rerank_raises_on_score_count_mismatch() -> None:
    """Mismatch between returned scores and candidates raises ValueError."""
    candidates = [
        _make_candidate("c1", "one", rank=1),
        _make_candidate("c2", "two", rank=2),
    ]
    reranker = CrossEncoderReranker(
        reranker_config=RerankerConfig(),
        scorer=lambda _pairs: [0.5],
    )

    with pytest.raises(ValueError, match="Expected 2 reranker scores, got 1"):
        reranker.rerank("query", candidates)
