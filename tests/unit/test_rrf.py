"""Offline unit tests for BM25Store, reciprocal_rank_fusion, and HybridRetriever."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest

from rag_app.retrieval.bm25_store import BM25Store, tokenize_for_bm25
from rag_app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag_app.schemas.documents import DocumentChunk, DocumentMetadata, RetrievedChunk
from rag_app.settings import RetrievalConfig


def _make_chunk(chunk_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        text=text,
        token_count=max(1, len(text.split())),
        content_hash=f"hash-{chunk_id}",
        metadata=DocumentMetadata(source_path=f"docs/{chunk_id}.md"),
    )


def _make_retrieved(
    chunk_id: str,
    rank: int,
    score: float,
    retriever: Literal["dense", "bm25"] = "dense",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=_make_chunk(chunk_id, f"text for {chunk_id}"),
        score=score,
        rank=rank,
        retriever=retriever,
    )


class _StubRetriever:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self._results = results
        self.requested_top_k: list[int | None] = []

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self.requested_top_k.append(top_k)
        if top_k is None:
            return list(self._results)
        return list(self._results[:top_k])


def test_rrf_math_and_deduplication() -> None:
    dense = [
        _make_retrieved("c1", rank=1, score=0.95, retriever="dense"),
        _make_retrieved("c2", rank=2, score=0.80, retriever="dense"),
    ]
    bm25 = [
        _make_retrieved("c2", rank=1, score=12.4, retriever="bm25"),
        _make_retrieved("c3", rank=2, score=9.1, retriever="bm25"),
    ]

    fused = reciprocal_rank_fusion(dense, bm25, k=60, top_k=10)

    assert [item.chunk.chunk_id for item in fused] == ["c2", "c1", "c3"]
    assert [item.rank for item in fused] == [1, 2, 3]
    assert all(item.retriever == "hybrid" for item in fused)

    assert fused[0].score == pytest.approx((1.0 / 62.0) + (1.0 / 61.0))
    assert fused[1].score == pytest.approx(1.0 / 61.0)
    assert fused[2].score == pytest.approx(1.0 / 62.0)


def test_rrf_tie_breaking_and_edge_cases() -> None:
    dense = [_make_retrieved("chunk-b", rank=1, score=0.9, retriever="dense")]
    bm25 = [_make_retrieved("chunk-a", rank=1, score=8.0, retriever="bm25")]

    fused = reciprocal_rank_fusion(dense, bm25, k=60, top_k=2)

    assert [item.chunk.chunk_id for item in fused] == ["chunk-a", "chunk-b"]
    assert fused[0].score == pytest.approx(fused[1].score)

    assert reciprocal_rank_fusion([], [], k=60, top_k=5) == []
    assert reciprocal_rank_fusion(dense, bm25, k=60, top_k=0) == []

    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(dense, bm25, k=0, top_k=5)


def test_tokenizer_preserves_technical_identifiers() -> None:
    tokens = tokenize_for_bm25(
        "Raise HTTPException with response_model_exclude_unset and OAuth2PasswordBearer."
    )
    assert "httpexception" in tokens
    assert "response_model_exclude_unset" in tokens
    assert "oauth2passwordbearer" in tokens
    assert "exception" in tokens
    assert "exclude" in tokens
    assert "bearer" in tokens


def test_bm25_store_exact_keyword_matching(tmp_path: Path) -> None:
    chunks = [
        _make_chunk(
            "c_http",
            "Use HTTPException to return HTTP error responses with status codes in FastAPI.",
        ),
        _make_chunk(
            "c_pydantic",
            "Pass response_model_exclude_unset=True to omit default fields when serializing.",
        ),
        _make_chunk(
            "c_oauth",
            "Configure OAuth2PasswordBearer with tokenUrl='token' for bearer authentication.",
        ),
    ]
    cfg = RetrievalConfig(
        top_k=5,
        score_threshold=0.0,
        bm25_top_k=25,
        dense_top_k=25,
        rrf_k=60,
        final_top_k=5,
        chunks_jsonl_path=tmp_path / "chunks.jsonl",
    )

    store = BM25Store(chunks=chunks, retrieval_config=cfg)
    assert store.count() == 3

    http_hits = store.search("HTTPException", top_k=2)
    assert len(http_hits) >= 1
    assert http_hits[0].chunk.chunk_id == "c_http"
    assert http_hits[0].retriever == "bm25"
    assert http_hits[0].rank == 1
    assert http_hits[0].score > 0.0

    exclude_hits = store.search("response_model_exclude_unset")
    assert exclude_hits[0].chunk.chunk_id == "c_pydantic"

    oauth_hits = store.search("OAuth2PasswordBearer")
    assert oauth_hits[0].chunk.chunk_id == "c_oauth"

    assert store.search("   ") == []
    assert store.search("nonexistent_symbol_xyz") == []


def test_bm25_store_from_jsonl(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "chunks.jsonl"
    chunks = [
        _make_chunk("c1", "FastAPI dependency injection with Depends"),
        _make_chunk("c2", "ChromaDB persistent client collection query"),
        _make_chunk("c3", "Pydantic v2 schema validation with ConfigDict"),
    ]
    jsonl_path.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    cfg = RetrievalConfig(
        top_k=5,
        score_threshold=0.0,
        chunks_jsonl_path=jsonl_path,
    )

    store = BM25Store.from_jsonl(retrieval_config=cfg)
    assert store.count() == 3
    hits = store.search("Depends", top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "c1"


def test_hybrid_retriever_default_and_override_top_k(tmp_path: Path) -> None:
    dense_stub = _StubRetriever(
        [
            _make_retrieved("c1", rank=1, score=0.9, retriever="dense"),
            _make_retrieved("c2", rank=2, score=0.8, retriever="dense"),
            _make_retrieved("c3", rank=3, score=0.7, retriever="dense"),
        ]
    )
    bm25_stub = _StubRetriever(
        [
            _make_retrieved("c2", rank=1, score=10.0, retriever="bm25"),
            _make_retrieved("c4", rank=2, score=8.0, retriever="bm25"),
        ]
    )
    cfg = RetrievalConfig(
        top_k=5,
        score_threshold=0.0,
        bm25_top_k=25,
        dense_top_k=25,
        rrf_k=60,
        final_top_k=2,
        chunks_jsonl_path=tmp_path / "chunks.jsonl",
    )
    retriever = HybridRetriever(
        vector_store=dense_stub,
        bm25_store=bm25_stub,
        retrieval_config=cfg,
    )

    default_hits = retriever.search("query")
    assert len(default_hits) == 2
    assert default_hits[0].chunk.chunk_id == "c2"
    assert dense_stub.requested_top_k == [25]
    assert bm25_stub.requested_top_k == [25]

    override_hits = retriever.search("query", top_k=25)
    assert len(override_hits) == 4
    assert retriever.search("   ") == []
