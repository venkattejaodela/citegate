"""Unit tests for ChromaVectorStore and document ingestion indexer."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from rag_app.ingestion.chunker import compute_content_hash
from rag_app.ingestion.indexer import index_directory
from rag_app.retrieval.vector_store import ChromaVectorStore
from rag_app.schemas.documents import DocumentChunk, DocumentMetadata
from rag_app.settings import EmbeddingsConfig, RetrievalConfig

_TOPIC_VOCAB = ("chroma", "vector", "fastapi", "rag", "chunk", "policy", "security", "python")


def _deterministic_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Produce deterministic unit-normalized topic vectors offline."""
    vectors: list[list[float]] = []
    for text in texts:
        lowered = text.lower()
        raw = [float(lowered.count(term)) for term in _TOPIC_VOCAB]
        if not any(raw):
            # Fallback deterministic non-zero vector based on text length parity
            raw = [
                1.0 if i == (len(lowered) % len(_TOPIC_VOCAB)) else 0.0
                for i in range(len(_TOPIC_VOCAB))
            ]
        norm = math.sqrt(sum(v * v for v in raw))
        vectors.append([v / norm for v in raw])
    return vectors


def _make_store(tmp_path: Path, top_k: int = 5, score_threshold: float = 0.0) -> ChromaVectorStore:
    return ChromaVectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name="test_docs",
        embedder=_deterministic_embedder,
        embeddings_config=EmbeddingsConfig(
            model_name="BAAI/bge-small-en-v1.5",
            normalize_embeddings=True,
        ),
        retrieval_config=RetrievalConfig(
            top_k=top_k,
            score_threshold=score_threshold,
        ),
    )


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    doc_id: str = "doc_001",
    title: str | None = "Test Doc",
    section_heading: str | None = "Overview",
    page_number: int | None = None,
    extra: dict[str, str | int | float | bool] | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        token_count=len(text.split()),
        content_hash=compute_content_hash(text),
        metadata=DocumentMetadata(
            source_path="guide.md",
            title=title,
            section_heading=section_heading,
            page_number=page_number,
            extra=extra or {},
        ),
    )


def test_upsert_chunks_is_idempotent_and_deduplicates_hashes(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    chunk_a = _make_chunk("doc_001_c0000_aaaa", "Chroma vector store persists embeddings.")
    chunk_b = _make_chunk("doc_001_c0001_bbbb", "FastAPI serves RAG endpoints.")

    first_count = store.upsert_chunks([chunk_a, chunk_b])
    assert first_count == 2
    assert store.count() == 2

    # Re-upserting the exact same chunks keeps count unchanged.
    second_count = store.upsert_chunks([chunk_a, chunk_b])
    assert second_count == 2
    assert store.count() == 2

    # A different chunk_id with identical content_hash is skipped.
    duplicate_content = _make_chunk("doc_999_c0000_dup", "Chroma vector store persists embeddings.")
    dup_count = store.upsert_chunks([duplicate_content])
    assert dup_count == 0
    assert store.count() == 2


def test_metadata_round_trip_and_primitives(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    rich_chunk = _make_chunk(
        "doc_001_c0000_rich",
        "Security policy requires strict token verification.",
        title="Security Guide",
        section_heading="Auth",
        page_number=3,
        extra={"lang": "en", "priority": 1, "verified": True, "weight": 0.75},
    )
    minimal_chunk = _make_chunk(
        "doc_002_c0000_min",
        "Python chunking splits long documents.",
        doc_id="doc_002",
        title=None,
        section_heading=None,
        page_number=None,
    )

    store.upsert_chunks([rich_chunk, minimal_chunk])
    results = store.search("security policy", top_k=2)

    assert len(results) == 2
    top_chunk = results[0].chunk
    assert top_chunk.chunk_id == rich_chunk.chunk_id
    assert top_chunk.doc_id == rich_chunk.doc_id
    assert top_chunk.content_hash == rich_chunk.content_hash
    assert top_chunk.token_count == rich_chunk.token_count
    assert top_chunk.metadata == rich_chunk.metadata

    second_chunk = results[1].chunk
    assert second_chunk.metadata.title is None
    assert second_chunk.metadata.section_heading is None
    assert second_chunk.metadata.page_number is None
    assert second_chunk.metadata.extra == {}


def test_search_ranks_by_similarity_and_respects_top_k_and_threshold(tmp_path: Path) -> None:
    store = _make_store(tmp_path, top_k=2, score_threshold=0.0)
    assert store.search("chroma vector") == []

    c1 = _make_chunk("c1", "Chroma vector search uses cosine similarity.")
    c2 = _make_chunk("c2", "FastAPI handles HTTP requests for RAG.")
    c3 = _make_chunk("c3", "Security policy covers access control.")
    store.upsert_chunks([c1, c2, c3])

    results = store.search("chroma vector")
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert results[0].retriever == "dense"
    assert results[0].score >= results[1].score
    assert results[0].score > 0.9

    assert store.search("   ") == []
    strict_results = store.search("chroma vector", top_k=3, score_threshold=0.95)
    assert [r.chunk.chunk_id for r in strict_results] == ["c1"]


def test_index_directory_wires_pipeline_and_writes_jsonl(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "architecture.md").write_text(
        "# RAG Architecture\n\n"
        "## Vector Store\n\n"
        "Chroma vector storage indexes document chunks for dense retrieval.\n\n"
        "## API Layer\n\n"
        "FastAPI exposes the query endpoint.\n",
        encoding="utf-8",
    )

    store = _make_store(tmp_path)
    jsonl_path = tmp_path / "processed" / "chunks.jsonl"

    result = index_directory(
        raw_dir=raw_dir,
        vector_store=store,
        save_jsonl=True,
        jsonl_path=jsonl_path,
    )

    assert result.documents_loaded == 2
    assert result.chunks_created == 2
    assert result.chunks_upserted == 2
    assert result.jsonl_path == jsonl_path
    assert store.count() == 2

    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    parsed_chunks = [DocumentChunk.model_validate_json(line) for line in lines]
    assert {c.metadata.section_heading for c in parsed_chunks} == {"Vector Store", "API Layer"}

    hits = store.search("chroma vector chunks", top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.metadata.section_heading == "Vector Store"
