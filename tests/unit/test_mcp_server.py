"""Offline unit tests for the CiteGate MCP server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import Any

import pytest

from rag_app import mcp_server
from rag_app.ingestion.indexer import IndexResult
from rag_app.orchestration.graph import RAGPipeline
from rag_app.schemas.documents import DocumentChunk, DocumentMetadata, RetrievedChunk
from rag_app.schemas.generation import Citation, Claim, GeneratedAnswer
from rag_app.settings import (
    EmbeddingsConfig,
    GenerationConfig,
    IngestionConfig,
    PipelineConfig,
    RerankerConfig,
    RetrievalConfig,
    VectorStoreConfig,
)


def _make_chunk(
    chunk_id: str,
    text: str,
    score: float,
    rank: int = 1,
    source_path: str = "docs/security.md",
    section_heading: str | None = "Log Retention",
) -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        doc_id="doc-001",
        text=text,
        token_count=max(1, len(text.split())),
        content_hash=f"hash-{chunk_id}",
        metadata=DocumentMetadata(
            source_path=source_path,
            title="Security Guide",
            section_heading=section_heading,
            page_number=2,
        ),
    )
    return RetrievedChunk(chunk=chunk, score=score, rank=rank, retriever="hybrid")


def _test_pipeline_config(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        ingestion=IngestionConfig(
            raw_dir=tmp_path / "raw",
            processed_dir=tmp_path / "processed",
            chunk_size_tokens=650,
            min_chunk_tokens=500,
            max_chunk_tokens=800,
            chunk_overlap_tokens=100,
        ),
        embeddings=EmbeddingsConfig(
            model_name="BAAI/bge-small-en-v1.5",
            normalize_embeddings=True,
        ),
        vector_store=VectorStoreConfig(
            persist_directory=tmp_path / "chroma",
            collection_name="docs_test",
        ),
        retrieval=RetrievalConfig(
            top_k=5,
            score_threshold=0.0,
            bm25_top_k=25,
            dense_top_k=25,
            rrf_k=60,
            final_top_k=5,
            chunks_jsonl_path=tmp_path / "processed" / "chunks.jsonl",
        ),
        reranker=RerankerConfig(
            model_name="BAAI/bge-reranker-base",
            candidate_top_k=15,
            top_k=5,
            min_score_threshold=0.25,
            batch_size=16,
        ),
        generation=GenerationConfig(
            model_name="gemini-3.5-flash-lite",
            temperature=0.0,
            max_output_tokens=2048,
            prompt_path=Path("configs/prompts/rag_v2.yaml"),
        ),
    )


class StubRetriever:
    """In-memory stub retriever for offline MCP tests."""

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls: list[tuple[str, int | None]] = []

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self.calls.append((query, top_k))
        if top_k is None:
            return list(self._chunks)
        return list(self._chunks[:top_k])


class StubReranker:
    """In-memory stub reranker assigning deterministic scores."""

    def __init__(self, scores_by_id: dict[str, float]) -> None:
        self._scores_by_id = scores_by_id
        self.calls: list[tuple[str, int, int | None]] = []

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, len(candidates), top_k))
        scored = [
            RetrievedChunk(
                chunk=item.chunk,
                score=self._scores_by_id.get(item.chunk.chunk_id, item.score),
                rank=idx,
                retriever="reranker",
            )
            for idx, item in enumerate(candidates, start=1)
        ]
        scored.sort(key=lambda item: (-item.score, item.rank, item.chunk.chunk_id))
        limit = top_k if top_k is not None else len(scored)
        return [
            RetrievedChunk(
                chunk=item.chunk,
                score=item.score,
                rank=rank,
                retriever="reranker",
            )
            for rank, item in enumerate(scored[:limit], start=1)
        ]


class StubGenerator:
    """In-memory stub generator recording call counts."""

    def __init__(self, answer: GeneratedAnswer) -> None:
        self._answer = answer
        self.call_count = 0

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        self.call_count += 1
        return self._answer


class StubVectorStore:
    """Minimal vector store stub exposing count()."""

    def __init__(self, total: int) -> None:
        self._total = total

    def count(self) -> int:
        return self._total


@pytest.fixture(autouse=True)
def _reset_mcp_state() -> Generator[None, None, None]:
    mcp_server.reset_server_state()
    mcp_server.configure_server()
    yield
    mcp_server.reset_server_state()
    mcp_server.configure_server()


def test_search_docs_grounded_response(tmp_path: Path) -> None:
    """search_docs returns grounded answer, claims, timings, and chunk metadata."""
    cfg = _test_pipeline_config(tmp_path)
    candidates = [
        _make_chunk(
            "chunk-001",
            "Temporary logs are purged after 30 days.",
            score=0.4,
            rank=1,
            source_path="docs/security.md",
            section_heading="Log Retention",
        ),
        _make_chunk(
            "chunk-002",
            "Backups are encrypted with AES-256.",
            score=0.3,
            rank=2,
            source_path="docs/encryption.md",
            section_heading="Data at Rest",
        ),
    ]
    answer = GeneratedAnswer(
        answer="Temporary logs are purged after 30 days.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Temporary logs are purged after 30 days.",
                citations=[
                    Citation(
                        chunk_id="chunk-001",
                        quote="Temporary logs are purged after 30 days.",
                        page=2,
                    )
                ],
            )
        ],
    )
    generator = StubGenerator(answer)
    reranker = StubReranker(scores_by_id={"chunk-001": 0.89, "chunk-002": 0.41})
    pipeline = RAGPipeline(
        retriever=StubRetriever(candidates),
        reranker=reranker,
        generator=generator,
        config=cfg,
    )
    mcp_server.configure_server(pipeline=pipeline)

    payload = mcp_server.search_docs("How long are temporary logs kept?", top_k=2)

    json.dumps(payload)
    assert generator.call_count == 1
    assert reranker.calls == [("How long are temporary logs kept?", 2, 2)]
    assert payload["answer"] == "Temporary logs are purged after 30 days."
    assert payload["is_answerable"] is True
    assert payload["evidence_sufficient"] is True
    assert payload["verification_valid"] is True
    assert payload["top_rerank_score"] == pytest.approx(0.89)
    assert len(payload["claims"]) == 1
    assert payload["claims"][0]["citations"][0]["chunk_id"] == "chunk-001"
    assert set(payload["stage_timings_ms"]) >= {
        "retrieve",
        "rerank",
        "generate",
        "verify_citations",
    }
    assert payload["chunks"] == [
        {
            "chunk_id": "chunk-001",
            "source_file": "docs/security.md",
            "section_heading": "Log Retention",
            "rerank_score": 0.89,
        },
        {
            "chunk_id": "chunk-002",
            "source_file": "docs/encryption.md",
            "section_heading": "Data at Rest",
            "rerank_score": 0.41,
        },
    ]


def test_search_docs_evidence_gate_short_circuit(tmp_path: Path) -> None:
    """search_docs abstains without calling the LLM when rerank score is below threshold."""
    cfg = _test_pipeline_config(tmp_path)
    candidates = [
        _make_chunk(
            "chunk-low",
            "Unrelated deployment note.",
            score=0.2,
            rank=1,
            source_path="docs/deploy.md",
            section_heading="Release Notes",
        )
    ]
    unexpected_answer = GeneratedAnswer(
        answer="Should not be generated.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Should not be generated.",
                citations=[Citation(chunk_id="chunk-low")],
            )
        ],
    )
    generator = StubGenerator(unexpected_answer)
    pipeline = RAGPipeline(
        retriever=StubRetriever(candidates),
        reranker=StubReranker(scores_by_id={"chunk-low": 0.11}),
        generator=generator,
        config=cfg,
    )
    mcp_server.configure_server(pipeline=pipeline)

    payload = mcp_server.search_docs("What is the Mars rover launch date?")

    json.dumps(payload)
    assert generator.call_count == 0
    assert payload["evidence_sufficient"] is False
    assert payload["is_answerable"] is False
    assert payload["verification_valid"] is True
    assert payload["claims"] == []
    assert payload["top_rerank_score"] == pytest.approx(0.11)
    assert payload["abstention_reason"] is not None
    assert "abstain" in payload["stage_timings_ms"]
    assert payload["chunks"] == [
        {
            "chunk_id": "chunk-low",
            "source_file": "docs/deploy.md",
            "section_heading": "Release Notes",
            "rerank_score": 0.11,
        }
    ]


def test_search_docs_rejects_invalid_top_k() -> None:
    """search_docs raises ValueError when top_k is less than 1."""
    with pytest.raises(ValueError, match="top_k must be at least 1"):
        mcp_server.search_docs("query", top_k=0)


def test_ingest_docs_calls_indexer_and_resets_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """ingest_docs delegates to index_directory, returns counts, and clears cached pipeline."""
    recorded_calls: list[dict[str, Any]] = []
    expected_jsonl = tmp_path / "processed" / "chunks.jsonl"

    def fake_index_directory(
        raw_dir: Path | str | None = None,
        *,
        config_path: Path | str = Path("configs/pipeline.yaml"),
        vector_store: Any = None,
    ) -> IndexResult:
        recorded_calls.append(
            {
                "raw_dir": raw_dir,
                "config_path": Path(config_path),
                "vector_store": vector_store,
            }
        )
        return IndexResult(
            documents_loaded=4,
            chunks_created=18,
            chunks_upserted=16,
            jsonl_path=expected_jsonl,
        )

    monkeypatch.setattr(mcp_server, "index_directory", fake_index_directory)

    cfg_path = tmp_path / "pipeline.yaml"
    sentinel_pipeline = object()
    sentinel_store = StubVectorStore(total=16)
    mcp_server.configure_server(
        config_path=cfg_path,
        pipeline=sentinel_pipeline,  # type: ignore[arg-type]
        vector_store=sentinel_store,  # type: ignore[arg-type]
    )

    result = mcp_server.ingest_docs(source_dir=str(tmp_path / "custom_docs"))

    json.dumps(result)
    assert result == {
        "documents_loaded": 4,
        "chunks_created": 18,
        "chunks_upserted": 16,
        "jsonl_path": str(expected_jsonl),
    }
    assert recorded_calls == [
        {
            "raw_dir": str(tmp_path / "custom_docs"),
            "config_path": cfg_path,
            "vector_store": sentinel_store,
        }
    ]
    assert mcp_server._STATE.pipeline is None


def test_status_resource_returns_active_config_and_index_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """citegate://status reports configured models, threshold, and index counts."""
    cfg = _test_pipeline_config(tmp_path)
    cfg.retrieval.chunks_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.retrieval.chunks_jsonl_path.write_text('{"chunk_id":"c1"}\n{"chunk_id":"c2"}\n', "utf-8")
    cfg.vector_store.persist_directory.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(mcp_server, "load_pipeline_config", lambda _path: cfg)
    mcp_server.configure_server(vector_store=StubVectorStore(total=2))  # type: ignore[arg-type]

    status = mcp_server.get_status()

    json.dumps(status)
    assert status["reranker_model"] == "BAAI/bge-reranker-base"
    assert status["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert status["min_score_threshold"] == pytest.approx(0.25)
    assert status["generation_model"] == "gemini-3.5-flash-lite"
    assert status["top_k"] == 5
    assert status["index_status"] == {
        "ready": True,
        "chunks_jsonl_path": str(cfg.retrieval.chunks_jsonl_path),
        "chunks_jsonl_exists": True,
        "bm25_chunk_count": 2,
        "vector_store_dir": str(cfg.vector_store.persist_directory),
        "vector_store_exists": True,
        "vector_store_collection": "docs_test",
        "vector_chunk_count": 2,
    }


def test_status_resource_when_indexes_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """citegate://status reports ready=False cleanly when indexes have not been built."""
    cfg = _test_pipeline_config(tmp_path)
    monkeypatch.setattr(mcp_server, "load_pipeline_config", lambda _path: cfg)

    status = mcp_server.get_status()

    assert status["index_status"]["ready"] is False
    assert status["index_status"]["chunks_jsonl_exists"] is False
    assert status["index_status"]["bm25_chunk_count"] == 0
    assert status["index_status"]["vector_store_exists"] is False
    assert status["index_status"]["vector_chunk_count"] is None


def test_fastmcp_server_registers_tools_and_resource() -> None:
    """FastMCP server instance exposes search_docs, ingest_docs, and citegate://status."""
    assert mcp_server.mcp.name == "CiteGate"

    async def _inspect() -> tuple[set[str], set[str]]:
        tools = await mcp_server.mcp.list_tools()
        resources = await mcp_server.mcp.list_resources()
        return {t.name for t in tools}, {str(r.uri) for r in resources}

    tool_names, resource_uris = asyncio.run(_inspect())
    assert {"search_docs", "ingest_docs"} <= tool_names
    assert "citegate://status" in resource_uris
