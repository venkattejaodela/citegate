"""Model Context Protocol (MCP) server exposing CiteGate RAG tools and status."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from rag_app.generation.generator import AnswerGenerator
from rag_app.ingestion.indexer import index_directory
from rag_app.orchestration.graph import RAGPipeline
from rag_app.retrieval.bm25_store import BM25Store
from rag_app.retrieval.hybrid import HybridRetriever
from rag_app.retrieval.reranker import CrossEncoderReranker
from rag_app.retrieval.vector_store import ChromaVectorStore
from rag_app.settings import AppSettings, PipelineConfig, load_pipeline_config, load_settings

DEFAULT_CONFIG_PATH = Path("configs/pipeline.yaml")

mcp = FastMCP("CiteGate")


@dataclass
class _ServerState:
    """Lazy runtime state for the CiteGate MCP server."""

    config_path: Path = DEFAULT_CONFIG_PATH
    settings: AppSettings | None = None
    pipeline: RAGPipeline | None = None
    vector_store: ChromaVectorStore | None = None


_STATE = _ServerState()


def configure_server(
    *,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    settings: AppSettings | None = None,
    pipeline: RAGPipeline | None = None,
    vector_store: ChromaVectorStore | None = None,
) -> None:
    """Override server runtime dependencies (useful for testing or custom wiring)."""
    _STATE.config_path = Path(config_path)
    _STATE.settings = settings
    _STATE.pipeline = pipeline
    _STATE.vector_store = vector_store


def reset_server_state() -> None:
    """Reset cached runtime pipeline and vector store instances."""
    _STATE.settings = None
    _STATE.pipeline = None
    _STATE.vector_store = None


def _get_settings() -> AppSettings:
    if _STATE.settings is None:
        _STATE.settings = load_settings(_STATE.config_path)
    return _STATE.settings


def _get_pipeline_config() -> PipelineConfig:
    if _STATE.settings is not None:
        return _STATE.settings.pipeline
    return load_pipeline_config(_STATE.config_path)


def get_pipeline() -> RAGPipeline:
    """Return the cached RAGPipeline, constructing its components lazily on first use."""
    if _STATE.pipeline is None:
        settings = _get_settings()
        cfg = settings.pipeline
        if _STATE.vector_store is None:
            _STATE.vector_store = ChromaVectorStore(
                persist_directory=cfg.vector_store.persist_directory,
                collection_name=cfg.vector_store.collection_name,
                embeddings_config=cfg.embeddings,
                retrieval_config=cfg.retrieval,
            )
        bm25_store = BM25Store.from_jsonl(
            jsonl_path=cfg.retrieval.chunks_jsonl_path,
            retrieval_config=cfg.retrieval,
        )
        retriever = HybridRetriever(
            vector_store=_STATE.vector_store,
            bm25_store=bm25_store,
            retrieval_config=cfg.retrieval,
        )
        reranker = CrossEncoderReranker(reranker_config=cfg.reranker)
        generator = AnswerGenerator(settings=settings)
        _STATE.pipeline = RAGPipeline(
            retriever=retriever,
            reranker=reranker,
            generator=generator,
            config=cfg,
        )
    return _STATE.pipeline


def _count_jsonl_chunks(jsonl_path: Path) -> int:
    if not jsonl_path.exists():
        return 0
    with jsonl_path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _inspect_index_status(cfg: PipelineConfig) -> dict[str, Any]:
    jsonl_path = cfg.retrieval.chunks_jsonl_path
    jsonl_exists = jsonl_path.exists()
    bm25_chunk_count = _count_jsonl_chunks(jsonl_path)

    persist_dir = cfg.vector_store.persist_directory
    vector_store_exists = persist_dir.exists()
    vector_chunk_count: int | None = None

    if _STATE.vector_store is not None:
        vector_chunk_count = _STATE.vector_store.count()
    elif vector_store_exists:
        try:
            store = ChromaVectorStore(
                persist_directory=persist_dir,
                collection_name=cfg.vector_store.collection_name,
                embeddings_config=cfg.embeddings,
                retrieval_config=cfg.retrieval,
            )
            vector_chunk_count = store.count()
        except Exception:
            vector_chunk_count = None

    ready = jsonl_exists and bm25_chunk_count > 0 and (vector_chunk_count or 0) > 0
    return {
        "ready": ready,
        "chunks_jsonl_path": str(jsonl_path),
        "chunks_jsonl_exists": jsonl_exists,
        "bm25_chunk_count": bm25_chunk_count,
        "vector_store_dir": str(persist_dir),
        "vector_store_exists": vector_store_exists,
        "vector_store_collection": cfg.vector_store.collection_name,
        "vector_chunk_count": vector_chunk_count,
    }


@mcp.tool
def search_docs(query: str, top_k: int = 5) -> dict[str, Any]:
    """Query the CiteGate citation-enforced RAG pipeline.

    Runs hybrid retrieval (BM25 + ChromaDB via RRF), cross-encoder reranking,
    the evidence gate, structured Gemini generation, and deterministic
    claim-level citation verification.

    Args:
        query: Natural-language question to answer from indexed documentation.
        top_k: Maximum number of reranked chunks to keep for grounding (default: 5).

    Returns:
        JSON-serializable dict with ``answer``, ``is_answerable``,
        ``abstention_reason``, ``claims``, ``evidence_sufficient``,
        ``verification_valid``, ``top_rerank_score``, ``stage_timings_ms``,
        and ``chunks``.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    result = get_pipeline().run(query, top_k=top_k)
    final_answer = result.get("final_answer")
    if final_answer is None:
        raise RuntimeError("RAGPipeline completed without producing a final_answer.")

    verification_result = result.get("verification_result")
    verification_valid = (
        verification_result.is_valid if verification_result is not None else True
    )
    reranked_chunks = result.get("reranked_chunks", [])
    top_rerank_score: float | None = (
        float(reranked_chunks[0].score) if reranked_chunks else None
    )

    return {
        "answer": final_answer.answer,
        "is_answerable": final_answer.is_answerable,
        "abstention_reason": final_answer.abstention_reason,
        "claims": [claim.model_dump() for claim in final_answer.claims],
        "evidence_sufficient": bool(result.get("evidence_sufficient", False)),
        "verification_valid": bool(verification_valid),
        "top_rerank_score": top_rerank_score,
        "stage_timings_ms": {
            str(stage): float(ms)
            for stage, ms in result.get("stage_timings_ms", {}).items()
        },
        "chunks": [
            {
                "chunk_id": item.chunk.chunk_id,
                "source_file": item.chunk.metadata.source_path,
                "section_heading": item.chunk.metadata.section_heading,
                "rerank_score": float(item.score),
            }
            for item in reranked_chunks
        ],
    }


@mcp.tool
def ingest_docs(source_dir: str | None = None) -> dict[str, Any]:
    """Ingest Markdown and PDF documents into CiteGate's ChromaDB and BM25 indexes.

    Args:
        source_dir: Optional path to the directory containing raw documents.
            Defaults to ``ingestion.raw_dir`` in ``configs/pipeline.yaml``.

    Returns:
        JSON-serializable dict containing ``documents_loaded``,
        ``chunks_created``, ``chunks_upserted``, and ``jsonl_path``.
    """
    result = index_directory(
        raw_dir=source_dir,
        config_path=_STATE.config_path,
        vector_store=_STATE.vector_store,
    )
    # Invalidate cached pipeline so subsequent searches load the updated indexes.
    _STATE.pipeline = None
    return {
        "documents_loaded": result.documents_loaded,
        "chunks_created": result.chunks_created,
        "chunks_upserted": result.chunks_upserted,
        "jsonl_path": str(result.jsonl_path) if result.jsonl_path is not None else None,
    }


@mcp.resource("citegate://status")
def get_status() -> dict[str, Any]:
    """Return active CiteGate pipeline configuration and index readiness status."""
    cfg = _get_pipeline_config()
    return {
        "reranker_model": cfg.reranker.model_name,
        "embedding_model": cfg.embeddings.model_name,
        "min_score_threshold": cfg.reranker.min_score_threshold,
        "generation_model": cfg.generation.model_name,
        "top_k": cfg.reranker.top_k,
        "index_status": _inspect_index_status(cfg),
    }


if __name__ == "__main__":
    mcp.run()
