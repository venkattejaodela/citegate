"""FastAPI application for document ingestion and grounded RAG querying."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from rag_app.api.middleware import RequestTracingMiddleware
from rag_app.generation.generator import AnswerGenerator, GenAIClientProtocol
from rag_app.ingestion.indexer import index_directory
from rag_app.orchestration.graph import (
    GeneratorProtocol,
    RAGPipeline,
    RerankerProtocol,
    RetrieverProtocol,
)
from rag_app.retrieval.bm25_store import BM25Store
from rag_app.retrieval.hybrid import HybridRetriever
from rag_app.retrieval.reranker import CrossEncoderReranker
from rag_app.retrieval.vector_store import ChromaVectorStore
from rag_app.schemas.generation import QueryRequest, QueryResponse
from rag_app.settings import AppSettings, load_settings

logger = logging.getLogger("rag_app.api.telemetry")


class HealthResponse(BaseModel):
    """Health check response payload."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"


class IngestResponse(BaseModel):
    """Ingestion endpoint response payload."""

    model_config = ConfigDict(extra="forbid")

    documents_loaded: int = Field(ge=0)
    chunks_created: int = Field(ge=0)
    chunks_upserted: int = Field(ge=0)
    jsonl_path: str | None = None


def create_app(
    *,
    settings: AppSettings | None = None,
    vector_store: RetrieverProtocol | None = None,
    bm25_store: RetrieverProtocol | None = None,
    retriever: RetrieverProtocol | None = None,
    reranker: RerankerProtocol | None = None,
    generator: GeneratorProtocol | None = None,
    llm_client: GenAIClientProtocol | None = None,
    pipeline: RAGPipeline | None = None,
    config_path: Path | str = Path("configs/pipeline.yaml"),
) -> FastAPI:
    """Create and configure the FastAPI application with injectable dependencies."""
    app = FastAPI(title="Production RAG API", version="0.1.0")
    app.add_middleware(RequestTracingMiddleware)
    app.state.settings = settings
    app.state.vector_store = vector_store
    app.state.bm25_store = bm25_store
    app.state.retriever = retriever
    app.state.reranker = reranker
    app.state.generator = generator
    app.state.llm_client = llm_client
    app.state.pipeline = pipeline
    app.state.config_path = Path(config_path)

    def _get_settings() -> AppSettings:
        if app.state.settings is None:
            app.state.settings = load_settings(app.state.config_path)
        return app.state.settings

    def _get_vector_store() -> RetrieverProtocol:
        if app.state.vector_store is None:
            cfg = _get_settings().pipeline
            app.state.vector_store = ChromaVectorStore(
                persist_directory=cfg.vector_store.persist_directory,
                collection_name=cfg.vector_store.collection_name,
                embeddings_config=cfg.embeddings,
                retrieval_config=cfg.retrieval,
            )
        return app.state.vector_store

    def _get_bm25_store() -> RetrieverProtocol:
        if app.state.bm25_store is None:
            cfg = _get_settings().pipeline
            app.state.bm25_store = BM25Store.from_jsonl(
                jsonl_path=cfg.retrieval.chunks_jsonl_path,
                retrieval_config=cfg.retrieval,
            )
        return app.state.bm25_store

    def _get_retriever() -> RetrieverProtocol:
        if app.state.retriever is None:
            cfg = _get_settings().pipeline
            app.state.retriever = HybridRetriever(
                vector_store=_get_vector_store(),
                bm25_store=_get_bm25_store(),
                retrieval_config=cfg.retrieval,
            )
        return app.state.retriever

    def _get_reranker() -> RerankerProtocol:
        if app.state.reranker is None:
            cfg = _get_settings().pipeline
            app.state.reranker = CrossEncoderReranker(reranker_config=cfg.reranker)
        return app.state.reranker

    def _get_generator() -> GeneratorProtocol:
        if app.state.generator is None:
            app.state.generator = AnswerGenerator(
                settings=_get_settings(),
                client=app.state.llm_client,
            )
        return app.state.generator

    def _get_pipeline() -> RAGPipeline:
        if app.state.pipeline is None:
            app.state.pipeline = RAGPipeline(
                retriever=_get_retriever(),
                reranker=_get_reranker(),
                generator=_get_generator(),
                config=_get_settings().pipeline,
            )
        return app.state.pipeline

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Serve the RAG Developer Inspector UI."""
        static_index = Path(__file__).resolve().parent / "static" / "index.html"
        return FileResponse(static_index, media_type="text/html")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Return service health status."""
        return HealthResponse(status="ok")

    @app.post("/ingest", response_model=IngestResponse)
    def ingest() -> IngestResponse:
        """Run directory ingestion and return created/upserted chunk counts."""
        store = app.state.vector_store
        chroma_store = store if isinstance(store, ChromaVectorStore) else None
        result = index_directory(
            config_path=app.state.config_path,
            vector_store=chroma_store,
        )
        return IngestResponse(
            documents_loaded=result.documents_loaded,
            chunks_created=result.chunks_created,
            chunks_upserted=result.chunks_upserted,
            jsonl_path=str(result.jsonl_path) if result.jsonl_path is not None else None,
        )

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest, http_request: Request) -> QueryResponse:
        """Retrieve, rerank, gate, generate, and verify a grounded answer."""
        start = time.perf_counter()
        result = _get_pipeline().run(request.query, top_k=request.top_k)
        answer = result["final_answer"]
        if answer is None:
            raise RuntimeError("RAGPipeline completed without producing a final_answer.")
        latency_ms = (time.perf_counter() - start) * 1000.0
        verification_result = result.get("verification_result")
        verification_valid = (
            verification_result.is_valid if verification_result is not None else True
        )
        reranked_chunks = result["reranked_chunks"]
        top_rerank_score: float | None = (
            reranked_chunks[0].score if reranked_chunks else None
        )
        evidence_sufficient = bool(result.get("evidence_sufficient", False))
        stage_timings_ms = dict(result.get("stage_timings_ms", {}))
        request_id: str | None = getattr(http_request.state, "request_id", None)

        telemetry_payload = {
            "event": "query_completed",
            "request_id": request_id,
            "evidence_sufficient": evidence_sufficient,
            "verification_valid": verification_valid,
            "top_rerank_score": top_rerank_score,
            "stage_timings_ms": stage_timings_ms,
            "total_latency_ms": round(latency_ms, 3),
        }
        logger.info(json.dumps(telemetry_payload))

        return QueryResponse(
            answer=answer,
            retrieved_chunks=reranked_chunks,
            latency_ms=latency_ms,
            evidence_sufficient=evidence_sufficient,
            stage_timings_ms=stage_timings_ms,
            verification_valid=verification_valid,
            request_id=request_id,
        )

    return app


app = create_app()
