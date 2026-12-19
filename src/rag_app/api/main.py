"""FastAPI application for document ingestion and grounded RAG querying."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from rag_app.generation.generator import AnswerGenerator, GenAIClientProtocol
from rag_app.ingestion.indexer import index_directory
from rag_app.retrieval.vector_store import ChromaVectorStore
from rag_app.schemas.documents import RetrievedChunk
from rag_app.schemas.generation import GeneratedAnswer, QueryRequest, QueryResponse
from rag_app.settings import AppSettings, load_settings


class RetrieverProtocol(Protocol):
    """Interface for dense or hybrid chunk retrieval."""

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Return top-k retrieved chunks for a query string."""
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
    generator: GeneratorProtocol | None = None,
    llm_client: GenAIClientProtocol | None = None,
    config_path: Path | str = Path("configs/pipeline.yaml"),
) -> FastAPI:
    """Create and configure the FastAPI application with injectable dependencies."""
    app = FastAPI(title="Production RAG API", version="0.1.0")
    app.state.settings = settings
    app.state.vector_store = vector_store
    app.state.generator = generator
    app.state.llm_client = llm_client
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

    def _get_generator() -> GeneratorProtocol:
        if app.state.generator is None:
            app.state.generator = AnswerGenerator(
                settings=_get_settings(),
                client=app.state.llm_client,
            )
        return app.state.generator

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
    def query(request: QueryRequest) -> QueryResponse:
        """Retrieve relevant chunks and generate a grounded answer."""
        start = time.perf_counter()
        retrieved_chunks = _get_vector_store().search(
            request.query,
            top_k=request.top_k,
        )
        answer = _get_generator().generate(request.query, retrieved_chunks)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return QueryResponse(
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            latency_ms=latency_ms,
        )

    return app


app = create_app()
