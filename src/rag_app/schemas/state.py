"""Orchestration state schema for the RAG pipeline."""

from pydantic import BaseModel, ConfigDict, Field

from rag_app.schemas.documents import RetrievedChunk
from rag_app.schemas.generation import GeneratedAnswer


class RAGState(BaseModel):
    """Mutable pipeline state passed across retrieval, generation, and verification."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    reranked_chunks: list[RetrievedChunk] = Field(default_factory=list)
    generated_answer: GeneratedAnswer | None = None
    verification_passed: bool = False
    retry_count: int = Field(default=0, ge=0)
    error: str | None = None
