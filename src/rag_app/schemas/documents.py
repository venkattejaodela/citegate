"""Document and retrieval chunk schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentMetadata(BaseModel):
    """Metadata associated with a source document or chunk."""

    model_config = ConfigDict(extra="forbid")

    source_path: str
    title: str | None = None
    section_heading: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """A normalized, deduplicable text chunk extracted from a source document."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)
    content_hash: str = Field(min_length=1)
    metadata: DocumentMetadata


class RetrievedChunk(BaseModel):
    """A chunk returned by a retrieval or reranking stage."""

    model_config = ConfigDict(extra="forbid")

    chunk: DocumentChunk
    score: float
    rank: int = Field(ge=1)
    retriever: Literal["dense", "bm25", "hybrid", "reranker"]
