"""Generation, citation, and API request/response schemas."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_app.schemas.documents import RetrievedChunk


class Citation(BaseModel):
    """Reference to a retrieved chunk supporting a claim."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    quote: str | None = None
    page: int | None = Field(default=None, ge=1)


class Claim(BaseModel):
    """A single factual statement backed by one or more citations."""

    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)


class GeneratedAnswer(BaseModel):
    """Structured RAG response enforcing grounded claims or explicit abstention."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    is_answerable: bool
    claims: list[Claim] = Field(default_factory=list)
    abstention_reason: str | None = None

    @model_validator(mode="after")
    def validate_grounding_and_abstention(self) -> "GeneratedAnswer":
        """Enforce cited claims when answerable and empty claims + reason when abstaining."""
        if self.is_answerable:
            if not self.claims:
                raise ValueError("claims must be non-empty when is_answerable is True")
            for idx, claim in enumerate(self.claims):
                if not claim.citations:
                    raise ValueError(
                        f"claim at index {idx} must include at least one citation "
                        "when is_answerable is True"
                    )
        else:
            if self.claims:
                raise ValueError("claims must be empty when is_answerable is False")
            if not self.abstention_reason or not self.abstention_reason.strip():
                raise ValueError(
                    "abstention_reason must be a non-empty string when is_answerable is False"
                )
        return self


class QueryRequest(BaseModel):
    """Incoming query payload for the RAG API."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)


class QueryResponse(BaseModel):
    """Outgoing response payload for the RAG API."""

    model_config = ConfigDict(extra="forbid")

    answer: GeneratedAnswer
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
    evidence_sufficient: bool = True
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    verification_valid: bool = True
    request_id: str | None = None
