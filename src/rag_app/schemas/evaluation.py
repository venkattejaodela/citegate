"""Evaluation dataset, per-question result, and aggregate report schemas."""

from pydantic import BaseModel, ConfigDict, Field

from rag_app.schemas.generation import GeneratedAnswer


class EvalSample(BaseModel):
    """A single golden Q&A evaluation example."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    ground_truth_answer: str
    expected_chunk_ids: list[str] = Field(default_factory=list)
    is_answerable: bool = True


class EvalResult(BaseModel):
    """Evaluation outcome for a single question."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    predicted_answer: GeneratedAnswer
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    citation_precision: float = Field(ge=0.0, le=1.0)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    abstention_correct: bool
    latency_ms: float = Field(ge=0.0)


class EvalReport(BaseModel):
    """Aggregate evaluation metrics across a dataset."""

    model_config = ConfigDict(extra="forbid")

    total_questions: int = Field(ge=0)
    avg_recall_at_k: float = Field(ge=0.0, le=1.0)
    avg_citation_precision: float = Field(ge=0.0, le=1.0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)
    avg_latency_ms: float = Field(ge=0.0)
    avg_faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    p95_latency_ms: float | None = Field(default=None, ge=0.0)
    results: list[EvalResult] = Field(default_factory=list)
