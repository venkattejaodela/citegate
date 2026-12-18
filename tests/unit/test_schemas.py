"""Smoke tests for core Pydantic v2 schemas."""

import pytest
from pydantic import ValidationError

from rag_app.schemas.documents import DocumentChunk, DocumentMetadata, RetrievedChunk
from rag_app.schemas.evaluation import EvalReport, EvalResult, EvalSample
from rag_app.schemas.generation import (
    Citation,
    Claim,
    GeneratedAnswer,
    QueryRequest,
    QueryResponse,
)
from rag_app.schemas.state import RAGState


def _sample_chunk() -> RetrievedChunk:
    metadata = DocumentMetadata(
        source_path="data/raw/guide.pdf",
        title="Guide",
        section_heading="Overview",
        page_number=1,
    )
    chunk = DocumentChunk(
        chunk_id="doc1_chunk_0",
        doc_id="doc1",
        text="RAG systems ground answers in retrieved context.",
        token_count=9,
        content_hash="abc123",
        metadata=metadata,
    )
    return RetrievedChunk(chunk=chunk, score=0.92, rank=1, retriever="dense")


def test_generated_answer_valid_answerable() -> None:
    answer = GeneratedAnswer(
        answer="RAG systems ground answers in retrieved context.",
        is_answerable=True,
        claims=[
            Claim(
                statement="RAG systems ground answers in retrieved context.",
                citations=[Citation(chunk_id="doc1_chunk_0", page=1)],
            )
        ],
    )
    assert answer.is_answerable is True
    assert len(answer.claims) == 1


def test_generated_answer_valid_abstention() -> None:
    answer = GeneratedAnswer(
        answer="I cannot answer this from the provided documents.",
        is_answerable=False,
        claims=[],
        abstention_reason="No relevant chunks were retrieved.",
    )
    assert answer.is_answerable is False
    assert answer.abstention_reason is not None


def test_generated_answer_requires_claims_when_answerable() -> None:
    with pytest.raises(ValidationError, match="claims must be non-empty"):
        GeneratedAnswer(
            answer="Some answer.",
            is_answerable=True,
            claims=[],
        )


def test_generated_answer_requires_citations_on_each_claim() -> None:
    with pytest.raises(ValidationError, match="at least one citation"):
        GeneratedAnswer(
            answer="Some answer.",
            is_answerable=True,
            claims=[Claim(statement="Unsupported claim.", citations=[])],
        )


def test_generated_answer_forbids_claims_when_abstaining() -> None:
    with pytest.raises(ValidationError, match="claims must be empty"):
        GeneratedAnswer(
            answer="Cannot answer.",
            is_answerable=False,
            claims=[
                Claim(
                    statement="Unexpected claim.",
                    citations=[Citation(chunk_id="doc1_chunk_0")],
                )
            ],
            abstention_reason="Insufficient context.",
        )


def test_generated_answer_requires_abstention_reason() -> None:
    with pytest.raises(ValidationError, match="abstention_reason"):
        GeneratedAnswer(
            answer="Cannot answer.",
            is_answerable=False,
            claims=[],
            abstention_reason="   ",
        )


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        QueryRequest(query="What is RAG?", unknown_field="nope")  # type: ignore[call-arg]


def test_other_schemas_smoke() -> None:
    retrieved = _sample_chunk()
    answer = GeneratedAnswer(
        answer="Grounded answer.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Grounded claim.",
                citations=[Citation(chunk_id=retrieved.chunk.chunk_id)],
            )
        ],
    )
    response = QueryResponse(answer=answer, retrieved_chunks=[retrieved], latency_ms=12.5)
    sample = EvalSample(
        question_id="q1",
        question="What is RAG?",
        ground_truth_answer="Retrieval-augmented generation.",
        expected_chunk_ids=["doc1_chunk_0"],
    )
    result = EvalResult(
        question_id=sample.question_id,
        predicted_answer=answer,
        retrieved_chunk_ids=["doc1_chunk_0"],
        citation_precision=1.0,
        recall_at_k=1.0,
        abstention_correct=True,
        latency_ms=12.5,
    )
    report = EvalReport(
        total_questions=1,
        avg_recall_at_k=1.0,
        avg_citation_precision=1.0,
        abstention_accuracy=1.0,
        avg_latency_ms=12.5,
        avg_faithfulness=0.95,
        p95_latency_ms=12.5,
        results=[result],
    )
    state = RAGState(query="What is RAG?", retrieved_chunks=[retrieved])

    assert response.answer.is_answerable is True
    assert report.avg_faithfulness == 0.95
    assert state.retry_count == 0
