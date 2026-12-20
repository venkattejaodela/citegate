"""Offline unit tests for deterministic citation verification."""

from __future__ import annotations

import logging

import pytest

from rag_app.generation.citation_verifier import verify_citations
from rag_app.schemas.documents import DocumentChunk, DocumentMetadata, RetrievedChunk
from rag_app.schemas.generation import Citation, Claim, GeneratedAnswer


def _make_retrieved(chunk_id: str, text: str, rank: int = 1) -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        doc_id="doc-1",
        text=text,
        token_count=max(1, len(text.split())),
        content_hash=f"hash-{chunk_id}",
        metadata=DocumentMetadata(source_path="docs/guide.md"),
    )
    return RetrievedChunk(chunk=chunk, score=0.9, rank=rank, retriever="reranker")


def test_verify_citations_valid_answer_with_normalized_quote() -> None:
    """Valid chunk_ids and whitespace/case-normalized quotes pass verification."""
    retrieved = [
        _make_retrieved("c1", "Chunk overlap is   100 tokens by default."),
    ]
    answer = GeneratedAnswer(
        answer="The default chunk overlap is 100 tokens.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Default chunk overlap is 100 tokens.",
                citations=[
                    Citation(
                        chunk_id="c1",
                        quote="chunk overlap is 100 tokens",
                    )
                ],
            )
        ],
    )

    result = verify_citations(answer, retrieved)

    assert result.is_valid is True
    assert result.invalid_chunk_ids == []
    assert result.uncited_claims == []
    assert result.unmatched_quotes == []
    assert result.verified_answer == answer


def test_verify_citations_hallucinated_chunk_id_triggers_safe_abstention() -> None:
    """Hallucinated chunk_id fails verification and triggers safe abstention."""
    retrieved = [_make_retrieved("c1", "Valid context text.")]
    answer = GeneratedAnswer(
        answer="Something unsupported.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Unsupported claim.",
                citations=[Citation(chunk_id="hallucinated-99", quote="Valid context")],
            )
        ],
    )

    result = verify_citations(answer, retrieved)

    assert result.is_valid is False
    assert result.invalid_chunk_ids == ["hallucinated-99"]
    assert result.verified_answer.is_answerable is False
    assert result.verified_answer.claims == []
    assert result.verified_answer.abstention_reason is not None
    assert "hallucinated-99" in result.verified_answer.abstention_reason


def test_verify_citations_empty_claims_on_answerable_triggers_abstention() -> None:
    """Answerable response with empty claims triggers safe abstention."""
    retrieved = [_make_retrieved("c1", "Some context.")]
    answer = GeneratedAnswer.model_construct(
        answer="Claimless answer.",
        is_answerable=True,
        claims=[],
        abstention_reason=None,
    )

    result = verify_citations(answer, retrieved)

    assert result.is_valid is False
    assert len(result.uncited_claims) == 1
    assert result.verified_answer.is_answerable is False
    assert result.verified_answer.claims == []
    assert result.verified_answer.abstention_reason is not None


def test_verify_citations_uncited_claim_triggers_abstention() -> None:
    """Answerable response with a claim missing citations triggers safe abstention."""
    retrieved = [_make_retrieved("c1", "Some context.")]
    answer = GeneratedAnswer.model_construct(
        answer="Answer with uncited claim.",
        is_answerable=True,
        claims=[Claim(statement="Uncited statement.", citations=[])],
        abstention_reason=None,
    )

    result = verify_citations(answer, retrieved)

    assert result.is_valid is False
    assert result.uncited_claims == ["Uncited statement."]
    assert result.verified_answer.is_answerable is False
    assert result.verified_answer.claims == []


def test_verify_citations_unmatched_quote_warns_without_abstention(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unmatched quote logs a warning and flags quote without causing false abstention."""
    retrieved = [_make_retrieved("c1", "RRF uses k equals 60.")]
    answer = GeneratedAnswer(
        answer="RRF uses k=60.",
        is_answerable=True,
        claims=[
            Claim(
                statement="RRF uses k=60.",
                citations=[Citation(chunk_id="c1", quote="paraphrased quote not in chunk")],
            )
        ],
    )

    with caplog.at_level(logging.WARNING):
        result = verify_citations(answer, retrieved)

    assert result.is_valid is True
    assert result.invalid_chunk_ids == []
    assert result.uncited_claims == []
    assert result.unmatched_quotes == ["paraphrased quote not in chunk"]
    assert result.verified_answer == answer
    assert "did not match chunk c1" in caplog.text


def test_verify_citations_strict_false_preserves_original_answer() -> None:
    """When strict_abstention_on_failure=False, invalid answer is preserved."""
    retrieved = [_make_retrieved("c1", "Real chunk.")]
    answer = GeneratedAnswer(
        answer="Claim with bad id.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Bad claim.",
                citations=[Citation(chunk_id="bad-id", quote="nope")],
            )
        ],
    )

    result = verify_citations(answer, retrieved, strict_abstention_on_failure=False)

    assert result.is_valid is False
    assert result.invalid_chunk_ids == ["bad-id"]
    assert result.verified_answer == answer


def test_verify_citations_clean_abstention_passes() -> None:
    """Clean abstention (is_answerable=False, claims=[]) passes verification."""
    retrieved = [_make_retrieved("c1", "Unrelated context.")]
    answer = GeneratedAnswer(
        answer="I cannot answer this based on the provided context.",
        is_answerable=False,
        claims=[],
        abstention_reason="Context does not mention the requested topic.",
    )

    result = verify_citations(answer, retrieved)

    assert result.is_valid is True
    assert result.invalid_chunk_ids == []
    assert result.uncited_claims == []
    assert result.unmatched_quotes == []
    assert result.verified_answer == answer
