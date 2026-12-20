"""Deterministic citation verification and strict abstention enforcement."""

from __future__ import annotations

import logging

from pydantic import BaseModel, ConfigDict, Field

from rag_app.schemas.documents import RetrievedChunk
from rag_app.schemas.generation import GeneratedAnswer

logger = logging.getLogger(__name__)


class CitationVerificationResult(BaseModel):
    """Result of deterministic citation verification for a generated answer."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    invalid_chunk_ids: list[str] = Field(default_factory=list)
    uncited_claims: list[str] = Field(default_factory=list)
    unmatched_quotes: list[str] = Field(default_factory=list)
    verified_answer: GeneratedAnswer


def _normalize_text(text: str) -> str:
    """Normalize whitespace and casing for substring quote matching."""
    return " ".join(text.lower().split())


def _build_safe_abstention(
    invalid_chunk_ids: list[str],
    uncited_claims: list[str],
) -> GeneratedAnswer:
    """Construct a schema-valid abstention answer after citation verification failure."""
    reasons: list[str] = []
    if invalid_chunk_ids:
        reasons.append(f"invalid chunk_ids: {', '.join(invalid_chunk_ids)}")
    if uncited_claims:
        reasons.append(f"{len(uncited_claims)} uncited or missing claim(s)")
    detail = "; ".join(reasons) if reasons else "citation verification failed"
    reason = f"Citation verification failed ({detail})."
    return GeneratedAnswer(
        answer="I cannot answer this question because the citations could not be verified.",
        is_answerable=False,
        claims=[],
        abstention_reason=reason,
    )


def verify_citations(
    answer: GeneratedAnswer,
    retrieved_chunks: list[RetrievedChunk],
    strict_abstention_on_failure: bool = True,
) -> CitationVerificationResult:
    """Verify that all claims cite retrieved chunk_ids and log unmatched quotes."""
    if not answer.is_answerable:
        reason = (
            answer.abstention_reason.strip()
            if answer.abstention_reason and answer.abstention_reason.strip()
            else "The provided context does not support answering this question."
        )
        normalized_answer = (
            answer
            if not answer.claims and answer.abstention_reason == reason
            else GeneratedAnswer(
                answer=answer.answer,
                is_answerable=False,
                claims=[],
                abstention_reason=reason,
            )
        )
        return CitationVerificationResult(
            is_valid=True,
            invalid_chunk_ids=[],
            uncited_claims=[],
            unmatched_quotes=[],
            verified_answer=normalized_answer,
        )

    chunks_by_id = {item.chunk.chunk_id: item.chunk for item in retrieved_chunks}
    invalid_chunk_ids: list[str] = []
    uncited_claims: list[str] = []
    unmatched_quotes: list[str] = []

    if not answer.claims:
        uncited_claims.append("Answer marked answerable with no supporting claims.")

    for claim in answer.claims:
        if not claim.citations:
            uncited_claims.append(claim.statement)
            continue

        for citation in claim.citations:
            chunk = chunks_by_id.get(citation.chunk_id)
            if chunk is None:
                if citation.chunk_id not in invalid_chunk_ids:
                    invalid_chunk_ids.append(citation.chunk_id)
                continue

            if citation.quote is not None and citation.quote.strip():
                if _normalize_text(citation.quote) not in _normalize_text(chunk.text):
                    unmatched_quotes.append(citation.quote)
                    logger.warning(
                        "Citation quote did not match chunk %s: %r",
                        citation.chunk_id,
                        citation.quote,
                    )

    has_hard_failure = bool(invalid_chunk_ids or uncited_claims)
    is_valid = not has_hard_failure

    verified_answer = (
        _build_safe_abstention(invalid_chunk_ids, uncited_claims)
        if has_hard_failure and strict_abstention_on_failure
        else answer
    )

    return CitationVerificationResult(
        is_valid=is_valid,
        invalid_chunk_ids=invalid_chunk_ids,
        uncited_claims=uncited_claims,
        unmatched_quotes=unmatched_quotes,
        verified_answer=verified_answer,
    )
