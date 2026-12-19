"""Unit tests for answer generation parsing and abstention handling."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from rag_app.generation.generator import _parse_generated_answer


def test_parse_generated_answer_abstention_with_empty_answer_uses_reason() -> None:
    payload = {
        "answer": "",
        "is_answerable": False,
        "claims": [],
        "abstention_reason": "The provided context does not mention the refund policy.",
    }
    response = SimpleNamespace(text=json.dumps(payload))

    result = _parse_generated_answer(response)

    assert result.is_answerable is False
    assert result.claims == []
    assert result.abstention_reason == "The provided context does not mention the refund policy."
    assert result.answer == "The provided context does not mention the refund policy."


def test_parse_generated_answer_abstention_with_whitespace_answer_uses_fallback() -> None:
    payload = {
        "answer": "   ",
        "is_answerable": False,
        "claims": [],
        "abstention_reason": None,
    }
    response = SimpleNamespace(text=json.dumps(payload))

    with pytest.raises(ValidationError, match="abstention_reason"):
        _parse_generated_answer(response)


def test_parse_generated_answer_answerable_with_empty_answer_still_fails() -> None:
    payload = {
        "answer": "",
        "is_answerable": True,
        "claims": [
            {
                "statement": "Supported claim.",
                "citations": [{"chunk_id": "doc1_chunk_0"}],
            }
        ],
    }
    response = SimpleNamespace(text=json.dumps(payload))

    with pytest.raises(ValidationError):
        _parse_generated_answer(response)
