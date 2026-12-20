"""Integration tests for the FastAPI RAG service."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rag_app.api.main import create_app
from rag_app.schemas.documents import DocumentChunk, DocumentMetadata, RetrievedChunk
from rag_app.schemas.generation import Citation, Claim, GeneratedAnswer, QueryResponse
from rag_app.settings import load_settings


def _sample_retrieved_chunk() -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id="chunk-001",
        doc_id="doc-001",
        text="Retention policy requires deleting temporary logs after 30 days.",
        token_count=10,
        content_hash="hash-001",
        metadata=DocumentMetadata(
            source_path="docs/security.md",
            title="Security Guide",
            section_heading="Log Retention",
            page_number=2,
        ),
    )
    return RetrievedChunk(chunk=chunk, score=0.92, rank=1, retriever="dense")


class FakeRetriever:
    """In-memory mock retriever for API integration tests."""

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls: list[tuple[str, int | None]] = []

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self.calls.append((query, top_k))
        if top_k is None:
            return list(self._chunks)
        return list(self._chunks[:top_k])


class FakeReranker:
    """In-memory mock reranker for offline API integration tests."""

    def __init__(self, score_override: float | None = None) -> None:
        self._score_override = score_override
        self.calls: list[tuple[str, int, int | None]] = []

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, len(candidates), top_k))
        selected = candidates if top_k is None else candidates[:top_k]
        return [
            RetrievedChunk(
                chunk=item.chunk,
                score=self._score_override if self._score_override is not None else item.score,
                rank=idx,
                retriever="reranker",
            )
            for idx, item in enumerate(selected, start=1)
        ]


@dataclass
class _FakeResponse:
    text: str | None = None


class _FakeModelsNamespace:
    def __init__(self, answer: GeneratedAnswer) -> None:
        self._answer = answer
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: Any,
    ) -> _FakeResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return _FakeResponse(text=self._answer.model_dump_json())


class FakeGenAIClient:
    """Mock Google GenAI client capturing structured-output requests."""

    def __init__(self, answer: GeneratedAnswer) -> None:
        self.models = _FakeModelsNamespace(answer)


def test_root_serves_inspector_html() -> None:
    """GET / returns 200 with the dark-mode RAG Inspector HTML page."""
    app = create_app(
        settings=load_settings(env_file=None),
        retriever=FakeRetriever([]),
        reranker=FakeReranker(),
    )
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "RAG // INSPECTOR" in response.text


def test_health_endpoint() -> None:
    """GET /health returns 200 OK with status ok."""
    app = create_app(
        settings=load_settings(env_file=None),
        retriever=FakeRetriever([]),
        reranker=FakeReranker(),
    )
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_answerable_returns_grounded_response() -> None:
    """POST /query returns a validated QueryResponse with citations for answerable queries."""
    chunk = _sample_retrieved_chunk()
    retriever = FakeRetriever([chunk])
    reranker = FakeReranker()
    expected_answer = GeneratedAnswer(
        answer="Temporary logs must be deleted after 30 days.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Temporary logs must be deleted after 30 days.",
                citations=[
                    Citation(
                        chunk_id="chunk-001",
                        quote="deleting temporary logs after 30 days",
                        page=2,
                    )
                ],
            )
        ],
    )
    llm_client = FakeGenAIClient(expected_answer)
    app = create_app(
        settings=load_settings(env_file=None),
        retriever=retriever,
        reranker=reranker,
        llm_client=llm_client,
    )
    client = TestClient(app)

    response = client.post(
        "/query",
        json={"query": "How long are temporary logs kept?", "top_k": 3},
    )

    assert response.status_code == 200
    payload = QueryResponse.model_validate(response.json())
    assert payload.answer.is_answerable is True
    assert payload.answer.claims[0].citations[0].chunk_id == "chunk-001"
    assert len(payload.retrieved_chunks) == 1
    assert payload.retrieved_chunks[0].retriever == "reranker"
    assert payload.latency_ms >= 0.0
    assert payload.evidence_sufficient is True
    assert payload.verification_valid is True
    assert set(payload.stage_timings_ms.keys()) >= {
        "retrieve",
        "rerank",
        "generate",
        "verify_citations",
    }
    assert all(duration >= 0.0 for duration in payload.stage_timings_ms.values())
    assert retriever.calls == [("How long are temporary logs kept?", 15)]
    assert reranker.calls == [("How long are temporary logs kept?", 1, 3)]

    assert len(llm_client.models.calls) == 1
    call = llm_client.models.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert "chunk-001" in call["contents"]
    assert "docs/security.md" in call["contents"]
    assert "Log Retention" in call["contents"]
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].response_schema is None
    assert call["config"].response_json_schema == GeneratedAnswer.model_json_schema()


def test_query_unanswerable_from_llm_abstention() -> None:
    """POST /query returns an abstention QueryResponse when context is insufficient."""
    chunk = _sample_retrieved_chunk()
    retriever = FakeRetriever([chunk])
    reranker = FakeReranker()
    abstention = GeneratedAnswer(
        answer="I cannot determine the CEO's favorite color from the provided documents.",
        is_answerable=False,
        claims=[],
        abstention_reason="The retrieved context only covers log retention policies.",
    )
    llm_client = FakeGenAIClient(abstention)
    app = create_app(
        settings=load_settings(env_file=None),
        retriever=retriever,
        reranker=reranker,
        llm_client=llm_client,
    )
    client = TestClient(app)

    response = client.post("/query", json={"query": "What is the CEO's favorite color?"})

    assert response.status_code == 200
    payload = QueryResponse.model_validate(response.json())
    assert payload.answer.is_answerable is False
    assert payload.answer.claims == []
    assert payload.answer.abstention_reason is not None
    assert len(llm_client.models.calls) == 1


def test_query_unanswerable_short_circuits_when_no_chunks_retrieved() -> None:
    """POST /query abstains without calling Gemini when retrieval returns no chunks."""
    retriever = FakeRetriever([])
    reranker = FakeReranker()
    unused_answer = GeneratedAnswer(
        answer="Unused",
        is_answerable=False,
        claims=[],
        abstention_reason="Unused",
    )
    llm_client = FakeGenAIClient(unused_answer)
    app = create_app(
        settings=load_settings(env_file=None),
        retriever=retriever,
        reranker=reranker,
        llm_client=llm_client,
    )
    client = TestClient(app)

    response = client.post("/query", json={"query": "Anything there?"})

    assert response.status_code == 200
    payload = QueryResponse.model_validate(response.json())
    assert payload.answer.is_answerable is False
    assert payload.answer.claims == []
    assert payload.answer.abstention_reason is not None
    assert payload.retrieved_chunks == []
    assert payload.evidence_sufficient is False
    assert payload.verification_valid is True
    assert "abstain" in payload.stage_timings_ms
    assert llm_client.models.calls == []


def test_request_id_auto_generated_when_omitted(caplog: pytest.LogCaptureFixture) -> None:
    """Middleware generates a UUID4 X-Request-ID and emits structured JSON access logs."""
    app = create_app(
        settings=load_settings(env_file=None),
        retriever=FakeRetriever([]),
        reranker=FakeReranker(),
    )
    client = TestClient(app)

    with caplog.at_level(logging.INFO, logger="rag_app.api.telemetry"):
        response = client.get("/health")

    assert response.status_code == 200
    request_id = response.headers.get("X-Request-ID")
    assert request_id is not None
    parsed_uuid = uuid.UUID(request_id)
    assert parsed_uuid.version == 4

    telemetry_records = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "rag_app.api.telemetry"
    ]
    assert len(telemetry_records) == 1
    access_log = telemetry_records[0]
    assert access_log["request_id"] == request_id
    assert access_log["method"] == "GET"
    assert access_log["path"] == "/health"
    assert access_log["status_code"] == 200
    assert isinstance(access_log["latency_ms"], float)
    assert access_log["latency_ms"] >= 0.0
    assert "timestamp" in access_log


def test_request_id_propagated_and_telemetry_logged_on_query(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Caller-supplied X-Request-ID is echoed in headers, QueryResponse, and JSON logs."""
    chunk = _sample_retrieved_chunk()
    retriever = FakeRetriever([chunk])
    reranker = FakeReranker()
    expected_answer = GeneratedAnswer(
        answer="Temporary logs must be deleted after 30 days.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Temporary logs must be deleted after 30 days.",
                citations=[
                    Citation(
                        chunk_id="chunk-001",
                        quote="deleting temporary logs after 30 days",
                        page=2,
                    )
                ],
            )
        ],
    )
    llm_client = FakeGenAIClient(expected_answer)
    app = create_app(
        settings=load_settings(env_file=None),
        retriever=retriever,
        reranker=reranker,
        llm_client=llm_client,
    )
    client = TestClient(app)

    supplied_id = "trace-req-12345"
    with caplog.at_level(logging.INFO, logger="rag_app.api.telemetry"):
        response = client.post(
            "/query",
            headers={"X-Request-ID": supplied_id},
            json={"query": "How long are temporary logs kept?", "top_k": 3},
        )

    assert response.status_code == 200
    assert response.headers.get("X-Request-ID") == supplied_id
    payload = QueryResponse.model_validate(response.json())
    assert payload.request_id == supplied_id

    telemetry_records = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "rag_app.api.telemetry"
    ]
    assert len(telemetry_records) == 2

    query_log = next(rec for rec in telemetry_records if rec.get("event") == "query_completed")
    assert query_log["request_id"] == supplied_id
    assert query_log["evidence_sufficient"] is True
    assert query_log["verification_valid"] is True
    assert query_log["top_rerank_score"] == 0.92
    assert isinstance(query_log["stage_timings_ms"], dict)
    assert query_log["total_latency_ms"] >= 0.0

    access_log = next(rec for rec in telemetry_records if "method" in rec)
    assert access_log["request_id"] == supplied_id
    assert access_log["method"] == "POST"
    assert access_log["path"] == "/query"
    assert access_log["status_code"] == 200
