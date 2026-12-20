"""Offline unit tests for LangGraph RAG orchestration."""

from __future__ import annotations

from collections.abc import Sequence

from rag_app.orchestration.graph import RAGPipeline
from rag_app.schemas.documents import DocumentChunk, DocumentMetadata, RetrievedChunk
from rag_app.schemas.generation import Citation, Claim, GeneratedAnswer
from rag_app.settings import load_pipeline_config


def _make_chunk(chunk_id: str, text: str, score: float, rank: int = 1) -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        doc_id="doc-1",
        text=text,
        token_count=max(1, len(text.split())),
        content_hash=f"hash-{chunk_id}",
        metadata=DocumentMetadata(
            source_path="docs/policy.md",
            title="Policy",
            section_heading="Retention",
            page_number=1,
        ),
    )
    return RetrievedChunk(chunk=chunk, score=score, rank=rank, retriever="hybrid")


class StubRetriever:
    """In-memory stub retriever recording search calls."""

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls: list[tuple[str, int | None]] = []

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self.calls.append((query, top_k))
        if top_k is None:
            return list(self._chunks)
        return list(self._chunks[:top_k])


class StubReranker:
    """In-memory stub reranker assigning deterministic scores."""

    def __init__(self, scores_by_id: dict[str, float] | None = None) -> None:
        self._scores_by_id = scores_by_id or {}
        self.calls: list[tuple[str, int, int | None]] = []

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, len(candidates), top_k))
        scored = [
            RetrievedChunk(
                chunk=item.chunk,
                score=self._scores_by_id.get(item.chunk.chunk_id, item.score),
                rank=idx,
                retriever="reranker",
            )
            for idx, item in enumerate(candidates, start=1)
        ]
        scored.sort(key=lambda item: (-item.score, item.rank, item.chunk.chunk_id))
        limit = top_k if top_k is not None else len(scored)
        return [
            RetrievedChunk(
                chunk=item.chunk,
                score=item.score,
                rank=rank,
                retriever="reranker",
            )
            for rank, item in enumerate(scored[:limit], start=1)
        ]


class StubGenerator:
    """In-memory stub answer generator counting invocations."""

    def __init__(self, answer: GeneratedAnswer) -> None:
        self._answer = answer
        self.call_count = 0
        self.calls: list[tuple[str, list[str]]] = []

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        self.call_count += 1
        self.calls.append((question, [item.chunk.chunk_id for item in retrieved_chunks]))
        return self._answer


def test_graph_happy_path_returns_verified_answer() -> None:
    """Happy path runs retrieve -> rerank -> generate -> verify_citations."""
    config = load_pipeline_config()
    candidates = [
        _make_chunk("c1", "Temporary logs are retained for 30 days.", score=0.4, rank=1),
        _make_chunk("c2", "Backups are encrypted with AES-256.", score=0.3, rank=2),
    ]
    retriever = StubRetriever(candidates)
    reranker = StubReranker(scores_by_id={"c1": 0.88, "c2": 0.25})
    expected_answer = GeneratedAnswer(
        answer="Temporary logs are retained for 30 days.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Temporary logs are retained for 30 days.",
                citations=[
                    Citation(
                        chunk_id="c1",
                        quote="Temporary logs are retained for 30 days.",
                        page=1,
                    )
                ],
            )
        ],
    )
    generator = StubGenerator(expected_answer)
    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        config=config,
    )

    state = pipeline.run("How long are temporary logs kept?", top_k=2)

    assert retriever.calls == [
        ("How long are temporary logs kept?", config.reranker.candidate_top_k),
    ]
    assert reranker.calls == [("How long are temporary logs kept?", 2, 2)]
    assert generator.call_count == 1
    assert state["evidence_sufficient"] is True
    assert state["draft_answer"] == expected_answer
    assert state["final_answer"] == expected_answer
    assert state["verification_result"] is not None
    assert state["verification_result"].is_valid is True
    assert set(state["stage_timings_ms"]) == {
        "retrieve",
        "rerank",
        "generate",
        "verify_citations",
    }


def test_graph_short_circuits_to_abstain_when_score_below_threshold() -> None:
    """Evidence gate routes to abstain and never calls generator when top score is too low."""
    config = load_pipeline_config()
    low_score = config.reranker.min_score_threshold - 0.1
    candidates = [
        _make_chunk("c1", "Unrelated text about office hours.", score=0.5, rank=1),
    ]
    retriever = StubRetriever(candidates)
    reranker = StubReranker(scores_by_id={"c1": low_score})
    unused_answer = GeneratedAnswer(
        answer="Should not be generated.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Unused.",
                citations=[Citation(chunk_id="c1")],
            )
        ],
    )
    generator = StubGenerator(unused_answer)
    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        config=config,
    )

    state = pipeline.run("What is the database password?")

    assert generator.call_count == 0
    assert state["evidence_sufficient"] is False
    assert state["draft_answer"] is None
    assert state["verification_result"] is None
    assert state["final_answer"] is not None
    assert state["final_answer"].is_answerable is False
    assert state["final_answer"].claims == []
    assert (
        state["final_answer"].abstention_reason
        == "Insufficient evidence: top rerank score below threshold."
    )
    assert set(state["stage_timings_ms"]) == {"retrieve", "rerank", "abstain"}


def test_graph_short_circuits_to_abstain_when_candidates_empty() -> None:
    """Evidence gate routes to abstain and never calls generator when retrieval returns nothing."""
    config = load_pipeline_config()
    retriever = StubRetriever([])
    reranker = StubReranker()
    generator = StubGenerator(
        GeneratedAnswer(
            answer="Unused",
            is_answerable=False,
            claims=[],
            abstention_reason="Unused",
        )
    )
    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        config=config,
    )

    state = pipeline.run("Anything in the docs?")

    assert generator.call_count == 0
    assert state["candidates"] == []
    assert state["reranked_chunks"] == []
    assert state["evidence_sufficient"] is False
    assert state["final_answer"] is not None
    assert state["final_answer"].is_answerable is False
    assert state["final_answer"].claims == []
    assert (
        state["final_answer"].abstention_reason
        == "Insufficient evidence: top rerank score below threshold."
    )


def test_graph_citation_failure_forces_safe_abstention() -> None:
    """Hallucinated chunk_id in generated answer triggers deterministic safe abstention."""
    config = load_pipeline_config()
    candidates = [
        _make_chunk("c1", "Temporary logs are retained for 30 days.", score=0.9, rank=1),
    ]
    retriever = StubRetriever(candidates)
    reranker = StubReranker(scores_by_id={"c1": 0.92})
    hallucinated_answer = GeneratedAnswer(
        answer="Logs are kept for 90 days.",
        is_answerable=True,
        claims=[
            Claim(
                statement="Logs are kept for 90 days.",
                citations=[Citation(chunk_id="hallucinated-999", quote="kept for 90 days")],
            )
        ],
    )
    generator = StubGenerator(hallucinated_answer)
    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        config=config,
    )

    state = pipeline.run("How long are temporary logs kept?")

    assert generator.call_count == 1
    assert state["evidence_sufficient"] is True
    assert state["draft_answer"] == hallucinated_answer
    assert state["verification_result"] is not None
    assert state["verification_result"].is_valid is False
    assert state["verification_result"].invalid_chunk_ids == ["hallucinated-999"]
    assert state["final_answer"] is not None
    assert state["final_answer"].is_answerable is False
    assert state["final_answer"].claims == []
    assert state["final_answer"].abstention_reason is not None
    assert "hallucinated-999" in state["final_answer"].abstention_reason
