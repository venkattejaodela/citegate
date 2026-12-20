"""BM25 lexical index and search store with code-friendly tokenization."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag_app.schemas.documents import DocumentChunk, RetrievedChunk
from rag_app.settings import RetrievalConfig, load_pipeline_config

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z0-9])|[A-Z]?[a-z0-9]+|[A-Z]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving technical identifiers and splitting sub-tokens.

    Each identifier (e.g., ``HTTPException``, ``response_model_exclude_unset``,
    ``OAuth2PasswordBearer``) is emitted as a full lowercased token, followed by
    its snake_case / camelCase sub-tokens when more than one sub-token exists.
    """
    tokens: list[str] = []
    for raw_ident in _IDENTIFIER_RE.findall(text):
        full_lower = raw_ident.lower()
        tokens.append(full_lower)

        sub_tokens: list[str] = []
        for underscore_part in raw_ident.split("_"):
            if not underscore_part:
                continue
            for camel_part in _CAMEL_PART_RE.findall(underscore_part):
                sub_tokens.append(camel_part.lower())

        if len(sub_tokens) > 1:
            tokens.extend(sub_tokens)

    return tokens


class BM25Store:
    """In-memory BM25Okapi lexical retriever over DocumentChunk objects."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        retrieval_config: RetrievalConfig | None = None,
    ) -> None:
        self._retrieval_config = retrieval_config

        deduped: list[DocumentChunk] = []
        seen_ids: set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in seen_ids:
                continue
            seen_ids.add(chunk.chunk_id)
            deduped.append(chunk)

        self._chunks = deduped
        if self._chunks:
            tokenized_corpus = [tokenize_for_bm25(chunk.text) for chunk in self._chunks]
            self._bm25: BM25Okapi | None = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def _get_retrieval_config(self) -> RetrievalConfig:
        if self._retrieval_config is None:
            self._retrieval_config = load_pipeline_config().retrieval
        return self._retrieval_config

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: Path | str | None = None,
        retrieval_config: RetrievalConfig | None = None,
    ) -> BM25Store:
        """Load DocumentChunks from a JSONL file and build a BM25Store."""
        cfg = retrieval_config if retrieval_config is not None else load_pipeline_config().retrieval
        path = Path(jsonl_path) if jsonl_path is not None else cfg.chunks_jsonl_path
        if not path.exists():
            raise FileNotFoundError(f"Chunks JSONL file not found: {path}")

        chunks: list[DocumentChunk] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                chunks.append(DocumentChunk.model_validate_json(stripped))

        return cls(chunks=chunks, retrieval_config=cfg)

    def count(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._chunks)

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Search indexed chunks by BM25 score and return top-k RetrievedChunks."""
        if not query.strip() or self._bm25 is None or not self._chunks:
            return []

        k = top_k if top_k is not None else self._get_retrieval_config().bm25_top_k
        if k <= 0:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        scored: list[tuple[DocumentChunk, float]] = [
            (chunk, float(score))
            for chunk, score in zip(self._chunks, raw_scores, strict=True)
            if float(score) > 0.0
        ]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))

        return [
            RetrievedChunk(
                chunk=chunk,
                score=score,
                rank=rank,
                retriever="bm25",
            )
            for rank, (chunk, score) in enumerate(scored[:k], start=1)
        ]
