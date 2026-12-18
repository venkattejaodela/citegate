"""Deterministic text chunker with overlap and SHA-256 deduplication."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

from rag_app.ingestion.loader import LoadedDocument
from rag_app.schemas.documents import DocumentChunk
from rag_app.settings import IngestionConfig, load_pipeline_config

_TOKEN_RE = re.compile(r"\S+")


def tokenize(text: str) -> list[str]:
    """Split text into deterministic whitespace-delimited tokens."""
    return _TOKEN_RE.findall(text)


def count_tokens(text: str) -> int:
    """Count the number of tokens in text."""
    return len(_TOKEN_RE.findall(text))


def compute_content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest for normalized chunk text."""
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _make_chunk_id(doc_id: str, chunk_index: int, content_hash: str) -> str:
    """Build a stable chunk identifier from document ID, index, and content hash."""
    return f"{doc_id}_c{chunk_index:04d}_{content_hash[:8]}"


def _slice_token_ranges(total_tokens: int, config: IngestionConfig) -> list[tuple[int, int]]:
    """Compute (start_token, end_token) ranges respecting config size and overlap."""
    if total_tokens <= 0:
        return []
    if total_tokens <= config.max_chunk_tokens:
        return [(0, total_tokens)]

    ranges: list[tuple[int, int]] = []
    start = 0
    step = config.chunk_size_tokens - config.chunk_overlap_tokens

    while start < total_tokens:
        if total_tokens - start <= config.max_chunk_tokens:
            ranges.append((start, total_tokens))
            break
        end = start + config.chunk_size_tokens
        ranges.append((start, end))
        start += step

    return ranges


def chunk_document(
    document: LoadedDocument,
    config: IngestionConfig | None = None,
    *,
    start_index: int = 0,
    seen_hashes: set[str] | None = None,
) -> list[DocumentChunk]:
    """Split a single LoadedDocument into deduplicated DocumentChunk objects.

    Documents or sections shorter than ``config.min_chunk_tokens`` are kept as
    a single chunk rather than dropped.
    """
    cfg = config if config is not None else load_pipeline_config().ingestion
    matches = list(_TOKEN_RE.finditer(document.text))
    if not matches:
        return []

    ranges = _slice_token_ranges(len(matches), cfg)
    chunks: list[DocumentChunk] = []
    next_index = start_index

    for start_tok, end_tok in ranges:
        char_start = matches[start_tok].start()
        char_end = matches[end_tok - 1].end()
        chunk_text = document.text[char_start:char_end]
        content_hash = compute_content_hash(chunk_text)

        if seen_hashes is not None:
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)

        chunks.append(
            DocumentChunk(
                chunk_id=_make_chunk_id(document.doc_id, next_index, content_hash),
                doc_id=document.doc_id,
                text=chunk_text,
                token_count=end_tok - start_tok,
                content_hash=content_hash,
                metadata=document.metadata.model_copy(deep=True),
            )
        )
        next_index += 1

    return chunks


def chunk_documents(
    documents: Sequence[LoadedDocument],
    config: IngestionConfig | None = None,
) -> list[DocumentChunk]:
    """Chunk a sequence of LoadedDocument objects with global content deduplication."""
    cfg = config if config is not None else load_pipeline_config().ingestion
    seen_hashes: set[str] = set()
    doc_chunk_counts: dict[str, int] = {}
    all_chunks: list[DocumentChunk] = []

    for document in documents:
        start_index = doc_chunk_counts.get(document.doc_id, 0)
        doc_chunks = chunk_document(
            document,
            config=cfg,
            start_index=start_index,
            seen_hashes=seen_hashes,
        )
        doc_chunk_counts[document.doc_id] = start_index + len(doc_chunks)
        all_chunks.extend(doc_chunks)

    return all_chunks
