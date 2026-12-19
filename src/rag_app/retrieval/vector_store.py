"""Persistent ChromaDB vector store with local sentence-transformer embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import chromadb

from rag_app.schemas.documents import DocumentChunk, DocumentMetadata, RetrievedChunk
from rag_app.settings import EmbeddingsConfig, RetrievalConfig, load_pipeline_config

MetadataPrimitive = str | int | float | bool
_EXTRA_KEY_PREFIX = "extra__"
_DEFAULT_UPSERT_BATCH_SIZE = 500


class EmbeddingFunction(Protocol):
    """Callable interface for generating dense vector embeddings from text."""

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of text strings into float vectors."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading local embedding generator backed by sentence-transformers."""

    def __init__(self, model_name: str, normalize_embeddings: bool = True) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts into dense vectors using the configured SentenceTransformer."""
        if not texts:
            return []
        model = self._get_model()
        embeddings = model.encode(
            list(texts),
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return [list(map(float, row)) for row in embeddings]


def _serialize_chunk_metadata(chunk: DocumentChunk) -> dict[str, MetadataPrimitive]:
    """Flatten DocumentChunk and DocumentMetadata into Chroma-compatible primitives."""
    meta: dict[str, MetadataPrimitive] = {
        "doc_id": chunk.doc_id,
        "token_count": chunk.token_count,
        "content_hash": chunk.content_hash,
        "source_path": chunk.metadata.source_path,
    }
    if chunk.metadata.title is not None:
        meta["title"] = chunk.metadata.title
    if chunk.metadata.section_heading is not None:
        meta["section_heading"] = chunk.metadata.section_heading
    if chunk.metadata.page_number is not None:
        meta["page_number"] = chunk.metadata.page_number

    for key, value in chunk.metadata.extra.items():
        meta[f"{_EXTRA_KEY_PREFIX}{key}"] = value

    return meta


def _deserialize_chunk(
    chunk_id: str,
    text: str,
    raw_meta: dict[str, Any],
) -> DocumentChunk:
    """Reconstruct a DocumentChunk from ChromaDB record fields."""
    extra: dict[str, MetadataPrimitive] = {}
    for key, value in raw_meta.items():
        if key.startswith(_EXTRA_KEY_PREFIX) and isinstance(value, str | int | float | bool):
            extra[key.removeprefix(_EXTRA_KEY_PREFIX)] = value

    raw_title = raw_meta.get("title")
    raw_heading = raw_meta.get("section_heading")
    raw_page = raw_meta.get("page_number")

    metadata = DocumentMetadata(
        source_path=str(raw_meta["source_path"]),
        title=str(raw_title) if raw_title is not None else None,
        section_heading=str(raw_heading) if raw_heading is not None else None,
        page_number=int(raw_page) if raw_page is not None else None,
        extra=extra,
    )
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=str(raw_meta["doc_id"]),
        text=text,
        token_count=int(raw_meta["token_count"]),
        content_hash=str(raw_meta["content_hash"]),
        metadata=metadata,
    )


class ChromaVectorStore:
    """Persistent ChromaDB vector store for dense chunk indexing and retrieval."""

    def __init__(
        self,
        persist_directory: Path | str | None = None,
        collection_name: str | None = None,
        embedder: EmbeddingFunction | None = None,
        embeddings_config: EmbeddingsConfig | None = None,
        retrieval_config: RetrievalConfig | None = None,
    ) -> None:
        cfg = (
            load_pipeline_config()
            if any(
                item is None
                for item in (
                    persist_directory,
                    collection_name,
                    embeddings_config,
                    retrieval_config,
                )
            )
            else None
        )

        resolved_dir = (
            Path(persist_directory)
            if persist_directory is not None
            else cfg.vector_store.persist_directory  # type: ignore[union-attr]
        )
        resolved_collection = (
            collection_name
            if collection_name is not None
            else cfg.vector_store.collection_name  # type: ignore[union-attr]
        )
        emb_cfg = (
            embeddings_config
            if embeddings_config is not None
            else cfg.embeddings  # type: ignore[union-attr]
        )
        ret_cfg = (
            retrieval_config
            if retrieval_config is not None
            else cfg.retrieval  # type: ignore[union-attr]
        )

        self.persist_directory = resolved_dir
        self.collection_name = resolved_collection
        self._retrieval_config = ret_cfg
        self._embedder: EmbeddingFunction = (
            embedder
            if embedder is not None
            else SentenceTransformerEmbedder(
                model_name=emb_cfg.model_name,
                normalize_embeddings=emb_cfg.normalize_embeddings,
            )
        )

        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return the number of chunks currently stored in the collection."""
        return int(self._collection.count())

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Idempotently upsert DocumentChunk objects into ChromaDB.

        Deduplicates by both ``chunk_id`` and ``content_hash`` within the batch
        and skips chunks whose ``content_hash`` already exists under a different
        ``chunk_id``. Returns the number of chunks upserted.
        """
        if not chunks:
            return 0

        deduped: list[DocumentChunk] = []
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in seen_ids or chunk.content_hash in seen_hashes:
                continue
            seen_ids.add(chunk.chunk_id)
            seen_hashes.add(chunk.content_hash)
            deduped.append(chunk)

        existing_hash_to_id: dict[str, str] = {}
        if self._collection.count() > 0:
            existing = self._collection.get(
                where={"content_hash": {"$in": list(seen_hashes)}},
                include=["metadatas"],
            )
            for existing_id, existing_meta in zip(
                existing.get("ids") or [],
                existing.get("metadatas") or [],
                strict=True,
            ):
                if isinstance(existing_meta, dict) and "content_hash" in existing_meta:
                    existing_hash_to_id[str(existing_meta["content_hash"])] = str(existing_id)

        to_upsert = [
            chunk
            for chunk in deduped
            if existing_hash_to_id.get(chunk.content_hash, chunk.chunk_id) == chunk.chunk_id
        ]
        if not to_upsert:
            return 0

        for start in range(0, len(to_upsert), _DEFAULT_UPSERT_BATCH_SIZE):
            batch = to_upsert[start : start + _DEFAULT_UPSERT_BATCH_SIZE]
            texts = [chunk.text for chunk in batch]
            embeddings = self._embedder(texts)
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=texts,
                embeddings=embeddings,
                metadatas=[_serialize_chunk_metadata(chunk) for chunk in batch],
            )

        return len(to_upsert)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Search for the top-k most similar chunks using cosine similarity."""
        if not query.strip():
            return []

        k = top_k if top_k is not None else self._retrieval_config.top_k
        threshold = (
            score_threshold
            if score_threshold is not None
            else self._retrieval_config.score_threshold
        )
        total = self._collection.count()
        if k <= 0 or total == 0:
            return []

        query_embeddings = self._embedder([query])
        results = self._collection.query(
            query_embeddings=query_embeddings,
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        scored: list[tuple[DocumentChunk, float]] = []
        for chunk_id, text, raw_meta, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
            strict=True,
        ):
            if text is None or raw_meta is None or distance is None:
                continue
            similarity = 1.0 - float(distance)
            if similarity < threshold:
                continue
            chunk = _deserialize_chunk(str(chunk_id), str(text), dict(raw_meta))
            scored.append((chunk, similarity))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievedChunk(
                chunk=chunk,
                score=score,
                rank=rank,
                retriever="dense",
            )
            for rank, (chunk, score) in enumerate(scored, start=1)
        ]
