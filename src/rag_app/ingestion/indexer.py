"""End-to-end ingestion indexer: load -> chunk -> persist JSONL & ChromaDB."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from rag_app.ingestion.chunker import chunk_documents
from rag_app.ingestion.loader import load_documents
from rag_app.retrieval.vector_store import ChromaVectorStore
from rag_app.schemas.documents import DocumentChunk
from rag_app.settings import load_pipeline_config


class IndexResult(BaseModel):
    """Summary of an ingestion indexing run."""

    model_config = ConfigDict(extra="forbid")

    documents_loaded: int = Field(ge=0)
    chunks_created: int = Field(ge=0)
    chunks_upserted: int = Field(ge=0)
    jsonl_path: Path | None = None


def save_chunks_jsonl(chunks: Sequence[DocumentChunk], output_path: Path) -> Path:
    """Write processed DocumentChunk objects to a UTF-8 JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [chunk.model_dump_json() for chunk in chunks]
    content = "\n".join(lines) + ("\n" if lines else "")
    output_path.write_text(content, encoding="utf-8")
    return output_path


def index_directory(
    raw_dir: Path | str | None = None,
    *,
    config_path: Path | str = Path("configs/pipeline.yaml"),
    vector_store: ChromaVectorStore | None = None,
    save_jsonl: bool = True,
    jsonl_path: Path | str | None = None,
) -> IndexResult:
    """Load, chunk, and index all supported documents in a directory."""
    cfg = load_pipeline_config(config_path)
    target_raw_dir = Path(raw_dir) if raw_dir is not None else cfg.ingestion.raw_dir

    documents = load_documents(target_raw_dir)
    chunks = chunk_documents(documents, config=cfg.ingestion)

    store = (
        vector_store
        if vector_store is not None
        else ChromaVectorStore(
            persist_directory=cfg.vector_store.persist_directory,
            collection_name=cfg.vector_store.collection_name,
            embeddings_config=cfg.embeddings,
            retrieval_config=cfg.retrieval,
        )
    )
    upserted = store.upsert_chunks(chunks)

    saved_path: Path | None = None
    if save_jsonl:
        target_jsonl = (
            Path(jsonl_path)
            if jsonl_path is not None
            else cfg.ingestion.processed_dir / "chunks.jsonl"
        )
        saved_path = save_chunks_jsonl(chunks, target_jsonl)

    return IndexResult(
        documents_loaded=len(documents),
        chunks_created=len(chunks),
        chunks_upserted=upserted,
        jsonl_path=saved_path,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Index raw Markdown and PDF documents into ChromaDB.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory containing raw .md and .pdf files (defaults to config).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pipeline.yaml"),
        help="Path to pipeline YAML config.",
    )
    parser.add_argument(
        "--no-save-jsonl",
        action="store_true",
        help="Skip writing processed chunks to chunks.jsonl.",
    )
    parser.add_argument(
        "--jsonl-path",
        type=Path,
        default=None,
        help="Optional override path for the processed chunks JSONL file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for indexing raw documents."""
    args = _build_parser().parse_args(argv)
    result = index_directory(
        raw_dir=args.raw_dir,
        config_path=args.config,
        save_jsonl=not args.no_save_jsonl,
        jsonl_path=args.jsonl_path,
    )
    print(
        f"Indexed {result.documents_loaded} document units into "
        f"{result.chunks_created} chunks ({result.chunks_upserted} upserted)."
    )
    if result.jsonl_path is not None:
        print(f"Saved processed chunks to {result.jsonl_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
