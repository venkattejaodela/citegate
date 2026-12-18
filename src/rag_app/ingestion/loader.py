"""Document loader for Markdown and PDF files."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from rag_app.schemas.documents import DocumentMetadata
from rag_app.settings import load_pipeline_config

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


class LoadedDocument(BaseModel):
    """A raw document unit (Markdown section or PDF page) ready for chunking."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: DocumentMetadata


def _normalize_source_path(file_path: Path, base_dir: Path | None) -> str:
    """Return a deterministic POSIX source path relative to base_dir when possible."""
    if base_dir is not None:
        try:
            return file_path.resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            pass
    return file_path.as_posix()


def _make_doc_id(source_path: str) -> str:
    """Compute a stable document identifier from its normalized source path."""
    digest = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:16]
    return f"doc_{digest}"


def load_markdown_file(file_path: Path, base_dir: Path | None = None) -> list[LoadedDocument]:
    """Load a Markdown file into section-level LoadedDocument objects.

    Preserves the document title (first H1 or filename stem) and the nearest
    Markdown section heading while ignoring headings inside fenced code blocks.
    """
    raw_text = file_path.read_text(encoding="utf-8")
    source_path = _normalize_source_path(file_path, base_dir)
    doc_id = _make_doc_id(source_path)

    lines = raw_text.splitlines()
    title: str | None = None
    in_fence = False
    fence_marker: str | None = None

    sections: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    has_body = False

    for line in lines:
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif fence_marker == marker:
                in_fence = False
                fence_marker = None
            current_lines.append(line)
            has_body = True
            continue

        if not in_fence:
            heading_match = _ATX_HEADING_RE.match(line)
            if heading_match:
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                if level == 1 and title is None:
                    title = heading_text

                if has_body:
                    sections.append((current_heading, current_lines))

                current_heading = heading_text
                current_lines = [line]
                has_body = False
                continue

        if line.strip():
            has_body = True
        current_lines.append(line)

    if has_body:
        sections.append((current_heading, current_lines))

    resolved_title = title or file_path.stem
    documents: list[LoadedDocument] = []
    for section_heading, section_lines in sections:
        section_text = "\n".join(section_lines).strip()
        if not section_text:
            continue
        documents.append(
            LoadedDocument(
                doc_id=doc_id,
                text=section_text,
                metadata=DocumentMetadata(
                    source_path=source_path,
                    title=resolved_title,
                    section_heading=section_heading,
                    page_number=None,
                ),
            )
        )
    return documents


def load_pdf_file(file_path: Path, base_dir: Path | None = None) -> list[LoadedDocument]:
    """Load a PDF file into page-level LoadedDocument objects via PyMuPDF."""
    source_path = _normalize_source_path(file_path, base_dir)
    doc_id = _make_doc_id(source_path)

    documents: list[LoadedDocument] = []
    with pymupdf.open(file_path) as pdf_doc:
        raw_meta_title = (pdf_doc.metadata or {}).get("title") or ""
        resolved_title = raw_meta_title.strip() or file_path.stem

        for page_number, page in enumerate(pdf_doc, start=1):
            page_text = page.get_text("text").strip()
            if not page_text:
                continue
            documents.append(
                LoadedDocument(
                    doc_id=doc_id,
                    text=page_text,
                    metadata=DocumentMetadata(
                        source_path=source_path,
                        title=resolved_title,
                        section_heading=None,
                        page_number=page_number,
                    ),
                )
            )
    return documents


def load_documents(raw_dir: Path | str | None = None) -> list[LoadedDocument]:
    """Recursively load all Markdown (.md) and PDF (.pdf) files from raw_dir."""
    target_dir = Path(raw_dir) if raw_dir is not None else load_pipeline_config().ingestion.raw_dir
    if not target_dir.exists():
        raise FileNotFoundError(f"Ingestion raw directory not found: {target_dir}")
    if not target_dir.is_dir():
        raise NotADirectoryError(f"Ingestion raw path is not a directory: {target_dir}")

    supported_files = sorted(
        (
            p
            for p in target_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".md", ".pdf"}
        ),
        key=lambda p: p.as_posix(),
    )

    loaded: list[LoadedDocument] = []
    for file_path in supported_files:
        suffix = file_path.suffix.lower()
        if suffix == ".md":
            loaded.extend(load_markdown_file(file_path, base_dir=target_dir))
        elif suffix == ".pdf":
            loaded.extend(load_pdf_file(file_path, base_dir=target_dir))
    return loaded
