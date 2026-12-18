"""Unit tests for document loading and deterministic chunking."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from rag_app.ingestion.chunker import (
    chunk_document,
    chunk_documents,
    compute_content_hash,
    tokenize,
)
from rag_app.ingestion.loader import (
    LoadedDocument,
    load_documents,
    load_markdown_file,
    load_pdf_file,
)
from rag_app.schemas.documents import DocumentMetadata
from rag_app.settings import IngestionConfig, load_pipeline_config


def _make_config() -> IngestionConfig:
    return load_pipeline_config().ingestion


def test_markdown_heading_extraction_and_code_block_ignoring(tmp_path: Path) -> None:
    md_file = tmp_path / "docs" / "architecture.md"
    md_file.parent.mkdir(parents=True)
    md_file.write_text(
        "# System Architecture\n\n"
        "## Overview\n"
        "This system uses a hybrid retrieval pipeline.\n\n"
        "```python\n"
        "# This is a Python comment, not a Markdown heading\n"
        "def run():\n"
        "    return True\n"
        "```\n\n"
        "### Data Flow\n"
        "Documents flow from ingestion to vector indexing.\n",
        encoding="utf-8",
    )

    docs = load_markdown_file(md_file, base_dir=tmp_path)

    assert len(docs) == 2
    assert docs[0].metadata.source_path == "docs/architecture.md"
    assert docs[0].metadata.title == "System Architecture"
    assert docs[0].metadata.section_heading == "Overview"
    assert docs[0].metadata.page_number is None
    assert "# This is a Python comment" in docs[0].text

    assert docs[1].metadata.title == "System Architecture"
    assert docs[1].metadata.section_heading == "Data Flow"
    assert "Documents flow from ingestion" in docs[1].text


def test_markdown_title_falls_back_to_filename_stem(tmp_path: Path) -> None:
    md_file = tmp_path / "release_notes.md"
    md_file.write_text("## Changes\nAdded deterministic chunking.\n", encoding="utf-8")

    docs = load_markdown_file(md_file, base_dir=tmp_path)

    assert len(docs) == 1
    assert docs[0].metadata.title == "release_notes"
    assert docs[0].metadata.section_heading == "Changes"


def test_pdf_loader_preserves_page_numbers_and_skips_blank_pages(tmp_path: Path) -> None:
    pdf_file = tmp_path / "manual.pdf"
    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": "Operations Manual"})
        page1 = pdf.new_page()
        page1.insert_text((72, 72), "Page one operational guidelines.")
        pdf.new_page()  # blank page should be skipped
        page3 = pdf.new_page()
        page3.insert_text((72, 72), "Page three escalation procedures.")
        pdf.save(pdf_file)

    docs = load_pdf_file(pdf_file, base_dir=tmp_path)

    assert len(docs) == 2
    assert docs[0].metadata.source_path == "manual.pdf"
    assert docs[0].metadata.title == "Operations Manual"
    assert docs[0].metadata.page_number == 1
    assert docs[0].metadata.section_heading is None
    assert "Page one" in docs[0].text

    assert docs[1].metadata.page_number == 3
    assert "Page three" in docs[1].text


def test_load_documents_reads_both_markdown_and_pdf(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# Alpha\nShort alpha section.\n", encoding="utf-8")
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Beta PDF content.")
        pdf.save(tmp_path / "b.pdf")
    (tmp_path / "ignore.txt").write_text("Ignored file.", encoding="utf-8")

    docs = load_documents(tmp_path)

    assert [d.metadata.source_path for d in docs] == ["a.md", "b.pdf"]


def test_short_standalone_section_is_kept_as_single_chunk() -> None:
    config = _make_config()
    short_text = " ".join(f"word{i}" for i in range(42))
    doc = LoadedDocument(
        doc_id="doc_short",
        text=short_text,
        metadata=DocumentMetadata(
            source_path="short.md",
            title="Short Doc",
            section_heading="Intro",
        ),
    )

    chunks = chunk_document(doc, config=config)

    assert len(chunks) == 1
    assert chunks[0].token_count == 42
    assert chunks[0].token_count < config.min_chunk_tokens
    assert chunks[0].metadata.section_heading == "Intro"


def test_chunk_token_bounds_and_overlap_verification() -> None:
    config = _make_config()
    total_tokens = 1600
    text = " ".join(f"tok{i}" for i in range(total_tokens))
    doc = LoadedDocument(
        doc_id="doc_long",
        text=text,
        metadata=DocumentMetadata(source_path="long.md", title="Long Doc"),
    )

    chunks = chunk_document(doc, config=config)

    assert len(chunks) == 3
    # Non-final chunks match chunk_size_tokens (within [min_chunk_tokens, max_chunk_tokens])
    for chunk in chunks[:-1]:
        assert config.min_chunk_tokens <= chunk.token_count <= config.max_chunk_tokens
        assert chunk.token_count == config.chunk_size_tokens
    assert 1 <= chunks[-1].token_count <= config.max_chunk_tokens

    # Consecutive chunks share exact chunk_overlap_tokens
    for prev_chunk, next_chunk in zip(chunks, chunks[1:], strict=False):
        prev_tokens = tokenize(prev_chunk.text)
        next_tokens = tokenize(next_chunk.text)
        assert prev_tokens[-config.chunk_overlap_tokens :] == (
            next_tokens[: config.chunk_overlap_tokens]
        )


def test_deterministic_content_hash_chunk_id_and_deduplication() -> None:
    config = _make_config()
    text_a = " ".join(f"item{i}" for i in range(600))
    text_b = "  " + "\n".join(text_a.split()) + "  "

    assert compute_content_hash(text_a) == compute_content_hash(text_b)

    doc1 = LoadedDocument(
        doc_id="doc_one",
        text=text_a,
        metadata=DocumentMetadata(source_path="one.md", title="One"),
    )
    doc2 = LoadedDocument(
        doc_id="doc_two",
        text=text_b,
        metadata=DocumentMetadata(source_path="two.md", title="Two"),
    )

    first_run = chunk_documents([doc1, doc2], config=config)
    second_run = chunk_documents([doc1, doc2], config=config)

    # Duplicate content from doc2 is deduplicated
    assert len(first_run) == 1
    assert first_run[0].doc_id == "doc_one"
    assert first_run[0].chunk_id == second_run[0].chunk_id
    assert first_run[0].content_hash == second_run[0].content_hash
