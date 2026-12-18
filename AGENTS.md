# AGENTS.md — Production RAG Application

## Project Goal
Build a 3-phase domain-specific "Ask My Docs" RAG system:
- Phase 1: Ingestion (500-800 token chunks, 100 overlap), ChromaDB dense search, YAML prompt v1, FastAPI `/query`, 15-Q baseline eval.
- Phase 2: Hybrid retrieval (BM25 + Dense via RRF), Cross-Encoder reranking, LangGraph orchestration, strict Pydantic citation enforcement & abstention.
- Phase 3: 50-100+ golden Q&A dataset, RAGAS + deterministic eval script, GitHub Actions CI merge gate.

## Architecture & Coding Rules
- Python 3.12, strict type hints everywhere, Pydantic v2 (`ConfigDict(extra="forbid")` on core schemas).
- Follow the `src/rag_app/` layout strictly. Put runnable scripts only under `evals/` or `tests/`.
- Read chunk sizes, top-k, thresholds, and prompts from `configs/pipeline.yaml` and `configs/prompts/*.yaml` rather than hardcoding them in `.py` files.
- Deterministic citation enforcement: `citation_verifier.py` must verify every cited `chunk_id` exists in the retrieved top-N list.
- Manage dependencies with `uv` (`uv add` / `uv sync`).

## Workflow Rules
1. Before editing more than 2 files, present a short numbered plan and wait for approval.
2. Build one scoped module at a time alongside unit tests in `tests/unit/`.
3. Run `uv run pytest` and `uv run ruff check .` after changes and fix any failures before marking a task done.
4. Explain any proposed edits to `src/rag_app/schemas/` before making them.