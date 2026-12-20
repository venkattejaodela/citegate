# CiteGate — Citation-Enforced RAG Engine ("Ask My Docs")
A production-grade, citation-enforced Retrieval-Augmented Generation (RAG) system built with Python 3.12, LangGraph, ChromaDB, BM25, Cross-Encoder reranking, Gemini structured generation, and a CI-gated evaluation harness.

## Key Capabilities

- **Hybrid Retrieval + Reciprocal Rank Fusion (RRF)**: Combines sparse lexical search (`BM25`) and dense vector search (`ChromaDB` with `BAAI/bge-small-en-v1.5` embeddings, `25` candidates each) fused via RRF (`rrf_k: 60`) in `configs/pipeline.yaml`.
- **Cross-Encoder Reranking**: Re-scores the top `15` RRF candidates with `BAAI/bge-reranker-base` and selects the top `5` chunks for grounding.
- **LangGraph Orchestration & Evidence Gate**: Routes queries through a deterministic state graph (`retrieve -> rerank -> evidence_gate`). Queries whose top reranker score falls below `min_score_threshold: 0.25` short-circuit directly to `abstain`, avoiding unnecessary LLM calls and hallucinations.
- **Strict Claim-Level Citation Verification**: Uses `configs/prompts/rag_v2.yaml` with `gemini-3.5-flash-lite` (`temperature: 0.0`) to produce Pydantic v2 structured answers, then deterministically verifies in `src/rag_app/generation/citation_verifier.py` that every cited `chunk_id` exists in the retrieved top-N context.
- **CI-Gated Evaluation Harness**: Includes a 55-case golden dataset (`evals/golden_dataset.jsonl`), offline deterministic metrics, optional RAGAS evaluation (`--with-ragas`), and an automated GitHub Actions quality gate (`.github/workflows/rag-eval-gate.yml`).

## Developer RAG Inspector UI

*Live pipeline trace (`Retrieve → Rerank → Evidence Gate → Generate → Verify`), per-stage latency breakdown, and click-to-highlight claim citation verification.*

### 1. Grounded Generation + Claim-Level Citation Verification
![RAG Pipeline Inspector — Grounded](docs/assets/inspector-ui.png)

### 2. Evidence Gate Short-Circuit (Zero-Cost Abstention on Out-of-Corpus Queries)
![RAG Pipeline Inspector — Short-Circuited](docs/assets/inspector-short-circuit.png)

## Architecture

```mermaid
flowchart LR
    Q["Query"] --> HR["Hybrid Retrieval (Chroma + BM25 -> RRF)"]
    HR --> CE["Cross-Encoder Reranker (BAAI/bge-reranker-base)"]
    CE --> EG{"Evidence Gate (score >= 0.25)"}
    EG -- "Below threshold" --> AB["Abstain"]
    EG -- "Above threshold" --> GEN["Gemini Structured Generation (rag_v2.yaml)"]
    GEN --> CV["Citation Verifier"]
    CV --> RES["Response"]
```

## Benchmark: Phase 1 vs. Phase 2

Measured on the 15-case evaluation baseline (`12` answerable, `3` unanswerable) recorded in `evals/reports/phase1_baseline.json` and `evals/reports/phase2_hybrid.json`:

| Metric | Phase 1 Baseline (Dense) | Phase 2 Hybrid (RRF + Rerank + Gate) |
| --- | ---: | ---: |
| **Recall@5** | `0.833` (83.3%) | `0.833` (83.3%) |
| **Citation Validity** | `1.000` (19 / 19) | `1.000` (20 / 20) |
| **Abstention Accuracy** | `0.867` (86.7%) | `0.867` (86.7%) |
| **Evidence Gate Short-Circuits** | `—` | `3` (3 / 3 unanswerable) |
| **p50 Latency** | `1353.8 ms` | `7246.7 ms` |
| **p95 Latency** | `13695.8 ms` | `22176.4 ms` |

### Phase 2 Stage Average Latencies

| Stage | Avg Latency |
| --- | ---: |
| `retrieve` | `650.3 ms` |
| `rerank` | `6556.3 ms` |
| `generate` | `2670.6 ms` |
| `verify_citations` | `0.28 ms` |
| `abstain` | `0.02 ms` |

> **Latency & Cost Tradeoff**: Running `BAAI/bge-reranker-base` on CPU accounts for most of the end-to-end latency (`6556.3 ms` avg rerank time, raising p50 from `1353.8 ms` to `7246.7 ms`). In return, the evidence gate short-circuited all `3` unanswerable queries before LLM generation—eliminating Gemini API calls and reducing post-rerank handling to `0.02 ms` (`abstain`).

## Quickstart & Commands

### 1. Environment Setup

Copy `.env.example` to `.env`, add your `GEMINI_API_KEY`, and install dependencies with `uv`:

```bash
cp .env.example .env
uv sync --dev
```

### 2. Run the FastAPI Server

Start the API server with hot reload and open the interactive Swagger UI at `http://localhost:8000/docs` (`/docs`):

```bash
uv run uvicorn rag_app.api.main:app --reload
```

- **RAG Inspector UI (`GET /`)**: Open `http://localhost:8000/` for the built-in dark-mode developer inspector to run queries and inspect retrieved chunks, citations, and stage timings.
- **Structured Telemetry (`X-Request-ID`)**: Every HTTP response includes an `X-Request-ID` header (echoed or auto-generated as UUID4) alongside structured JSON access and `POST /query` telemetry logs.

### Docker Quickstart

Run the containerized API with persistent `./data` storage and cached HuggingFace models in one command (after creating `.env` from `.env.example`):

```bash
docker compose up --build
```

## MCP Server (AI Agent Integration)

Expose CiteGate's `search_docs` and `ingest_docs` tools plus the `citegate://status` resource to MCP-compatible AI agents (Cursor, Claude Desktop) via [FastMCP](https://gofastmcp.com).

- **Run via stdio (local IDE / desktop agents)**:

```bash
uv run python -m rag_app.mcp_server
```

- **Run via HTTP (remote / shared endpoint)**:

```bash
uv run fastmcp run src/rag_app/mcp_server.py:mcp --transport http --port 8001
```

- **Claude Desktop / Cursor `mcpServers` config**:

```json
{
  "mcpServers": {
    "citegate": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/production-rag-app",
        "run",
        "python",
        "-m",
        "rag_app.mcp_server"
      ]
    }
  }
}
```

### 3. Run Offline Tests & Lint

```bash
uv run pytest
uv run ruff check .
```

### 4. Run the Evaluation Suite & CI Quality Gate

```bash
# Run Phase 2 hybrid evaluation
uv run python -m evals.run_eval --mode hybrid

# Compare Phase 2 hybrid results against Phase 1 baseline
uv run python -m evals.run_eval --mode hybrid --compare evals/reports/phase1_baseline.json

# Run with optional RAGAS metrics (Faithfulness, ContextPrecision)
uv run python -m evals.run_eval --mode hybrid --with-ragas

# Enforce CI quality gate thresholds on a saved report
uv run python -m evals.check_gate --report evals/reports/phase2_hybrid.json
```

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── rag-eval-gate.yml          # CI lint, offline tests, and eval gate
├── configs/
│   ├── pipeline.yaml                  # Chunking, retrieval, reranker, and LLM config
│   └── prompts/
│       ├── rag_v1.yaml                # Phase 1 prompt template
│       └── rag_v2.yaml                # Phase 2 claim-level citation prompt
├── evals/
│   ├── check_gate.py                  # CI threshold checker for eval reports
│   ├── golden_dataset.jsonl           # 55-case golden evaluation dataset
│   ├── run_eval.py                    # Phase 1 & Phase 2 evaluation runner
│   └── reports/
│       ├── phase1_baseline.json       # Phase 1 dense baseline report
│       └── phase2_hybrid.json         # Phase 2 hybrid + reranker + gate report
├── src/
│   └── rag_app/
│       ├── api/
│       │   └── main.py                # FastAPI application (/query, /docs)
│       ├── generation/
│       │   ├── citation_verifier.py   # Deterministic chunk_id citation verifier
│       │   ├── generator.py           # Gemini structured answer generator
│       │   └── prompt_loader.py       # YAML prompt loader
│       ├── ingestion/
│       │   ├── chunker.py             # Token-bounded text chunker
│       │   ├── indexer.py             # ChromaDB & BM25 indexing
│       │   └── loader.py              # Document loader
│       ├── orchestration/
│       │   └── graph.py               # LangGraph RAG workflow & evidence gate
│       ├── retrieval/
│       │   ├── bm25_store.py          # Sparse BM25 retriever
│       │   ├── hybrid.py              # Hybrid RRF retriever
│       │   ├── reranker.py            # Cross-Encoder reranker
│       │   └── vector_store.py        # ChromaDB dense vector store
│       ├── schemas/
│       │   ├── documents.py           # Document & chunk schemas
│       │   ├── evaluation.py          # Evaluation schemas
│       │   ├── generation.py          # Structured answer & citation schemas
│       │   └── state.py               # LangGraph state schema
│       ├── mcp_server.py              # FastMCP server (search_docs, ingest_docs, status)
│       └── settings.py                # Pydantic settings & YAML config loader
└── tests/
    ├── integration/
    │   └── test_api.py                # FastAPI endpoint integration tests
    └── unit/                          # Offline unit tests for all modules
```
