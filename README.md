---
title: TraceRAG
emoji: 🔍
colorFrom: purple
colorTo: blue
sdk: docker
app_file: frontend/app_hf.py
pinned: false
license: mit
short_description: TraceRAG — Hybrid Retrieval, LangGraph + MCP & Eval
---

# TraceRAG — Hybrid Retrieval, Agentic Self-RAG & Evaluation Platform

- **Live Demo (HuggingFace Spaces):** [https://huggingface.co/spaces/Vanshikkaaaaaa/advanced_rag](https://huggingface.co/spaces/Vanshikkaaaaaa/advanced_rag) *(verified `RUNNING` on `READ_ONLY_DEMO=true`)*
- **GitHub:** `https://github.com/vanshikaaaaa45/advance_rag_system`

TraceRAG is a Retrieval-Augmented Generation platform combining multi-format ingestion, 4-mode hybrid retrieval (ChromaDB dense vectors + persistent incremental Okapi BM25 + Reciprocal Rank Fusion + cross-encoder reranking), a stateful LangGraph Self-RAG agent, a 4-tool FastMCP server, API security controls, and a reproducible retrieval evaluation suite.

---

## Overview & Problem Solved

Naive vector-only RAG struggles on exact error codes/identifiers, retrieves noisy context, and lacks grounding checks. **TraceRAG** combines dense semantic search with a persistent incremental BM25 inverted index, fuses rankings with RRF, reranks top candidates with a cross-encoder, and orchestrates query routing, HyDE rewriting, batched grading, and hallucination checks in LangGraph.

---

## Architecture

```text
User Query (Streamlit UI / FastAPI /api/v1/query / FastMCP)
    │
    ▼
LangGraph Agent (backend/agent/graph.py)
    ├── Route: direct_answer (math/greetings — skips retrieval)
    ├── Route: web_search (optional Tavily/Serper when enabled; falls back to vectorstore)
    └── Route: vectorstore ──► HyDE Query Rewriting (skipped for exact error codes)
                                   │
                         ┌─────────┴──────────┐
                         ▼                    ▼
                  Dense Retrieval      Persisted BM25
                (ChromaDB + MiniLM)   (Okapi inverted index)
                         └─────────┬──────────┘
                                   ▼
                             RRF Fusion (k=60)
                                   │
                                   ▼
                     Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)
                                   │
                                   ▼
                     Batched Document Grading ──► Self-RAG Retry Loop (max 2)
                                   │
                                   ▼
                     Grounded Generation + Citations + Hallucination Check
```

---

## How the Core Workflows Work

1. **Ingestion & Deterministic Chunking:** `MultiSourceLoader` (`backend/ingestion/loaders.py`) parses PDF, DOCX, TXT/Markdown, CSV, Excel (`.xlsx`/`.xlsm`), Web URLs, and YouTube transcripts. `DocumentChunker` splits with `CHUNK_SIZE=512`, `CHUNK_OVERLAP=64`, assigns deterministic SHA-256 `doc_id` and `chunk_id`, deduplicates, and indexes into ChromaDB and `PersistedBM25Index` under an `RLock` (`os.replace` atomic disk sync).
2. **4 Retrieval Modes (`backend/retrieval/pipeline.py`):** `dense`, `sparse`, `hybrid` (RRF `k=60`), and `hybrid_rerank` (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
3. **LangGraph Self-RAG & Grounding:** `route_query` classifies intent via structured output (forcing `needs_hyde=False` on exact code regexes), `grade_documents` evaluates all chunks in a single batched LLM call, `decide_after_grading` loops to `rewrite_query` up to `MAX_REWRITE_ATTEMPTS=2`, and `grade_answer` verifies grounding against `<untrusted_context>` delimiters (up to `MAX_GENERATION_ATTEMPTS=2`).
4. **FastMCP Server (`backend/mcp_server.py`):** Exposes `search_documents`, `list_sources`, `get_document_chunks`, and `get_rag_metrics` over both `in_process` and `stdio` transports.

---

## Tech Stack

| Component | Tool | Role |
|---|---|---|
| **LLM Inference** | Groq API (`langchain-groq`) | Hosted inference (API key required) |
| **Embeddings** | `sentence-transformers` | Local `all-MiniLM-L6-v2` (384-dim vectors) |
| **Vector Store** | ChromaDB | Persistent local vector DB (`hnsw:space: cosine`) |
| **Sparse Search** | Custom `PersistedBM25Index` | Incremental Okapi BM25 (`k1=1.5, b=0.75`) + atomic disk sync |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local cross-encoder reranking |
| **Orchestration & MCP** | LangGraph + FastMCP (`mcp`) | Stateful Self-RAG graph + `stdio`/in-process tools |
| **Backend & UI** | FastAPI + Uvicorn / Streamlit | REST API (`frontend/app.py`) & standalone HF app (`frontend/app_hf.py`) |

---

## Security & Isolation

- **Admin API Key (`ADMIN_API_KEY`):** Required via `X-API-Key` or `Authorization: Bearer` on `/ingest/*`, `/sources/*`, `/collection`, and `/eval/*` routes (fails closed when unset).
- **Public Demo Mode (`READ_ONLY_DEMO=true`):** Default on HuggingFace Spaces. The shared corpus is read-only (destructive routes return `403`); user uploads go to 1-hour TTL session collections (`demo_session_<id>`), and queries merge only the shared corpus + caller's session collection.
- **Rate Limiting & Upload Caps:** Sliding-window rate limit on `POST /api/v1/query` (`30` / `60s`, returning `429` + `Retry-After`), extension allowlist, `MAX_UPLOAD_MB=10`, and `MAX_BATCH_FILES=5`.
- **SSRF Guard:** `validate_safe_url` / `safe_fetch_url` restrict to `http`/`https`, resolve DNS to block private/loopback/link-local/reserved IPs, re-validate redirects (max `3`), and cap at `5 MB` / `10s`. **YouTube ingestion is intentionally disabled (`400`) in `READ_ONLY_DEMO=true`** because `YoutubeLoader` does not route subrequests through the SSRF-guarded HTTP client.
- **Prompt Injection Defense:** Retrieved chunks are wrapped in `<untrusted_context>`, `<retrieved_document>`, and `<untrusted_chunks>` delimiters with explicit data-only system instructions.

---

## Evaluation Results & Benchmarks

### Retrieval Ablation (`eval/results/ablation_results.json`)
`eval/questions.json` contains **65** questions (`59` active locally across 6 public corpus files with **49** answerable scored; `30` active in CI on the tracked CSV corpus with **20** answerable scored):

| Mode | Hit@5 (95% CI) | Recall@5 (95% CI) | MRR@5 (95% CI) | nDCG@5 (95% CI) | Avg Latency (ms) | P95 (ms) |
|---|---|---|---|---|---:|---:|
| `dense` | 0.878 [0.775, 0.959] | 0.774 [0.677, 0.862] | 0.682 [0.572, 0.785] | 0.717 [0.620, 0.805] | 12.3 | 12.8 |
| `sparse` | 0.878 [0.775, 0.959] | 0.760 [0.658, 0.847] | 0.651 [0.541, 0.756] | 0.698 [0.602, 0.786] | 0.7 | 0.6 |
| `hybrid` | 0.918 [0.837, 0.980] | 0.827 [0.745, 0.908] | 0.732 [0.637, 0.824] | 0.776 [0.693, 0.855] | 13.0 | 13.5 |
| `hybrid_rerank` | 0.918 [0.837, 0.980] | 0.827 [0.745, 0.908] | 0.811 [0.713, 0.903] | 0.824 [0.733, 0.904] | 89.4 | 117.9 |

### BM25 50K-Chunk Scalability Benchmark
Measured in `tests/test_engineering_gaps.py::test_bm25_50k_chunks_latency_comparison` over 50,000 synthetic chunks:
- Rebuild `BM25Okapi` per query: **170.35 ms**
- Persisted incremental inverted-index query: **0.06 ms** (**2,781x** speedup)

---

## Quick Start & Testing

```bash
git clone https://github.com/vanshikaaaaa45/advance_rag_system.git
cd advance_rag_system
python3.11 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
cp .env.example .env   # Set GROQ_API_KEY and ADMIN_API_KEY

# Terminal 1 — FastAPI Backend
./venv/bin/python -m uvicorn backend.api.main:app --reload --port 8000

# Terminal 2 — Streamlit UI
./venv/bin/python -m streamlit run frontend/app.py
```

Or via Docker Compose:
```bash
docker compose up --build
```
- Streamlit UI: `http://localhost:8501` · FastAPI Docs: `http://localhost:8000/docs`

### Running Tests & Evaluation
```bash
# Pytest suite (Python 3.11)
./venv/bin/python -m pytest -v tests/

# Retrieval ablation (offline, no LLM key required)
./venv/bin/python -m eval.download_corpus
./venv/bin/python -m eval.run_ablation --top-k 5
```

---

## Environment Notes

- **Python Version:** `langchain_core.pydantic_v1` requires **Python 3.11**.
- **Conversation Memory:** `ConversationMemory` (`MEMORY_MAX_SESSIONS=500`, `MEMORY_TTL_SECONDS=3600`) is bounded in-process memory.
- **Public Demo Mode:** `frontend/app_hf.py` runs standalone with `READ_ONLY_DEMO=true` (destructive admin routes return `403`, and YouTube ingestion is disabled); local `frontend/app.py` targets `http://localhost:8000` without `ADMIN_API_KEY` headers on admin routes.
