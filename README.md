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

# TraceRAG — Agentic Knowledge, Hybrid Retrieval, MCP & Evaluation Platform

A Retrieval-Augmented Generation platform combining multi-format ingestion (PDF, DOCX, TXT/MD, CSV, Excel, URL, YouTube), hybrid retrieval (Dense + persisted incremental BM25 + RRF + Cross-Encoder), a stateful LangGraph + MCP agent, API security controls, and a reproducible retrieval + cross-family LLM evaluation suite.

**Live demo:** [https://huggingface.co/spaces/Vanshikkaaaaaa/advanced_rag](https://huggingface.co/spaces/Vanshikkaaaaaa/advanced_rag)

---

## Architecture

```
User query
    │
    ▼
LangGraph Agent
    ├── Route: direct answer (math, greetings — skips retrieval)
    ├── Route: vectorstore ──→ HyDE rewriting
    │                              │
    │                    ┌─────────┴──────────┐
    │                    ▼                    ▼
    │             Dense retrieval      BM25 sparse
    │          (sentence-transformers)  (persisted inverted index)
    │                    └─────────┬──────────┘
    │                              ▼
    │                        RRF fusion
    │                              │
    │                              ▼
    │                   Cross-encoder reranking
    │                              │
    │                   Document grading ──→ Self-RAG loop
    │                   (filter irrelevant)   (rewrite + retry)
    │                              │
    │                              ▼
    │                      LLM generation
    │                    (Groq / configurable)
    │                              │
    │                              ▼
    │                   Hallucination check
    │                              │
    └── Route: web search          ▼
        (optional provider)  Response + citations
                             + TTL session memory
```

---

## Tech stack

| Component     | Tool                                 | Role                                       |
| ------------- | ------------------------------------ | ------------------------------------------ |
| LLM inference | Groq API                             | Fast hosted inference (API key required)   |
| Embeddings    | sentence-transformers                | Local `all-MiniLM-L6-v2` (384-dim vectors) |
| Vector store  | ChromaDB                             | Persistent local vector DB                 |
| Sparse search | Persisted inverted-index BM25        | Incremental Okapi BM25 + atomic disk sync  |
| Reranker      | cross-encoder/ms-marco-MiniLM-L-6-v2 | Local cross-encoder reranking              |
| Orchestration | LangChain + LangGraph                | Stateful agent graph + MemorySaver         |
| Protocol      | FastMCP (`mcp`)                      | Stdio & in-process knowledge tools         |
| Backend       | FastAPI + uvicorn                    | REST API with auth, rate limit, SSRF guard |
| Frontend      | Streamlit                            | Chat, Retrieval X-Ray & Metrics UI         |
| Observability | LangSmith + `logs/query_log.jsonl`   | Tracing, P50/P99 latency, token/cost logs  |

---

## Security model

- **Admin API key (`ADMIN_API_KEY`)**: Required via `X-API-Key` or `Authorization: Bearer` on all ingest (`/ingest/*`), delete (`/sources/*`, `/collection`), and eval (`/eval/*`) endpoints. Fails closed if `ADMIN_API_KEY` is unset.
- **Public Demo Mode (`READ_ONLY_DEMO=true`)**: Default on HuggingFace Spaces. The shared sample corpus is read-only (destructive routes return `403`); user uploads are routed to TTL-bounded per-session collections (`demo_session_<id>`, 1h TTL), and queries merge the shared corpus with only the caller's own active session collection.
- **Rate limiting & CORS**: `POST /api/v1/query` enforces a per-client sliding-window rate limit (`RATE_LIMIT_REQUESTS`, default `30` / `60s`, returning `429` with `Retry-After`). CORS origins are configured via `CORS_ORIGINS` (defaults to `localhost:8501`).
- **Upload limits**: Enforces allowed extensions (`.pdf`, `.docx`, `.txt`, `.md`, `.markdown`, `.csv`, `.xlsx`, `.xlsm`), max file size (`MAX_UPLOAD_MB`, default `10`), and max batch count (`MAX_BATCH_FILES`, default `5`).
- **SSRF guard**: URL ingestion allows `http`/`https` only, resolves DNS, blocks loopback/private/link-local/reserved IPs (including `169.254.169.254`), re-validates every redirect (max `3`), and caps response size (`5 MB`) and timeout (`10s`). YouTube URL ingestion is **disabled in `READ_ONLY_DEMO=true`** (fails closed with HTTP `400`) because the third-party `YoutubeLoader` does not use the SSRF-guarded HTTP transport for internal subrequests.
- **Prompt injection defense**: Retrieved chunks are wrapped in `<untrusted_context>` and `<retrieved_document>` delimiters with explicit instructions treating document text as untrusted data only.

---

## Evaluation results

Generated from `eval/results/results_table.md` (`eval/results/ablation_results.json`):

# Evaluation Results (2026-12-17T09:23:46.491512+00:00)

- Corpus files loaded: 6 (fastapi_security_docs.md, http_status_codes_reference.csv, hyde_paper_gao2023.pdf, rag_paper_lewis2020.pdf, rrf_paper_cormack2009.pdf, selfrag_paper_asai2023.pdf)
- Questions evaluated: 59 | Top-K: 5

## Retrieval Ablation (with 95% Bootstrap CI)

| Mode | Hit@K (95% CI) | Recall@K (95% CI) | MRR@K (95% CI) | nDCG@K (95% CI) | Avg Latency (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `dense` | 0.878 [0.775, 0.959] | 0.774 [0.677, 0.862] | 0.682 [0.572, 0.785] | 0.717 [0.620, 0.805] | 12.3 | 12.8 |
| `sparse` | 0.878 [0.775, 0.959] | 0.760 [0.658, 0.847] | 0.651 [0.541, 0.756] | 0.698 [0.602, 0.786] | 0.7 | 0.6 |
| `hybrid` | 0.918 [0.837, 0.980] | 0.827 [0.745, 0.908] | 0.732 [0.637, 0.824] | 0.776 [0.693, 0.855] | 13.0 | 13.5 |
| `hybrid_rerank` | 0.918 [0.837, 0.980] | 0.827 [0.745, 0.908] | 0.811 [0.713, 0.903] | 0.824 [0.733, 0.904] | 89.4 | 117.9 |

## Agentic Ablation (LLM-Judged)

Status: **NOT RUN** (no LLM API key / offline environment). Run with:
```bash
python -m eval.download_corpus && python -m eval.run_ablation --top-k 5 --with-llm
```

### BM25 50k-Chunk Scalability Benchmark

Measured in `tests/test_engineering_gaps.py::test_bm25_50k_chunks_latency_comparison` over 50,000 synthetic chunks:
- Rebuild `BM25Okapi` per query: **170.35 ms**
- Persisted incremental inverted-index query: **0.06 ms** (**2,781x** speedup)

---

## How to reproduce the evaluation

```bash
# 1. Download the 7-document public evaluation corpus (arXiv papers, FastAPI/ChromaDB docs, RFC 9110 CSV)
python -m eval.download_corpus

# 2. Run retrieval-only ablation & CI regression gate (no LLM key required)
python -m eval.run_ablation --top-k 5

# 3. Run full agentic ablation with cross-family LLM judge (requires API keys)
export GROQ_API_KEY=...
export EVAL_JUDGE_PROVIDER=groq        # or openai / anthropic
export EVAL_JUDGE_MODEL=llama-3.3-70b-versatile
python -m eval.run_ablation --top-k 5 --with-llm
```

---

## Known limitations

- **In-process conversation memory**: `ConversationMemory` (`backend/agent/memory.py`) is bounded (`MEMORY_MAX_SESSIONS=500`, `MEMORY_TTL_SECONDS=3600`) and **not durable** across server restarts or multiple worker processes.
- **Web search**: Disabled by default (`WEB_SEARCH_PROVIDER=disabled`); requires setting `WEB_SEARCH_PROVIDER=tavily` (with `TAVILY_API_KEY`) or `serper` (with `SERPER_API_KEY`).
- **Offline / Docker / RAGAS status**: Automated pytest suite (**57/57** tests) and retrieval ablation (6 public documents, 59 questions) pass. The cross-family LLM-judged ablation (`--with-llm`, blocked by Groq free-tier 8k TPM / 100 RPD limits) and Docker Compose runtime build are **NOT RUN**; RAGAS scoring is optional and not verified in CI.

---

## Quick start

```bash
python3.11 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
# Set GROQ_API_KEY and ADMIN_API_KEY in .env

# Terminal 1 — FastAPI Backend
./venv/bin/python -m uvicorn backend.api.main:app --reload --port 8000

# Terminal 2 — Streamlit UI
./venv/bin/python -m streamlit run frontend/app.py
```

### Docker Compose (multi-stage `Dockerfile` + single `requirements.txt`)

```bash
docker compose up --build
```

- Chat + Eval UI: `http://localhost:8501`
- FastAPI Docs: `http://localhost:8000/docs`

### Running Tests

```bash
python -m pytest -v tests/
```
