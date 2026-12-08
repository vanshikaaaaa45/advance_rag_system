# Advanced Production RAG & Agentic Knowledge Platform — Complete Architecture & Technical Guide

## 1. Why This Project Was Built (Problem Statement)

Organizations store operational knowledge across scattered formats: PDFs, Word documents (`.docx`), Excel spreadsheets (`.xlsx`/`.csv`), Markdown wikis, plain text notes, web pages, and video transcripts.

Standard tutorial RAG (`PDF → split → vector search → LLM`) breaks in production for five concrete reasons:
1. **Vector-only blind spots:** Semantic embeddings capture paraphrases well, but miss exact error codes (`ERR_GW_504`), product/model IDs (`ms-marco-MiniLM-L-6-v2`), and config constants (`RRF_K=60`).
2. **Poor chunk ranking:** Top-K embedding similarity often returns topically related paragraphs that do not actually answer the question.
3. **No self-correction or conversation awareness:** Fixed single-pass pipelines cannot recover from weak initial retrieval, enforce grounded answers, or resolve follow-up pronouns (`"Which model does it use?"`) without real memory wiring.
4. **No proof of quality, latency, or cost:** Without golden evaluation datasets, RAGAS/LLM-as-a-judge scoring, and token/latency logging, teams cannot prove whether hybrid search or reranking helps or hurts.
5. **Isolated tools:** Knowledge trapped inside one UI cannot be discovered or invoked by external AI agents without a standard protocol like **MCP (Model Context Protocol)**.

**What this platform solves:** It ingests multi-format knowledge sources, runs a configurable **Hybrid Retrieval + Cross-Encoder Reranking** pipeline, orchestrates queries through a **stateful LangGraph + MCP agent** with **grounded citations and bounded retries**, and proves quality through **automated `pytest` regression gates, 4-strategy retrieval benchmarks, RAGAS + LLM-as-a-judge evaluation, token/cost monitoring, and Docker Compose packaging**.

---

## 2. What Existed Originally vs. What We Upgraded & Fixed

### Original Baseline (Already Implemented)
- Multi-source loaders for PDF, URL, YouTube, and CSV (`backend/ingestion/loaders.py`).
- `all-MiniLM-L6-v2` embeddings + persistent ChromaDB (`backend/ingestion/embedder.py`).
- Dense retrieval + `BM25Okapi` sparse retrieval + RRF (`k=60`) + `ms-marco-MiniLM-L-6-v2` cross-encoder reranking.
- Initial 7-node LangGraph graph (`route_query`, HyDE `rewrite_query`, `retrieve`, `grade_documents`, `generate`, `grade_answer`, `direct_answer`).
- FastAPI server (`backend/api/main.py`, `routes.py`), Streamlit UI (`app.py`, `app_hf.py`), JSONL latency logging, and HF Spaces `Dockerfile`.

### Bugs Fixed & Engineering Upgrades Added (Phases 1–5)
1. **Fixed 3.5-minute import hang:** Replaced eager module-level HuggingFace model loading with lazy initialization (`get_pipeline()`, `get_retrieval_pipeline()`, `local_files_only` offline fallback).
2. **Multi-format ingestion & metadata:** Added `.docx` (headings + tables), `.txt`/`.md`, and `.xlsx`/`.xlsm` (sheet-by-sheet) loaders; normalized `doc_id`, `chunk_id` (scoped per `source + chunk_index + content`), `source_type`, `ingested_at`, `page`/`sheet_name`/`section`; added `GET /api/v1/sources` and `DELETE /api/v1/sources/{source_name}`.
3. **Fixed retrieval pipeline bugs:**
   - Replaced `.lower().split()` in BM25 with regex tokenization (`[a-z0-9_]+`) so punctuation never breaks exact keyword matches.
   - Added ChromaDB `where` metadata filtering (`source`, `source_type`) to both dense and sparse search.
   - Fixed `RRFFusion.fuse()` truncating to 5 results *before* reranking (`TOP_K_FUSION = 15` now feeds `CrossEncoderReranker` → top-5).
   - Built unified 4-mode `RetrievalPipeline` (`dense`, `sparse`, `hybrid`, `hybrid_rerank`) and `retrieval_benchmark.py`.
4. **Fixed Agentic RAG & broken memory:**
   - Wired `ConversationMemory` (`chat_history`) + LangGraph `MemorySaver` (`thread_id=session_id`) into routing, HyDE, generation, and direct answers.
   - Replaced fragile `"yes" in verdict` string checks with Pydantic v2 structured schemas (`RouteDecision`, `BatchDocumentGrades`, `GroundingVerdict`, `CitationItem`).
   - Batched document grading into 1 LLM call, skipped initial HyDE on exact error-code queries, enforced `MAX_CONTEXT_CHARS=6000` context budgeting, and returned structured `[Source i]` citations.
5. **Added MCP (Model Context Protocol):**
   - Built `backend/mcp_server.py` (`FastMCP` stdio server) + `backend/mcp_client.py` (`RAGMCPClient`) + wired LangGraph `discover_tools` and `retrieve` to discover and call `search_documents` dynamically.
6. **Wired Evaluation, Tracing, Cost, CI & Docker:**
   - Curated 12-question golden dataset (`data/eval_dataset.json`), upgraded `ragas_eval.py` (`context_recall` + `run_llm_judge`), fixed `/api/v1/metrics` returning hardcoded `0.0`, added token/cost tracking (`tracing.py`, `logger.py`), added 31 `pytest` tests + GitHub Actions CI + multi-container `docker-compose.yml`.

---

## 3. System Architecture

```mermaid
flowchart LR
    User["User / Client"] --> UI["Streamlit UI (app.py / app_hf.py)"]
    UI -->|HTTP REST| API["FastAPI Backend (:8000)"]

    subgraph Ingestion["Ingestion Pipeline"]
        Load["MultiSourceLoader (PDF/DOCX/TXT/CSV/XLSX/URL/YT)"] --> Chunk["DocumentChunker (Metadata + Scoped IDs)"]
        Chunk --> Embed["EmbeddingStore (all-MiniLM-L6-v2 + ChromaDB)"]
    end

    subgraph Agent["LangGraph Stateful Agent (MemorySaver)"]
        API --> Disc["1. discover_tools (MCP)"]
        Disc --> Route["2. route_query (RouteDecision)"]
        Route -->|direct| Direct["direct_answer"]
        Route -->|websearch| Web["web_search"]
        Route -->|vectorstore + needs_hyde| HyDE["3. rewrite_query (HyDE)"]
        Route -->|vectorstore + exact code| Ret["4. retrieve (MCP or Pipeline)"]
        HyDE --> Ret
        Ret --> GradeDocs["5. grade_documents (Batched Pydantic)"]
        GradeDocs -->|needs_rewrite & count<2| HyDE
        GradeDocs -->|ok| Gen["6. generate (Budgeted Context + Citations)"]
        Gen --> GradeAns["7. grade_answer (GroundingVerdict)"]
        GradeAns -->|ungrounded & count<2| Gen
    end

    subgraph Retrieval["4-Mode Retrieval Engine & MCP"]
        MCP["MCP Server (mcp_server.py)"] <-->|stdio / in-process| Disc
        Ret <--> MCP
        MCP --> RP["RetrievalPipeline"]
        RP --> Dense["Dense (ChromaDB)"]
        RP --> Sparse["Sparse (BM25Okapi)"]
        Dense --> RRF["RRF Fusion (top-15)"]
        Sparse --> RRF
        RRF --> Rerank["Cross-Encoder (top-5)"]
    end

    subgraph EvalOps["Evaluation, Tracing & CI"]
        API --> Logger["QueryLogger (query_log.jsonl: P50/P99, Tokens, Cost)"]
        API --> Eval["RAGAS + LLM-as-a-Judge + Retrieval Benchmark"]
        API --> Trace["LangSmith / Langfuse Callbacks"]
    end
```

### What the System Can Do (API & UI Capabilities)
- **REST API (`/api/v1`):**
  - `GET /health` — Non-blocking liveness probe.
  - `POST /api/v1/ingest/file` & `POST /api/v1/ingest/url` — Multi-format ingestion.
  - `GET /api/v1/sources` & `DELETE /api/v1/sources/{source_name}` — Source inventory management.
  - `POST /api/v1/retrieve` — Direct 4-mode retrieval with `source` / `source_type` filters.
  - `POST /api/v1/query` — Full stateful LangGraph + MCP RAG query returning citations, route, grounding status, and node trace.
  - `GET /api/v1/mcp/tools` — Live MCP tool discovery.
  - `GET|POST /api/v1/eval/retrieval-benchmark` — 4-strategy retrieval comparison benchmark.
  - `GET|POST /api/v1/eval/ragas` — Golden dataset RAGAS + LLM-as-a-judge evaluation.
  - `GET /api/v1/metrics`, `/metrics/detail`, `/metrics/latency`, `/tracing/status` — Observability endpoints.
- **Streamlit UI (3 Tabs):** `💬 Chat` (mode/filter controls + inline citations), `🧪 Retrieval Benchmark`, and `📊 Metrics` (latency, tokens, cost, RAGAS averages, top sources).

---

## 4. Complete File Structure

```text
advanced-rag/
├── .dockerignore                         # Excludes venv, .env, chroma_db, logs from Docker builds
├── .env.example                          # Template environment variables (no secrets)
├── .github/workflows/ci.yml              # GitHub Actions CI running pytest on push/PR
├── .python-version                       # Python 3.11 pin
├── Dockerfile                            # Single-container HuggingFace Spaces Streamlit image
├── Dockerfile.backend                    # FastAPI backend container (:8000) with HEALTHCHECK
├── Dockerfile.frontend                   # Streamlit frontend container (:8501) with HEALTHCHECK
├── docker-compose.yml                    # Multi-container orchestration (backend + frontend + volumes)
├── README.md                             # Project overview, setup, and commands
├── requirements.txt                      # Full pinned dependencies (backend + eval + mcp + pytest)
├── requirements_hf.txt                   # Minimal dependencies for HuggingFace Spaces
├── backend/
│   ├── config.py                         # Central paths, models, chunking, retrieval & retry limits
│   ├── llm.py                            # Groq/Ollama connector, context budgeting, citations, token usage
│   ├── mcp_server.py                     # FastMCP server (search_documents, list_sources, chunks, metrics)
│   ├── mcp_client.py                     # MCP client supporting stdio subprocess & in-process sessions
│   ├── api/
│   │   ├── main.py                       # FastAPI app, CORS, Loguru logging, /health
│   │   └── routes.py                     # REST endpoints (lazy pipeline, query, ingest, eval, MCP, metrics)
│   ├── ingestion/
│   │   ├── loaders.py                    # MultiSourceLoader (PDF, DOCX, TXT/MD, CSV, Excel, URL, YouTube)
│   │   ├── chunker.py                    # Recursive splitter, normalized metadata, scoped chunk_id dedup
│   │   ├── embedder.py                   # HuggingFaceEmbeddings + ChromaDB + source CRUD + metadata filters
│   │   └── pipeline.py                   # Orchestrates load -> chunk -> embed -> store
│   ├── retrieval/
│   │   ├── dense.py                      # ChromaDB dense vector search wrapper
│   │   ├── sparse.py                     # BM25Okapi search with regex alphanumeric tokenizer
│   │   ├── fusion.py                     # Reciprocal Rank Fusion (1/(k+rank), top-15 pool)
│   │   ├── reranker.py                   # CrossEncoder (ms-marco-MiniLM-L-6-v2) top-5 reranker
│   │   └── pipeline.py                   # Unified 4-mode RetrievalPipeline + step timings
│   ├── agent/
│   │   ├── schemas.py                    # Pydantic v2 models (RouteDecision, BatchDocumentGrades, GroundingVerdict)
│   │   ├── memory.py                     # Session conversation history buffer
│   │   ├── nodes.py                      # LangGraph node implementations + MCP tool invocation
│   │   └── graph.py                      # Compiled StateGraph(RAGState) with MemorySaver checkpointer
│   └── evaluation/
│       ├── logger.py                     # JSONL query logger (P50/P99, tokens, cost, top sources, RAGAS)
│       ├── ragas_eval.py                 # RAGAS metrics + structured LLM-as-a-judge + golden eval runner
│       ├── retrieval_benchmark.py        # 4-strategy retrieval benchmark (HitRate@K, MRR@K, Recall@K, latency)
│       └── tracing.py                    # LangSmith/Langfuse status, token extraction, USD cost estimation
├── data/
│   ├── eval_dataset.json                 # 12 curated golden Q&A pairs across all sample files
│   ├── retrieval_eval_sample.json        # 6 retrieval-focused test queries
│   └── sample_docs/                      # rag_architecture.md, incident_runbook.txt, api_limits.csv, deployment_policy.md
├── docs/
│   ├── PROJECT_ARCHITECTURE_AND_GUIDE.md # This document
│   └── TESTING_AND_VERIFICATION_GUIDE.md # Complete testing & verification manual
├── frontend/
│   ├── app.py                            # Streamlit UI calling FastAPI via API_BASE_URL
│   └── app_hf.py                         # Standalone Streamlit UI for HuggingFace Spaces
├── logs/
│   ├── query_log.jsonl                   # Persistent query/metrics log
│   └── retrieval_benchmark.json          # Saved 4-strategy retrieval benchmark output
└── tests/
    ├── test_api_phase1.py                # FastAPI health, upload validation, source CRUD
    ├── test_ingestion_loaders.py         # DOCX, TXT/MD, Excel, CSV, URL type detection
    ├── test_chunker_metadata.py          # Metadata normalization & cross-source chunk_id scoping
    ├── test_retrieval_phase2.py          # Regex BM25, filtering, RRF math, real CrossEncoder, benchmark
    ├── test_agentic_phase3.py            # Routing, exact-code HyDE bypass, bounded retries, memory, budget
    ├── test_mcp_phase4.py                # In-process MCP tools, stdio JSON-RPC discovery, LangGraph+MCP
    └── test_eval_and_prod_phase5.py      # Golden dataset schema, CI retrieval gate, judge, metrics, Docker/CI files
```

---

## 5. Technical Knowledge Needed to Build & Defend This Project

If an interviewer asks how you built this from scratch, these are the core concepts you should know cleanly:

1. **Embeddings vs. Sparse Search (Dense + BM25):**
   - *Bi-encoder embeddings (`all-MiniLM-L6-v2`)* map text to 384-dim unit vectors and compare cosine similarity (`1 - distance`). Strong at synonyms/paraphrases; weak at rare IDs/codes.
   - *BM25 (`rank-bm25`)* scores exact term overlap weighted by Inverse Document Frequency (IDF) and normalized by document length. Strong at codes/acronyms; weak at paraphrases.
   - *Key gotcha:* Tokenization matters (`split()` fails on `"ERR_GW_504?"` because of `?`), and on tiny corpora (`N <= 3`) BM25 IDF can drop to `0` when words appear in half the documents.

2. **Reciprocal Rank Fusion (RRF) & Cross-Encoder Reranking:**
   - Dense similarity (`0..1`) and BM25 (`0..15+`) are on incompatible scales. RRF combines **ranks** instead: `score = Σ 1 / (60 + rank)`.
   - *Retrieve-then-Rerank:* A bi-encoder embeds query and doc separately. A **Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`) feeds `[CLS] query [SEP] chunk [SEP]` together, capturing negation and exact question-answer entailment. Because it is slower (~80ms on CPU for 10–15 pairs), we only run it on the top-15 RRF pool (`TOP_K_FUSION = 15`) to select the final top-5 (`TOP_K_RERANK = 5`).

3. **Stateful Agentic Orchestration (LangGraph + Pydantic):**
   - Unlike linear chains, LangGraph models cyclic state transitions (`StateGraph(RAGState)` with `MemorySaver` checkpointer keyed by `thread_id`).
   - Structured outputs (`with_structured_output` + JSON fallback) guarantee `RouteDecision`, `BatchDocumentGrades`, and `GroundingVerdict` never crash on conversational LLM filler.
   - Bounded retry counters (`MAX_REWRITE_ATTEMPTS=2`, `MAX_GENERATION_ATTEMPTS=2`) + `tried_queries` prevent infinite loops and runaway latency/token burn.

4. **HyDE (Hypothetical Document Embeddings) & Context Engineering:**
   - Questions and document answers live in slightly different vocabulary spaces. HyDE generates a short hypothetical answer first and embeds *that* for retrieval—**except** for exact error-code queries (`ERR_GW_504`), where HyDE is skipped on pass 1 so verbatim BM25 matching runs directly.
   - `format_context()` enforces `MAX_CONTEXT_CHARS=6000` so retrieved chunks never silently overflow the model's context window.

5. **Model Context Protocol (MCP):**
   - MCP is a standardized JSON-RPC interface separating AI **tools** (`mcp_server.py`) from **agents/clients** (`mcp_client.py`).
   - Any MCP-compatible client can launch `python -m backend.mcp_server` over `stdio`, call `list_tools()` to discover schemas dynamically, and invoke `search_documents`—and stdout must stay clean (logs go to `stderr`).

6. **Evaluation, Observability & Production Engineering:**
   - **IR Retrieval Metrics:** `HitRate@K` (did at least 1 right chunk appear?), `MRR@K` (how high was the first right chunk ranked?), `Term Recall@K`, and `P50/P95` latency.
   - **Generation & End-to-End Metrics:** **RAGAS** (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) + structured **LLM-as-a-judge**.
   - **Production Hygiene:** Lazy-loading ML weights so FastAPI `/health` boots instantly, token/cost accounting, `pytest` mocks so CI never depends on external paid APIs, and multi-container Docker Compose with healthchecks.

---

## 6. Observed Retrieval Benchmark Results (12 Golden Queries, Top-3)

Recorded on `data/eval_dataset.json` across the 4 sample files (10 chunks in isolated ChromaDB):

| Mode | HitRate@3 | MRR@3 | Term Recall@3 | Avg Latency | P50 | P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | `1.0` | `0.875` | `1.0` | `12.12 ms` | `12.0 ms` | `12.47 ms` |
| `sparse` | `1.0` | `1.0` | `1.0` | `1.99 ms` | `1.89 ms` | `2.27 ms` |
| `hybrid` | `1.0` | `0.9583` | `1.0` | `14.86 ms` | `14.53 ms` | `16.7 ms` |
| `hybrid_rerank` | `1.0` | `1.0` | `1.0` | `97.83 ms` | `93.96 ms` | `98.13 ms` |

**Key takeaway:** Pure dense search dropped `MRR@3` to `0.875` (ranking some exact-term answers lower), RRF hybrid lifted it to `0.9583`, and cross-encoder reranking restored `MRR@3 = 1.0` at ~83 ms extra CPU cost over hybrid.

