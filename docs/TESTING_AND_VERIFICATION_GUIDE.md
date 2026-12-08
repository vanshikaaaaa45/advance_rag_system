# Testing & Verification Manual — Advanced Production RAG

This guide documents how the project is tested, what each test verifies, and every exact command to reproduce offline CI tests, retrieval benchmarks, MCP verification, live FastAPI/Groq runs, Streamlit UI walkthroughs, and Docker Compose checks.

---

## 1. How Testing Is Structured (Test Pyramid)

1. **Layer 1 — Ingestion & Chunking (`tests/test_ingestion_loaders.py`, `tests/test_chunker_metadata.py`):**
   - Verifies real parsing of `.docx` (headings + tables), `.txt`/`.md`, `.csv`, and `.xlsx` (multi-sheet) using in-memory `BytesIO` documents and temp files.
   - Verifies normalized chunk metadata (`doc_id`, `chunk_id`, `word_count`, `ingested_at`), cross-source collision safety, and same-source deduplication.
2. **Layer 2 — Retrieval & Reranking (`tests/test_retrieval_phase2.py`):**
   - Verifies BM25 regex tokenization, Chroma metadata filtering, exact RRF `1/(60+rank)` math, **real** `ms-marco-MiniLM-L-6-v2` `CrossEncoderReranker` ordering, 4-mode `RetrievalPipeline`, and benchmark report generation.
3. **Layer 3 — Stateful Agentic RAG (`tests/test_agentic_phase3.py`):**
   - Uses `ScriptedChatModel` (offline `GenericFakeChatModel`) + `InMemoryRetrievalStore` to verify the **real compiled LangGraph `StateGraph`** without burning Groq API quota:
     - `direct` routing skips retrieval.
     - Exact-code queries (`ERR_GW_504`) bypass initial HyDE (`needs_hyde=False`) and return structured `[Source i]` citations.
     - Bounded retries stop cleanly at `MAX_REWRITE_ATTEMPTS=2` and `MAX_GENERATION_ATTEMPTS=2`.
     - Context budgeting truncates cleanly at `max_chars`.
     - `/api/v1/query` injects prior conversation turns for the same `session_id`.
4. **Layer 4 — MCP Integration (`tests/test_mcp_phase4.py`):**
   - Verifies all 4 MCP tools (`search_documents`, `list_sources`, `get_document_chunks`, `get_rag_metrics`) via in-process `FastMCP`.
   - Spawns `python -m backend.mcp_server` as a **real subprocess** over `stdio` JSON-RPC to verify live MCP tool discovery.
   - Verifies LangGraph's `discover_tools` and `retrieve` nodes discovering and invoking `search_documents` over MCP.
5. **Layer 5 — Golden Regression Gate, Eval, Cost & Packaging (`tests/test_eval_and_prod_phase5.py`, `tests/test_api_phase1.py`):**
   - Validates `data/eval_dataset.json` (>=12 entries).
   - Runs a live retrieval regression gate over `data/sample_docs/` asserting `HitRate@3 >= 0.85` and `MRR@3 >= 0.80`.
   - Verifies structured `run_llm_judge`, `run_golden_evaluation`, `QueryLogger` token/cost/RAGAS aggregation, non-hardcoded `/api/v1/metrics`, `/api/v1/tracing/status`, and presence of Docker & GitHub Actions CI files.

---

## 2. Exact Offline Verification Commands (No Groq Key Needed)

Always start from the project root:
```bash
cd /Users/vanshikachauhan/Desktop/AI_ENGINEER/advanced-rag
```

### A. Run the Complete Automated Suite (31 Tests)
```bash
HF_HUB_OFFLINE=1 ./venv/bin/python -m pytest -v tests/
```
*(Note: `HF_HUB_OFFLINE=1` tells HuggingFace to load cached local models immediately without waiting on network HEAD checks. Drop `HF_HUB_OFFLINE=1` the very first time you run on a fresh machine so models download once.)*

### B. Run Individual Phase Test Files
```bash
HF_HUB_OFFLINE=1 ./venv/bin/python -m pytest -v tests/test_ingestion_loaders.py
HF_HUB_OFFLINE=1 ./venv/bin/python -m pytest -v tests/test_chunker_metadata.py
HF_HUB_OFFLINE=1 ./venv/bin/python -m pytest -v tests/test_api_phase1.py
HF_HUB_OFFLINE=1 ./venv/bin/python -m pytest -v tests/test_retrieval_phase2.py
HF_HUB_OFFLINE=1 ./venv/bin/python -m pytest -v tests/test_agentic_phase3.py
HF_HUB_OFFLINE=1 ./venv/bin/python -m pytest -v tests/test_mcp_phase4.py
HF_HUB_OFFLINE=1 ./venv/bin/python -m pytest -v tests/test_eval_and_prod_phase5.py
```

### C. Run 4-Strategy Retrieval Benchmark (Isolated Temp ChromaDB)
Evaluates `dense`, `sparse`, `hybrid`, and `hybrid_rerank` over `data/eval_dataset.json` without mutating your `chroma_db/`:
```bash
HF_HUB_OFFLINE=1 ./venv/bin/python -m backend.evaluation.retrieval_benchmark \
  --sample \
  --dataset data/eval_dataset.json \
  --top-k 3
```
Output is saved to `logs/retrieval_benchmark.json`.

### D. Verify Standalone MCP `stdio` Server
```bash
./venv/bin/python -c "
from backend.mcp_client import RAGMCPClient
client = RAGMCPClient()
print('Discovered MCP tools:', [t.name for t in client.list_tools()])
print('Sources:', client.call_tool('list_sources'))
print('Metrics:', client.call_tool('get_rag_metrics')['total_queries'])
"
```

---

## 3. Live FastAPI + Groq End-to-End Verification

### Step 1: Verify `.env` and Boot FastAPI
Ensure `GROQ_API_KEY=...` is set in `.env`, then start the backend in **Terminal 1**:
```bash
./venv/bin/python -m uvicorn backend.api.main:app --reload --port 8000
```
Interactive OpenAPI docs: `http://localhost:8000/docs`

### Step 2: Run Live Endpoint Tests (`curl`) in **Terminal 2**

#### 1) Liveness, Tracing Status & MCP Tools
```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/api/v1/tracing/status
curl -s http://localhost:8000/api/v1/mcp/tools
```

#### 2) Multi-Format File Ingestion & Source Inventory
```bash
curl -s -F "file=@data/sample_docs/incident_runbook.txt" http://localhost:8000/api/v1/ingest/file
curl -s -F "file=@data/sample_docs/rag_architecture.md" http://localhost:8000/api/v1/ingest/file
curl -s -F "file=@data/sample_docs/api_limits.csv" http://localhost:8000/api/v1/ingest/file
curl -s -F "file=@data/sample_docs/deployment_policy.md" http://localhost:8000/api/v1/ingest/file
curl -s http://localhost:8000/api/v1/sources
```

#### 3) Direct Retrieval & Metadata Filter Test
```bash
curl -s -X POST http://localhost:8000/api/v1/retrieve \
  -H "Content-Type: application/json" \
  -d '{"question":"ERR_GW_504","mode":"sparse","top_k":3,"source_type":"txt"}'
```

#### 4) Live Agentic Query Tests (Routing, Grounding, Citations & Memory)
```bash
# Test A: Direct conversational route (skips retrieval)
curl -s -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is 25 + 17?","session_id":"live-test-1"}'

# Test B: Exact-code RAG route + citations
curl -s -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What does ERR_GW_504 trigger when upstream latency exceeds 15000ms?","session_id":"live-test-2","retrieval_mode":"hybrid_rerank"}'

# Test C: Multi-turn follow-up memory (same session_id)
curl -s -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Which fallback model does it use?","session_id":"live-test-2"}'
```

#### 5) Live Golden Evaluation (RAGAS + LLM-as-a-Judge) & Metrics
```bash
# Evaluate 3 golden samples via Groq
curl -s -X POST http://localhost:8000/api/v1/eval/ragas \
  -H "Content-Type: application/json" \
  -d '{"max_samples":3,"include_ragas":true}'

# Inspect saved RAGAS report & aggregated metrics
curl -s http://localhost:8000/api/v1/eval/ragas
curl -s http://localhost:8000/api/v1/metrics
curl -s http://localhost:8000/api/v1/metrics/detail
```

#### 6) Source Deletion
```bash
curl -s -X DELETE http://localhost:8000/api/v1/sources/api_limits.csv
```

---

## 4. Streamlit UI Verification

### Standard API-Connected UI (`frontend/app.py`)
With FastAPI running on port `8000`:
```bash
./venv/bin/python -m streamlit run frontend/app.py
```
Visit `http://localhost:8501` and test:
- **Sidebar:** Upload `.pdf`, `.docx`, `.txt`/`.md`, `.csv`, `.xlsx`; toggle `Retrieval strategy` and `Filter by file type`.
- **💬 Chat Tab:** Verify `[Source i]` citations, route + grounded caption, and multi-turn follow-ups.
- **🧪 Retrieval Benchmark Tab:** Click **Run Retrieval Benchmark** and confirm table + bar chart render.
- **📊 Metrics Tab:** Click **Refresh metrics** and confirm `Total Tokens`, `Est. Cost`, `Avg Faithfulness`, `Avg Relevancy`, `Top cited sources`, and latency chart display.

### HuggingFace Spaces Standalone UI (`frontend/app_hf.py`)
```bash
./venv/bin/python -m streamlit run frontend/app_hf.py --server.port 8502
```

---

## 5. Docker Compose & CI Verification

### Docker Compose (Requires Docker Desktop / OrbStack)
```bash
# Install Docker Desktop on macOS if not yet installed:
brew install --cask docker

# Build & boot backend (:8000) + frontend (:8501)
docker compose up --build
```
Verify:
- `curl -s http://localhost:8000/health`
- `http://localhost:8501`

### GitHub Actions CI
Push to `main`/`master` or open a Pull Request; `.github/workflows/ci.yml` automatically installs `requirements.txt` on Python 3.11 and runs `pytest -v tests/`.

---

## 6. Known Environment Notes & Troubleshooting
1. **`./venv/bin/pip` bad interpreter:** Because `venv/` was copied from an earlier directory, invoke pip and python via `./venv/bin/python -m pip ...` or `./venv/bin/python -m pytest ...` (or recreate `venv` cleanly with `python3.11 -m venv venv && ./venv/bin/python -m pip install -r requirements.txt`).
2. **`mcp` vs `starlette` compatibility:** `requirements.txt` and `requirements_hf.txt` pin `mcp==1.12.4` + `pydantic==2.9.2` so `fastapi==0.115.0` (`starlette==0.38.6`) runs without conflicts.
3. **Offline test speed:** If HuggingFace Hub retries cause slow model loading in offline environments, set `HF_HUB_OFFLINE=1`.

