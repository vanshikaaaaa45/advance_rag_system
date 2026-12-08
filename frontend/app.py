"""
frontend/app.py — Streamlit UI for the Advanced Production RAG & Agentic Knowledge Platform.
"""

import os
import sys

import requests
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from frontend.ui_helpers import (  # noqa: E402
    render_assistant_details,
    render_benchmark_summary,
    render_metrics_dashboard,
    render_ragas_report,
    render_retrieval_xray,
)

st.set_page_config(
    page_title="TraceRAG — Agentic RAG & Eval Platform",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 Knowledge Base")
    st.divider()

    st.subheader("Add a URL or YouTube video")
    url_input = st.text_input("URL", placeholder="https://... or YouTube link")
    if st.button("Ingest URL", use_container_width=True):
        if url_input:
            with st.spinner("Ingesting..."):
                try:
                    res = requests.post(f"{API_BASE}/ingest/url", json={"url": url_input})
                    data = res.json()
                    st.success(f"✅ {data['message']}")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("Please enter a URL")

    st.divider()

    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files (PDF, DOCX, TXT, MD, CSV, Excel)",
        type=["pdf", "docx", "txt", "md", "csv", "xlsx", "xlsm"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button(f"Ingest {len(uploaded_files)} File(s)", use_container_width=True):
        with st.spinner(f"Processing {len(uploaded_files)} file(s)..."):
            try:
                files_payload = [
                    ("files", (uf.name, uf.getvalue(), uf.type or "application/octet-stream"))
                    for uf in uploaded_files
                ]
                res = requests.post(f"{API_BASE}/ingest/files", files=files_payload)
                data = res.json()
                if res.status_code == 200:
                    st.success(
                        f"✅ Ingested {data['files_succeeded']}/{data['files_total']} file(s) "
                        f"→ {data['total_chunks_created']} chunks stored."
                    )
                    for item in data.get("results", []):
                        if not item.get("success"):
                            st.error(f"Failed '{item.get('source')}': {item.get('error')}")
                else:
                    st.error(data.get("detail", "Upload failed"))
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()

    st.subheader("Quick Demo Data")
    if st.button("⚡ Load Sample Docs (PDF/DOCX/XLSX/CSV/MD)", use_container_width=True):
        with st.spinner("Ingesting built-in multi-format sample docs..."):
            try:
                res = requests.post(f"{API_BASE}/ingest/samples")
                if res.ok:
                    d = res.json()
                    st.success(f"✅ Loaded {d['files_loaded']} files → {d['total_chunks_created']} chunks.")
                    st.rerun()
                else:
                    st.error(res.json().get("detail", "Failed to load sample docs"))
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()

    # Live Indexed Sources Inventory
    try:
        src_res = requests.get(f"{API_BASE}/sources", timeout=5)
        sources_list = src_res.json().get("sources", []) if src_res.ok else []
    except Exception:
        sources_list = []

    total_chunks = sum(int(s.get("chunk_count", 0)) for s in sources_list)
    with st.expander(f"🗂️ Indexed Sources ({len(sources_list)} files · {total_chunks} chunks)", expanded=False):
        if not sources_list:
            st.caption("No documents indexed yet.")
        for s in sources_list:
            c_name, c_del = st.columns([4, 1])
            c_name.markdown(f"`{s['source']}` · {s.get('source_type', '')} ({s.get('chunk_count', 0)})")
            if c_del.button("🗑️", key=f"del_{s['source']}", help=f"Remove {s['source']}"):
                requests.delete(f"{API_BASE}/sources/{s['source']}")
                st.rerun()

    # Live MCP Tools Badge
    try:
        mcp_res = requests.get(f"{API_BASE}/mcp/tools", timeout=5)
        mcp_tools = mcp_res.json().get("tools", []) if mcp_res.ok else []
    except Exception:
        mcp_tools = []
    with st.expander(f"🔌 MCP Tools ({len(mcp_tools)} Active)", expanded=False):
        if not mcp_tools:
            st.caption("Backend unreachable or MCP tools unavailable.")
        for tool in mcp_tools:
            st.markdown(f"- **`{tool['name']}`**: {tool['description'].strip().splitlines()[0]}")

    st.divider()

    st.subheader("Options")
    retrieval_mode = st.selectbox(
        "Retrieval strategy",
        ["hybrid_rerank", "hybrid", "dense", "sparse"],
        index=0,
    )
    source_type_filter = st.selectbox(
        "Filter by file type",
        ["All", "pdf", "docx", "txt", "csv", "excel", "url", "youtube"],
        index=0,
    )
    use_web = st.toggle(
        "Allow web search",
        value=False,
        help="Let the agent search the web when docs don't have the answer",
    )

    if st.button("🗑️ Reset Knowledge Base", use_container_width=True):
        requests.delete(f"{API_BASE}/collection")
        st.session_state.messages = []
        st.success("Knowledge base cleared!")
        st.rerun()

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("🔍 TraceRAG")
st.caption("Agentic Knowledge & Retrieval Eval Platform · Hybrid Search + LangGraph + MCP + RAGAS")

chat_tab, benchmark_tab, metrics_tab = st.tabs(
    ["💬 Chat & Agent Trace", "🧪 Retrieval X-Ray & Eval", "📊 Observability & Cost"]
)

# ── Chat Tab ──────────────────────────────────────────────────────────────────
with chat_tab:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_assistant_details(msg)

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Running LangGraph + MCP agent..."):
                try:
                    res = requests.post(
                        f"{API_BASE}/query",
                        json={
                            "question": prompt,
                            "session_id": st.session_state.session_id,
                            "use_web_search": use_web,
                            "retrieval_mode": retrieval_mode,
                            "source_type": None if source_type_filter == "All" else source_type_filter,
                        },
                    )
                    data = res.json()
                    if res.status_code != 200:
                        st.error(data.get("detail", "Query failed"))
                    else:
                        st.session_state.session_id = data.get("session_id")
                        answer = data.get("answer", "No answer returned.")
                        st.markdown(answer)

                        assistant_msg = {
                            "role": "assistant",
                            "content": answer,
                            "sources": data.get("sources", []),
                            "latency_ms": data.get("latency_ms", 0),
                            "route": data.get("route", "vectorstore"),
                            "is_grounded": data.get("is_grounded", True),
                            "rewrite_count": data.get("rewrite_count", 0),
                            "nodes_visited": data.get("nodes_visited", []),
                            "step_timings_ms": data.get("step_timings_ms", {}),
                            "mcp_tool_calls": data.get("mcp_tool_calls", []),
                            "token_usage": data.get("token_usage", {}),
                        }
                        render_assistant_details(assistant_msg)
                        st.session_state.messages.append(assistant_msg)
                except requests.exceptions.ConnectionError:
                    st.error("⚠️ Can't reach backend. Make sure FastAPI is running on port 8000.")
                except Exception as e:
                    st.error(f"Error: {e}")

# ── Retrieval X-Ray, Benchmark & RAGAS Eval Tab ──────────────────────────────
with benchmark_tab:
    st.subheader("1. Retrieval X-Ray (Compare Strategies on Any Query)")
    xray_query = st.text_input(
        "Test query for side-by-side retrieval inspection",
        value="What does ERR_GW_504 trigger?",
    )
    xray_k = st.slider("Top-K results per strategy", min_value=1, max_value=5, value=3)
    if st.button("🔍 Compare Dense vs BM25 vs Hybrid+Rerank"):
        with st.spinner("Running 3-way retrieval comparison..."):
            xray_results = {}
            for mode in ("dense", "sparse", "hybrid_rerank"):
                r = requests.post(
                    f"{API_BASE}/retrieve",
                    json={"question": xray_query, "mode": mode, "top_k": int(xray_k)},
                )
                if r.ok:
                    xray_results[mode] = r.json()
            render_retrieval_xray(xray_results)

    st.divider()
    st.subheader("2. 4-Strategy Golden Retrieval Benchmark")
    col_a, col_b = st.columns([1, 3])
    top_k_bench = col_a.number_input("Benchmark Top-K", min_value=1, max_value=10, value=5)
    if col_b.button("▶️ Run Retrieval Benchmark", type="primary"):
        with st.spinner("Running 4-strategy retrieval benchmark..."):
            res = requests.post(
                f"{API_BASE}/eval/retrieval-benchmark",
                json={"top_k": int(top_k_bench)},
            )
            if res.status_code == 200:
                st.success("Benchmark completed and saved!")
            else:
                st.error(res.json().get("detail", "Benchmark failed"))

    try:
        bench_res = requests.get(f"{API_BASE}/eval/retrieval-benchmark")
        render_benchmark_summary(bench_res.json())
    except Exception as e:
        st.warning(f"Benchmark data unavailable: {e}")

    st.divider()
    st.subheader("3. Golden Dataset RAGAS & LLM-as-a-Judge Evaluation")
    ec1, ec2, ec3 = st.columns([1, 1, 2])
    eval_samples = ec1.number_input("Samples to evaluate", min_value=1, max_value=12, value=3)
    include_ragas = ec2.checkbox("Include RAGAS metrics", value=True)
    if ec3.button("▶️ Run Golden Eval (RAGAS + Judge)"):
        with st.spinner("Evaluating golden dataset with LLM Judge & RAGAS..."):
            eval_res = requests.post(
                f"{API_BASE}/eval/ragas",
                json={"max_samples": int(eval_samples), "include_ragas": include_ragas},
            )
            if eval_res.ok:
                st.success("Golden evaluation completed!")
            else:
                st.error(eval_res.json().get("detail", "Evaluation failed"))

    try:
        saved_eval = requests.get(f"{API_BASE}/eval/ragas").json()
        render_ragas_report(saved_eval)
    except Exception as e:
        st.warning(f"Evaluation report unavailable: {e}")

# ── Observability & Cost Tab ──────────────────────────────────────────────────
with metrics_tab:
    st.subheader("System Observability, Step Latency & Token Cost")
    if st.button("🔄 Refresh metrics"):
        st.rerun()

    try:
        m = requests.get(f"{API_BASE}/metrics/detail").json()
        lat_data = requests.get(f"{API_BASE}/metrics/latency").json()
        tracing_info = requests.get(f"{API_BASE}/tracing/status").json()
        render_metrics_dashboard(m, lat_data, tracing_info)
    except Exception as e:
        st.error(f"Could not load metrics: {e}")
