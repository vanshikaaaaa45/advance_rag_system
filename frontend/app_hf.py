"""
frontend/app_hf.py — HuggingFace Spaces standalone version of the Advanced RAG Platform.
"""

import json
import os
import sys
import time

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("READ_ONLY_DEMO", "true")

from backend.security import (  # noqa: E402
    demo_session_manager,
    is_read_only_demo,
    sanitize_session_collection_name,
    validate_upload_metadata,
)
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


@st.cache_resource(show_spinner="Loading RAG pipeline... (first load takes ~30s)")
def load_pipeline():
    from backend.agent.graph import get_graph
    from backend.agent.memory import memory
    from backend.evaluation.logger import query_logger
    from backend.ingestion.pipeline import IngestionPipeline
    from backend.mcp_client import RAGMCPClient
    from backend.mcp_server import build_mcp_server
    from backend.retrieval.pipeline import RetrievalPipeline

    pipeline = IngestionPipeline()
    # Auto-seed built-in sample docs on cold HF Spaces boot if ChromaDB is empty
    if pipeline.store.count() == 0:
        pipeline.ingest_directory()
    graph = get_graph()
    retrieval = RetrievalPipeline()
    mcp_client = RAGMCPClient(in_process_server=build_mcp_server())

    return {
        "pipeline": pipeline,
        "graph": graph,
        "memory": memory,
        "logger": query_logger,
        "retrieval": retrieval,
        "mcp_client": mcp_client,
    }


if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = f"session-{int(time.time())}"

try:
    components = load_pipeline()
    pipeline_ready = True
except Exception as e:
    pipeline_ready = False
    st.error(f"Pipeline failed to load: {e}")

def _get_upload_pipeline(base_pipeline):
    """In READ_ONLY_DEMO mode, route uploads to a TTL-bounded per-session collection."""
    if not is_read_only_demo():
        return base_pipeline
    from backend.ingestion.embedder import EmbeddingStore
    from backend.ingestion.pipeline import IngestionPipeline

    col_name = demo_session_manager.touch(st.session_state.session_id)
    if hasattr(base_pipeline, "store") and hasattr(base_pipeline.store, "chroma_client"):
        demo_session_manager.cleanup_expired(base_pipeline.store.chroma_client)
    return IngestionPipeline(store=EmbeddingStore(collection_name=col_name))


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 Knowledge Base")
    if is_read_only_demo():
        st.info("Public Demo Mode: Sample corpus is read-only. Uploads are isolated to your session (1h TTL).")
    st.divider()

    st.subheader("Add a URL or YouTube video")
    url_input = st.text_input("URL", placeholder="https://... or YouTube link")
    if st.button("Ingest URL", use_container_width=True):
        if url_input and pipeline_ready:
            with st.spinner("Ingesting..."):
                try:
                    target_pipeline = _get_upload_pipeline(components["pipeline"])
                    result = target_pipeline.ingest_url(url_input)
                    if result["success"]:
                        st.success(
                            f"✅ Ingested {result['docs_loaded']} pages → {result['chunks_created']} chunks stored."
                        )
                    else:
                        st.error(f"Failed: {result.get('error')}")
                except Exception as e:
                    st.error(f"Error: {e}")
        elif not url_input:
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
            total_chunks = 0
            succeeded = 0
            target_pipeline = _get_upload_pipeline(components["pipeline"])
            for uf in uploaded_files:
                try:
                    raw_bytes = uf.getvalue()
                    validate_upload_metadata(uf.name, len(raw_bytes))
                    result = target_pipeline.ingest_file(raw_bytes, uf.name)
                    if result["success"]:
                        succeeded += 1
                        total_chunks += result["chunks_created"]
                    else:
                        st.error(f"Failed '{uf.name}': {result.get('error')}")
                except Exception as e:
                    st.error(f"Error '{uf.name}': {e}")
            if succeeded > 0:
                st.success(f"✅ Ingested {succeeded}/{len(uploaded_files)} file(s) → {total_chunks} chunks stored.")

    st.divider()

    if not is_read_only_demo():
        st.subheader("Quick Demo Data")
        if pipeline_ready and st.button("⚡ Load Sample Docs (PDF/DOCX/XLSX/CSV/MD)", use_container_width=True):
            with st.spinner("Ingesting built-in multi-format sample docs..."):
                d = components["pipeline"].ingest_directory()
                if d.get("success"):
                    st.success(f"✅ Loaded {d['files_loaded']} files → {d['total_chunks_created']} chunks.")
                    st.rerun()
                else:
                    st.error(d.get("error", "Failed to load sample docs"))
        st.divider()

    if pipeline_ready:
        sources_list = components["pipeline"].list_sources()
        total_chunks = sum(int(s.get("chunk_count", 0)) for s in sources_list)
        with st.expander(f"🗂️ Indexed Sources ({len(sources_list)} files · {total_chunks} chunks)", expanded=False):
            if not sources_list:
                st.caption("No documents indexed yet.")
            for s in sources_list:
                if is_read_only_demo():
                    st.markdown(f"`{s['source']}` · {s.get('source_type', '')} ({s.get('chunk_count', 0)}) [read-only]")
                else:
                    c_name, c_del = st.columns([4, 1])
                    c_name.markdown(f"`{s['source']}` · {s.get('source_type', '')} ({s.get('chunk_count', 0)})")
                    if c_del.button("🗑️", key=f"hf_del_{s['source']}", help=f"Remove {s['source']}"):
                        components["pipeline"].delete_source(s["source"])
                        st.rerun()

        mcp_tools = components["mcp_client"].list_tools()
        with st.expander(f"🔌 MCP Tools ({len(mcp_tools)} Active)", expanded=False):
            for tool in mcp_tools:
                first_line = tool.description.strip().splitlines()[0] if tool.description else ""
                st.markdown(f"- **`{tool.name}`**: {first_line}")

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
    use_web = st.toggle("Allow web search", value=False)

    if not is_read_only_demo() and st.button("🗑️ Reset Knowledge Base", use_container_width=True):
        if pipeline_ready:
            components["pipeline"].reset()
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
                if not pipeline_ready:
                    st.error("Pipeline not loaded. Check your GROQ_API_KEY secret.")
                else:
                    try:
                        from backend.agent.graph import build_rag_graph
                        from backend.agent.nodes import AgentDependencies
                        from backend.llm import build_citations
                        from backend.retrieval.session_pipeline import get_session_aware_retrieval

                        start = time.time()
                        if is_read_only_demo() and demo_session_manager.is_active(st.session_state.session_id):
                            scoped_retrieval = get_session_aware_retrieval(
                                components["retrieval"], st.session_state.session_id
                            )
                            graph = build_rag_graph(deps=AgentDependencies(retrieval_pipeline=scoped_retrieval))
                        else:
                            graph = components["graph"]
                        memory = components["memory"]
                        logger = components["logger"]

                        initial_state = {
                            "question": prompt,
                            "session_id": st.session_state.session_id,
                            "chat_history": memory.get_context_string(st.session_state.session_id),
                            "use_web_search": use_web,
                            "retrieval_mode": retrieval_mode,
                            "metadata_filter": None if source_type_filter == "All" else {"source_type": source_type_filter},
                            "route": "",
                            "route_reason": "",
                            "needs_hyde": True,
                            "rewritten_query": "",
                            "tried_queries": [],
                            "documents": [],
                            "citations": [],
                            "answer": "",
                            "rewrite_count": 0,
                            "generation_count": 0,
                            "needs_rewrite": False,
                            "is_grounded": True,
                            "unsupported_claims": [],
                            "nodes_visited": [],
                            "step_timings_ms": {},
                            "retrieval_timings_ms": {},
                            "discovered_tools": [],
                            "mcp_tool_calls": [],
                            "token_usage": {},
                        }

                        final_state = graph.invoke(
                            initial_state,
                            config={"configurable": {"thread_id": st.session_state.session_id}},
                        )

                        answer = final_state.get("answer", "No answer generated.")
                        docs = final_state.get("documents", [])
                        latency_ms = (time.time() - start) * 1000
                        raw_citations = final_state.get("citations") or build_citations(docs)
                        token_usage = final_state.get("token_usage") or {}
                        sources_used = list({c["source"] for c in raw_citations if c.get("source")})

                        memory.add_turn(st.session_state.session_id, prompt, answer)
                        logger.log_query(
                            question=prompt,
                            answer=answer,
                            route=final_state.get("route", "unknown"),
                            latency_ms=latency_ms,
                            num_docs=len(docs),
                            rewrite_count=final_state.get("rewrite_count", 0),
                            step_timings=final_state.get("step_timings_ms", {}),
                            prompt_tokens=int(token_usage.get("prompt_tokens", 0)),
                            completion_tokens=int(token_usage.get("completion_tokens", 0)),
                            total_tokens=int(token_usage.get("total_tokens", 0)),
                            estimated_cost_usd=float(token_usage.get("estimated_cost_usd", 0.0)),
                            sources_used=sources_used,
                        )

                        sources = [
                            {
                                "content": c["snippet"],
                                "source": c["source"],
                                "page": c.get("page"),
                                "sheet_name": c.get("sheet_name"),
                                "section": c.get("section"),
                                "score": float(c.get("score", 0.0)),
                            }
                            for c in raw_citations
                        ]
                        st.markdown(answer)

                        assistant_msg = {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "latency_ms": latency_ms,
                            "route": final_state.get("route", "vectorstore"),
                            "is_grounded": final_state.get("is_grounded", True),
                            "rewrite_count": final_state.get("rewrite_count", 0),
                            "nodes_visited": final_state.get("nodes_visited", []),
                            "step_timings_ms": final_state.get("step_timings_ms", {}),
                            "mcp_tool_calls": final_state.get("mcp_tool_calls", []),
                            "token_usage": token_usage,
                        }
                        render_assistant_details(assistant_msg)
                        st.session_state.messages.append(assistant_msg)
                    except Exception as e:
                        st.error(f"Error: {e}")

# ── Retrieval X-Ray, Benchmark & RAGAS Eval Tab ──────────────────────────────
with benchmark_tab:
    if not pipeline_ready:
        st.warning("Pipeline not loaded.")
    else:
        from backend.evaluation.ragas_eval import (
            DEFAULT_GOLDEN_DATASET_PATH,
            load_saved_eval_report,
            run_golden_evaluation,
        )
        from backend.evaluation.retrieval_benchmark import (
            DEFAULT_DATASET_PATH,
            load_saved_benchmark,
            run_retrieval_benchmark,
        )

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
                    res = components["retrieval"].retrieve(
                        query=xray_query, mode=mode, top_k=int(xray_k)
                    )
                    xray_results[mode] = {
                        "timings_ms": res.timings_ms,
                        "documents": [
                            {"content": d.page_content, "metadata": d.metadata}
                            for d in res.documents
                        ],
                    }
                render_retrieval_xray(xray_results)

        st.divider()
        st.subheader("2. 4-Strategy Golden Retrieval Benchmark")
        top_k_bench = st.number_input("Benchmark Top-K", min_value=1, max_value=10, value=5)
        if st.button("▶️ Run Retrieval Benchmark", type="primary"):
            if not DEFAULT_DATASET_PATH.exists():
                st.error(f"Dataset missing: {DEFAULT_DATASET_PATH}")
            else:
                with st.spinner("Running 4-strategy retrieval benchmark..."):
                    dataset = json.loads(DEFAULT_DATASET_PATH.read_text())
                    run_retrieval_benchmark(
                        dataset=dataset,
                        pipeline=components["retrieval"],
                        top_k=int(top_k_bench),
                    )
                    st.success("Benchmark completed!")

        bench_data = load_saved_benchmark()
        render_benchmark_summary(bench_data or {"strategies": []})

        st.divider()
        st.subheader("3. Golden Dataset RAGAS & LLM-as-a-Judge Evaluation")
        ec1, ec2, ec3 = st.columns([1, 1, 2])
        eval_samples = ec1.number_input("Samples to evaluate", min_value=1, max_value=12, value=3)
        include_ragas = ec2.checkbox("Include RAGAS metrics", value=True)
        if ec3.button("▶️ Run Golden Eval (RAGAS + Judge)"):
            if not DEFAULT_GOLDEN_DATASET_PATH.exists():
                st.error(f"Golden dataset missing: {DEFAULT_GOLDEN_DATASET_PATH}")
            else:
                with st.spinner("Evaluating golden dataset with LLM Judge & RAGAS..."):
                    run_golden_evaluation(
                        dataset_path=DEFAULT_GOLDEN_DATASET_PATH,
                        graph=components["graph"],
                        include_ragas=include_ragas,
                        max_samples=int(eval_samples),
                    )
                    st.success("Golden evaluation completed!")

        render_ragas_report(load_saved_eval_report() or {"samples": []})

# ── Observability & Cost Tab ──────────────────────────────────────────────────
with metrics_tab:
    st.subheader("System Observability, Step Latency & Token Cost")
    if st.button("🔄 Refresh metrics"):
        st.rerun()

    if not pipeline_ready:
        st.warning("Pipeline not loaded.")
    else:
        from backend.evaluation.tracing import get_tracing_status

        m = components["logger"].get_summary_metrics()
        lat_data = components["logger"].get_latency_history()
        render_metrics_dashboard(m, lat_data, get_tracing_status())
