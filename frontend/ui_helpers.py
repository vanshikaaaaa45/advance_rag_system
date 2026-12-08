"""
frontend/ui_helpers.py — Shared visual components for Streamlit app.py and app_hf.py.
"""

import pandas as pd
import streamlit as st


def render_assistant_details(msg: dict) -> None:
    """Render grounded source citations and the LangGraph + MCP execution trace."""
    sources = msg.get("sources") or []
    if sources:
        with st.expander(f"📎 {len(sources)} Cited Sources", expanded=False):
            for i, src in enumerate(sources):
                loc = ""
                if src.get("page") is not None:
                    loc = f" · page {src['page']}"
                elif src.get("sheet_name"):
                    loc = f" · sheet {src['sheet_name']}"
                elif src.get("section"):
                    loc = f" · {src['section']}"
                st.markdown(f"**[Source {i + 1}]** `{src['source']}`{loc}")
                st.markdown(f"> {src['content'][:300]}...")
                st.caption(f"Relevance score: {float(src.get('score', 0.0)):.3f}")

    nodes = msg.get("nodes_visited") or []
    timings = msg.get("step_timings_ms") or {}
    mcp_calls = msg.get("mcp_tool_calls") or []
    usage = msg.get("token_usage") or {}

    if nodes or mcp_calls or usage:
        with st.expander("🧠 Agent Execution Trace, MCP Calls & Cost", expanded=False):
            if nodes:
                st.markdown("**LangGraph Path:** `" + " → ".join(nodes) + "`")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Route", msg.get("route", "vectorstore"))
            c2.metric("Grounded", str(msg.get("is_grounded", True)))
            c3.metric("Rewrites", msg.get("rewrite_count", 0))
            c4.metric("Tokens", usage.get("total_tokens", 0))

            if timings:
                df_steps = pd.DataFrame(
                    [{"Node": k, "Latency (ms)": v} for k, v in timings.items()]
                )
                st.dataframe(df_steps, use_container_width=True, hide_index=True)

            if mcp_calls:
                st.markdown("**MCP Tool Invocations:**")
                st.json(mcp_calls)

    latency = msg.get("latency_ms")
    if latency is not None:
        route = msg.get("route", "vectorstore")
        grounded = msg.get("is_grounded", True)
        tokens = usage.get("total_tokens", 0)
        st.caption(
            f"⚡ {float(latency):.0f}ms · route: `{route}` · grounded: `{grounded}` · tokens: `{tokens}`"
        )


def render_retrieval_xray(results_by_mode: dict[str, dict]) -> None:
    """Display Dense vs BM25 vs Hybrid+Rerank side by side in 3 columns."""
    cols = st.columns(3)
    labels = [
        ("dense", "1. Dense Only (Semantic)"),
        ("sparse", "2. BM25 Only (Exact Keywords)"),
        ("hybrid_rerank", "3. Hybrid RRF + Cross-Encoder"),
    ]
    for col, (mode, title) in zip(cols, labels):
        with col:
            payload = results_by_mode.get(mode, {})
            docs = payload.get("documents", [])
            total_ms = (payload.get("timings_ms") or {}).get("total_ms", 0)
            st.markdown(f"**{title}**")
            st.caption(f"Latency: `{total_ms} ms` · Results: `{len(docs)}`")
            if not docs:
                st.info("No matching chunks.")
            for idx, doc in enumerate(docs, start=1):
                meta = doc.get("metadata", {})
                score = (
                    meta.get("rerank_score")
                    or meta.get("rrf_score")
                    or meta.get("bm25_score")
                    or meta.get("similarity_score")
                    or 0.0
                )
                st.markdown(f"`#{idx}` **{meta.get('source', 'unknown')}** (`{score}`)")
                st.caption(doc.get("content", "")[:180] + "...")


def render_benchmark_summary(bench_data: dict) -> None:
    """Display 4-strategy retrieval benchmark KPI deltas, table, and chart."""
    strategies = bench_data.get("strategies", [])
    if not strategies:
        st.info("No benchmark results yet. Ingest documents and click 'Run Retrieval Benchmark'.")
        return

    best_mrr = max(strategies, key=lambda s: s["mrr_at_k"])
    fastest = min(strategies, key=lambda s: s["avg_latency_ms"])
    rerank = next((s for s in strategies if s["mode"] == "hybrid_rerank"), None)

    k1, k2, k3 = st.columns(3)
    k1.metric("Best MRR@K", f"{best_mrr['mrr_at_k']:.4f}", delta=best_mrr["mode"])
    k2.metric("Fastest Mode", f"{fastest['avg_latency_ms']:.2f} ms", delta=fastest["mode"])
    if rerank:
        k3.metric("Hybrid+Rerank HitRate", f"{rerank['hit_rate_at_k']:.2%}", delta=f"{rerank['avg_latency_ms']:.1f} ms")

    df_bench = pd.DataFrame(strategies)
    st.dataframe(df_bench, use_container_width=True, hide_index=True)
    st.bar_chart(df_bench.set_index("mode")[["hit_rate_at_k", "mrr_at_k", "term_recall_at_k"]])


def render_ragas_report(report: dict) -> None:
    """Display Golden Dataset RAGAS + LLM-as-a-Judge scorecard."""
    samples = report.get("samples", [])
    if not samples:
        st.info("No golden evaluation run yet. Click 'Run Golden Eval (RAGAS + Judge)' above.")
        return

    ragas = report.get("ragas_scores") or {}
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("LLM Judge Score", f"{report.get('avg_judge_score', 0.0):.2f}")
    c2.metric("Judge Pass Rate", f"{report.get('judge_pass_rate', 0.0):.0%}")
    c3.metric("Faithfulness", f"{ragas.get('faithfulness', 0.0):.2f}")
    c4.metric("Answer Relevancy", f"{ragas.get('answer_relevancy', 0.0):.2f}")
    c5.metric("Context Recall", f"{ragas.get('context_recall', 0.0):.2f}")

    df_samples = pd.DataFrame(samples)
    st.dataframe(df_samples, use_container_width=True, hide_index=True)


def render_metrics_dashboard(m: dict, lat_data: list[dict], tracing_info: dict | None = None) -> None:
    """Render full observability, token/cost, step-latency, and route analytics."""
    total = m.get("total_queries", 0)
    if tracing_info:
        ls = "Active" if tracing_info.get("langsmith_enabled") else "Off"
        lf = "Active" if tracing_info.get("langfuse_enabled") else "Off"
        st.caption(
            f"Observability Hooks — LangSmith: `{ls}` (`{tracing_info.get('langsmith_project', 'advanced-rag')}`) · Langfuse: `{lf}`"
        )

    if total == 0:
        st.info("No queries logged yet. Ask some questions in the Chat tab first!")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Queries", total)
    col2.metric("Avg Latency", f"{m['avg_latency_ms']:.0f}ms")
    col3.metric("P99 Latency", f"{m['p99_latency_ms']:.0f}ms")
    col4.metric("Rewrite Rate", f"{m['rewrite_rate'] * 100:.0f}%")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Total Tokens", m.get("total_tokens", 0))
    col6.metric("Est. Cost (USD)", f"${m.get('total_estimated_cost_usd', 0.0):.4f}")
    col7.metric("Avg Faithfulness", f"{m.get('avg_faithfulness', 0.0):.2f}")
    col8.metric("Avg Relevancy", f"{m.get('avg_answer_relevancy', 0.0):.2f}")

    top_sources = m.get("top_sources", [])
    if top_sources:
        st.caption(f"Top cited sources: {', '.join(top_sources)}")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Route Distribution")
        for route, count in m.get("route_distribution", {}).items():
            pct = count / total * 100
            st.markdown(f"**{route}** — {count} queries ({pct:.0f}%)")
            st.progress(pct / 100)

    with right:
        st.subheader("Avg Step Latency (Per LangGraph Node)")
        step_avgs = m.get("avg_step_timings_ms") or {}
        if step_avgs:
            df_step_avg = pd.DataFrame(
                [{"Node": k, "Avg (ms)": v} for k, v in step_avgs.items()]
            ).set_index("Node")
            st.bar_chart(df_step_avg)
        else:
            st.markdown(f"**Min:** {m['min_latency_ms']:.0f}ms · **P50:** {m['p50_latency_ms']:.0f}ms · **Max:** {m['max_latency_ms']:.0f}ms")

    st.divider()
    st.subheader("Latency Over Time")
    if lat_data:
        df = pd.DataFrame(lat_data)
        st.line_chart(df.set_index("index")["latency_ms"])

    st.divider()
    st.subheader("Recent Queries")
    recent = m.get("recent_queries", [])
    if recent:
        df_recent = pd.DataFrame(
            [
                {
                    "Question": q["question"][:60],
                    "Route": q["route"],
                    "Tokens": q.get("total_tokens", 0),
                    "Latency (ms)": q["latency_ms"],
                }
                for q in reversed(recent)
            ]
        )
        st.dataframe(df_recent, use_container_width=True, hide_index=True)

