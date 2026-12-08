"""
agent/graph.py — Stateful LangGraph workflow for Agentic RAG.
"""

import os
from typing import Optional, TypedDict

from langchain.schema import Document
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from loguru import logger

from backend.agent.nodes import AgentDependencies, create_nodes
from backend.config import MAX_GENERATION_ATTEMPTS, MAX_REWRITE_ATTEMPTS
from backend.mcp_client import RAGMCPClient
from backend.mcp_server import build_mcp_server


class RAGState(TypedDict, total=False):
    question: str
    session_id: str
    chat_history: str
    use_web_search: bool
    retrieval_mode: str
    metadata_filter: Optional[dict]
    route: str
    route_reason: str
    needs_hyde: bool
    rewritten_query: str
    tried_queries: list[str]
    documents: list[Document]
    citations: list[dict]
    answer: str
    rewrite_count: int
    generation_count: int
    needs_rewrite: bool
    is_grounded: bool
    unsupported_claims: list[str]
    nodes_visited: list[str]
    step_timings_ms: dict[str, float]
    retrieval_timings_ms: dict[str, float]
    discovered_tools: list[str]
    mcp_tool_calls: list[dict]
    token_usage: dict


def decide_after_routing(state: RAGState) -> str:
    route = state.get("route", "vectorstore")
    needs_hyde = state.get("needs_hyde", True)
    logger.info(f"Edge: route={route}, needs_hyde={needs_hyde}")

    if route == "direct":
        return "direct_answer"
    if route == "websearch":
        return "web_search"
    return "rewrite_query" if needs_hyde else "retrieve"


def decide_after_grading(state: RAGState) -> str:
    needs_rewrite = state.get("needs_rewrite", False)
    rewrite_count = state.get("rewrite_count", 0)

    if needs_rewrite and rewrite_count < MAX_REWRITE_ATTEMPTS:
        logger.info(
            f"Edge: needs_rewrite=True, attempt {rewrite_count}/{MAX_REWRITE_ATTEMPTS} → rewrite_query"
        )
        return "rewrite_query"

    logger.info("Edge: proceeding to generate")
    return "generate"


def decide_after_answer_grading(state: RAGState) -> str:
    is_grounded = state.get("is_grounded", True)
    generation_count = state.get("generation_count", 0)

    if not is_grounded and generation_count < MAX_GENERATION_ATTEMPTS:
        logger.info(
            f"Edge: hallucination detected, retrying generate ({generation_count}/{MAX_GENERATION_ATTEMPTS})"
        )
        return "generate"

    logger.info("Edge: answer verified → END")
    return END


def build_rag_graph(
    deps: Optional[AgentDependencies] = None,
    checkpointer=None,
):
    """Construct and compile the stateful LangGraph RAG workflow."""
    nodes = create_nodes(deps)
    graph = StateGraph(RAGState)

    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.set_entry_point("discover_tools")
    graph.add_edge("discover_tools", "route_query")

    graph.add_conditional_edges(
        "route_query",
        decide_after_routing,
        {
            "rewrite_query": "rewrite_query",
            "retrieve": "retrieve",
            "direct_answer": "direct_answer",
            "web_search": "web_search",
        },
    )

    graph.add_edge("direct_answer", END)
    graph.add_edge("web_search", END)
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("retrieve", "grade_documents")

    graph.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "rewrite_query": "rewrite_query",
            "generate": "generate",
        },
    )

    graph.add_edge("generate", "grade_answer")

    graph.add_conditional_edges(
        "grade_answer",
        decide_after_answer_grading,
        {
            "generate": "generate",
            END: END,
        },
    )

    compiled = graph.compile(checkpointer=checkpointer or MemorySaver())
    logger.info("Stateful RAG agent graph compiled successfully")
    return compiled


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        mcp_client = None
        if os.getenv("USE_MCP_TOOLS", "1") == "1":
            # Use in-process FastMCP by default so warm EmbeddingStore & Reranker are shared;
            # set MCP_TRANSPORT=stdio to force subprocess stdio transport.
            if os.getenv("MCP_TRANSPORT", "in_process") == "stdio":
                mcp_client = RAGMCPClient()
            else:
                mcp_client = RAGMCPClient(in_process_server=build_mcp_server())
        _graph = build_rag_graph(deps=AgentDependencies(mcp_client=mcp_client))
    return _graph
