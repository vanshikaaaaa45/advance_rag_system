import json

from langchain.schema import Document
from langchain_core.messages import AIMessage

from backend.agent.graph import build_rag_graph
from backend.agent.nodes import AgentDependencies
from backend.mcp_client import RAGMCPClient
from backend.mcp_server import build_mcp_server
from backend.retrieval.dense import DenseRetriever
from backend.retrieval.fusion import RRFFusion
from backend.retrieval.pipeline import RetrievalPipeline
from backend.retrieval.sparse import SparseRetriever
from tests.test_agentic_phase3 import ScriptedChatModel, _make_base_state
from tests.test_retrieval_phase2 import InMemoryRetrievalStore


class MCPTestableStore(InMemoryRetrievalStore):
    def list_sources(self):
        counts = {}
        for doc in self._docs:
            src = doc.metadata.get("source", "unknown")
            counts.setdefault(src, {"source": src, "source_type": doc.metadata.get("source_type", "txt"), "chunk_count": 0})
            counts[src]["chunk_count"] += 1
        return list(counts.values())


def _sample_mcp_store() -> MCPTestableStore:
    docs = [
        Document(
            page_content="ERR_GW_504 triggers circuit-breaker failover to Groq llama-3.3-70b-versatile.",
            metadata={"chunk_id": "c1", "source": "runbook.txt", "source_type": "txt", "section": "Timeouts"},
        ),
        Document(
            page_content="RRF merges dense and sparse rankings using 1/(60+rank).",
            metadata={"chunk_id": "c2", "source": "rag.md", "source_type": "txt", "page": 2},
        ),
        Document(
            page_content="Docker Compose runs FastAPI and Streamlit containers together.",
            metadata={"chunk_id": "c3", "source": "deploy.md", "source_type": "txt", "page": 1},
        ),
        Document(
            page_content="Quarterly finance budget summary for Q4 operations.",
            metadata={"chunk_id": "c4", "source": "finance.xlsx", "source_type": "excel", "sheet_name": "Q4"},
        ),
    ]
    return MCPTestableStore(docs)


def test_mcp_server_and_client_in_process_tools():
    store = _sample_mcp_store()
    pipeline = RetrievalPipeline(
        dense=DenseRetriever(store=store),
        sparse=SparseRetriever(store=store),
        fusion=RRFFusion(k=60),
    )
    server = build_mcp_server(store=store, retrieval_pipeline=pipeline)
    client = RAGMCPClient(in_process_server=server)

    tools = client.list_tools()
    tool_names = {t.name for t in tools}
    assert {"search_documents", "list_sources", "get_document_chunks", "get_rag_metrics"} <= tool_names

    sources_res = client.call_tool("list_sources")
    assert sources_res["count"] == 4

    chunks_res = client.call_tool("get_document_chunks", {"source_name": "runbook.txt", "limit": 5})
    assert chunks_res["count"] == 1
    assert "ERR_GW_504" in chunks_res["chunks"][0]["content"]

    search_res = client.call_tool("search_documents", {"query": "ERR_GW_504", "mode": "sparse", "top_k": 2})
    assert search_res["count"] == 1
    assert search_res["documents"][0]["metadata"]["source"] == "runbook.txt"

    metrics_res = client.call_tool("get_rag_metrics")
    assert "total_queries" in metrics_res


def test_mcp_stdio_transport_tool_discovery():
    # Spawns `python -m backend.mcp_server` over real stdio JSON-RPC
    client = RAGMCPClient()
    tools = client.list_tools()
    tool_names = {t.name for t in tools}
    assert {"search_documents", "list_sources", "get_document_chunks", "get_rag_metrics"} <= tool_names


def test_langgraph_discovers_and_invokes_mcp_tools():
    store = _sample_mcp_store()
    pipeline = RetrievalPipeline(
        dense=DenseRetriever(store=store),
        sparse=SparseRetriever(store=store),
        fusion=RRFFusion(k=60),
    )
    server = build_mcp_server(store=store, retrieval_pipeline=pipeline)
    mcp_client = RAGMCPClient(in_process_server=server)

    fake_llm = ScriptedChatModel(
        messages=iter([
            AIMessage(content=json.dumps({"route": "vectorstore", "needs_hyde": True, "reason": "Doc lookup"})),
            AIMessage(content=json.dumps({"grades": [{"chunk_index": 0, "relevant": True, "reason": "Match"}]})),
            AIMessage(content="ERR_GW_504 triggers circuit-breaker failover [Source 1]."),
            AIMessage(content=json.dumps({"is_grounded": True, "unsupported_claims": [], "reason": "Grounded"})),
        ]),
        observed_prompts=[],
    )

    graph = build_rag_graph(
        deps=AgentDependencies(mcp_client=mcp_client, llm_factory=lambda fast: fake_llm)
    )
    state = _make_base_state("What does ERR_GW_504 trigger?")
    state["retrieval_mode"] = "sparse"
    out = graph.invoke(state, config={"configurable": {"thread_id": "t-mcp"}})

    assert "search_documents" in out["discovered_tools"]
    assert len(out["mcp_tool_calls"]) == 1
    assert out["mcp_tool_calls"][0]["tool"] == "search_documents"
    assert out["citations"][0]["source"] == "runbook.txt"

