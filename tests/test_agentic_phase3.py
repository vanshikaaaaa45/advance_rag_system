import json
from typing import Any

from fastapi.testclient import TestClient
from langchain.schema import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from backend.api import routes
from backend.api.main import app
from backend.agent.graph import build_rag_graph
from backend.agent.memory import memory
from backend.agent.nodes import AgentDependencies
from backend.llm import format_context
from backend.retrieval.dense import DenseRetriever
from backend.retrieval.fusion import RRFFusion
from backend.retrieval.pipeline import RetrievalPipeline
from backend.retrieval.sparse import SparseRetriever
from tests.test_retrieval_phase2 import InMemoryRetrievalStore


class ScriptedChatModel(GenericFakeChatModel):
    """Fake chat model that accepts Runnable binding without external API calls."""

    observed_prompts: list[str] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        joined = "\n".join(str(m.content) for m in messages)
        self.observed_prompts.append(joined)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _make_base_state(question: str, session_id: str = "s1", chat_history: str = "") -> dict:
    return {
        "question": question,
        "session_id": session_id,
        "chat_history": chat_history,
        "use_web_search": False,
        "retrieval_mode": "sparse",
        "metadata_filter": None,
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
    }


def _fake_pipeline() -> RetrievalPipeline:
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
    store = InMemoryRetrievalStore(docs)
    return RetrievalPipeline(
        dense=DenseRetriever(store=store),
        sparse=SparseRetriever(store=store),
        fusion=RRFFusion(k=60),
    )


def test_direct_route_skips_retrieval():
    fake_llm = ScriptedChatModel(
        messages=iter([
            AIMessage(content=json.dumps({"route": "direct", "needs_hyde": False, "reason": "Arithmetic"})),
            AIMessage(content="2 + 2 equals 4."),
        ]),
        observed_prompts=[],
    )
    graph = build_rag_graph(
        deps=AgentDependencies(retrieval_pipeline=_fake_pipeline(), llm_factory=lambda fast: fake_llm)
    )
    out = graph.invoke(_make_base_state("What is 2+2?"), config={"configurable": {"thread_id": "t-direct"}})

    assert out["route"] == "direct"
    assert out["answer"] == "2 + 2 equals 4."
    assert out["nodes_visited"] == ["discover_tools", "route_query", "direct_answer"]


def test_exact_code_skips_initial_hyde_and_returns_citations():
    fake_llm = ScriptedChatModel(
        messages=iter([
            # 1. Router
            AIMessage(content=json.dumps({"route": "vectorstore", "needs_hyde": True, "reason": "Technical"})),
            # 2. Batch grader marks chunk 0 relevant
            AIMessage(content=json.dumps({"grades": [{"chunk_index": 0, "relevant": True, "reason": "Exact match"}]})),
            # 3. Generate
            AIMessage(content="ERR_GW_504 triggers circuit-breaker failover to Groq [Source 1]."),
            # 4. Grounding check
            AIMessage(content=json.dumps({"is_grounded": True, "unsupported_claims": [], "reason": "Supported"})),
        ]),
        observed_prompts=[],
    )
    graph = build_rag_graph(
        deps=AgentDependencies(retrieval_pipeline=_fake_pipeline(), llm_factory=lambda fast: fake_llm)
    )
    out = graph.invoke(
        _make_base_state("What does ERR_GW_504 trigger?"),
        config={"configurable": {"thread_id": "t-code"}},
    )

    assert out["route"] == "vectorstore"
    assert out["needs_hyde"] is False
    assert "rewrite_query" not in out["nodes_visited"]
    assert out["nodes_visited"] == [
        "discover_tools",
        "route_query",
        "retrieve",
        "grade_documents",
        "generate",
        "grade_answer",
    ]
    assert len(out["citations"]) == 1
    assert out["citations"][0]["source"] == "runbook.txt"
    assert out["citations"][0]["section"] == "Timeouts"


def test_bounded_rewrite_and_grounding_retries():
    # Simulates 0 relevant docs on first pass -> bounded 2 rewrites -> generate -> ungrounded -> 1 retry
    fake_llm = ScriptedChatModel(
        messages=iter([
            AIMessage(content=json.dumps({"route": "vectorstore", "needs_hyde": True, "reason": "Doc query"})),
            AIMessage(content="Hypothetical excerpt one about RRF."),
            AIMessage(content=json.dumps({"grades": [{"chunk_index": 0, "relevant": False, "reason": "Weak"}]})),
            AIMessage(content="Hypothetical excerpt two about RRF fusion."),
            AIMessage(content=json.dumps({"grades": [{"chunk_index": 0, "relevant": True, "reason": "Relevant"}]})),
            AIMessage(content="Draft with extra unverified claim [Source 1]."),
            AIMessage(content=json.dumps({"is_grounded": False, "unsupported_claims": ["extra"], "reason": "Not in doc"})),
            AIMessage(content="RRF merges dense and sparse rankings using 1/(60+rank) [Source 1]."),
        ]),
        observed_prompts=[],
    )
    graph = build_rag_graph(
        deps=AgentDependencies(retrieval_pipeline=_fake_pipeline(), llm_factory=lambda fast: fake_llm)
    )
    out = graph.invoke(
        _make_base_state("Explain RRF fusion"),
        config={"configurable": {"thread_id": "t-retry"}},
    )

    assert out["rewrite_count"] == 2
    assert out["generation_count"] == 2
    assert "1/(60+rank)" in out["answer"]


def test_format_context_respects_character_budget():
    docs = [
        Document(page_content="A" * 400, metadata={"source": "doc1.pdf", "page": 1}),
        Document(page_content="B" * 400, metadata={"source": "doc2.pdf", "page": 2}),
    ]
    context_str, citations = format_context(docs, max_chars=500)
    assert len(citations) == 1
    assert "[Source 1] doc1.pdf (page 1)" in context_str
    assert "doc2.pdf" not in context_str


def test_query_endpoint_injects_conversation_memory(monkeypatch):
    memory.clear("mem-session")
    prompts_seen: list[str] = []

    class MemoryCheckingFakeLLM(GenericFakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
            prompts_seen.append("\n".join(str(m.content) for m in messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    fake_llm = MemoryCheckingFakeLLM(
        messages=iter([
            # Turn 1
            AIMessage(content=json.dumps({"route": "direct", "needs_hyde": False, "reason": "Chat"})),
            AIMessage(content="First answer about RRF."),
            # Turn 2
            AIMessage(content=json.dumps({"route": "direct", "needs_hyde": False, "reason": "Follow-up"})),
            AIMessage(content="Second answer referencing RRF."),
        ])
    )
    graph = build_rag_graph(
        deps=AgentDependencies(retrieval_pipeline=_fake_pipeline(), llm_factory=lambda fast: fake_llm)
    )
    monkeypatch.setattr(routes, "get_graph", lambda: graph)

    client = TestClient(app)
    r1 = client.post("/api/v1/query", json={"question": "What is RRF?", "session_id": "mem-session"})
    assert r1.status_code == 200

    r2 = client.post("/api/v1/query", json={"question": "Why does it help?", "session_id": "mem-session"})
    assert r2.status_code == 200
    assert any("First answer about RRF." in p for p in prompts_seen[2:])
