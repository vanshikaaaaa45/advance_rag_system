import time
from pathlib import Path

from langchain.schema import Document
from rank_bm25 import BM25Okapi

from backend.agent.memory import ConversationMemory
from backend.agent.nodes import AgentDependencies, create_nodes
from backend.evaluation.tracing import get_tracing_status
from backend.retrieval.sparse import PersistedBM25Index, SparseRetriever, tokenize


def test_bm25_persistence_and_incremental_add_delete(tmp_path: Path):
    idx_path = tmp_path / "bm25_test.pkl"
    index = PersistedBM25Index(index_path=idx_path)

    docs = [
        Document(
            page_content="ChromaDB supports cosine distance and HNSW indexing.",
            metadata={"source": "doc_a.md", "chunk_id": "a1"},
        ),
        Document(
            page_content="BM25Okapi matches exact error codes like ERR_GW_504.",
            metadata={"source": "doc_b.md", "chunk_id": "b1"},
        ),
    ]
    index.add_documents(docs)
    assert idx_path.exists()
    assert index.count() == 2

    # Reload from disk in a fresh instance
    reloaded = PersistedBM25Index(index_path=idx_path)
    assert reloaded.count() == 2
    hits = reloaded.search("ERR_GW_504", k=5)
    assert len(hits) == 1
    assert hits[0].metadata["source"] == "doc_b.md"

    # Incremental delete by source
    removed = reloaded.delete_by_source("doc_b.md")
    assert removed == 1
    assert reloaded.count() == 1
    assert reloaded.search("ERR_GW_504", k=5) == []

    # Reload again to verify deletion persisted
    reloaded2 = PersistedBM25Index(index_path=idx_path)
    assert reloaded2.count() == 1


def test_bm25_50k_chunks_latency_comparison(tmp_path: Path):
    """Benchmark persisted incremental BM25 vs rebuilding BM25Okapi over 50k chunks."""
    num_chunks = 50_000
    chunks = [
        Document(
            page_content=(
                f"Document chunk {i} covering distributed systems latency metric_{i % 250} "
                f"and service status code HTTP_{400 + (i % 20)}."
            ),
            metadata={"source": f"src_{i % 50}.txt", "chunk_id": f"c_{i}"},
        )
        for i in range(num_chunks)
    ]
    chunks[12345] = Document(
        page_content="Special target ERR_UNIQUE_99999 triggers circuit breaker failover.",
        metadata={"source": "target.txt", "chunk_id": "c_12345"},
    )

    # 1. Old approach: rebuild BM25Okapi from all 50k chunks on query
    t0 = time.perf_counter()
    tokenized_corpus = [tokenize(d.page_content) for d in chunks]
    bm25_old = BM25Okapi(tokenized_corpus)
    _scores = bm25_old.get_scores(tokenize("ERR_UNIQUE_99999"))
    rebuild_ms = (time.perf_counter() - t0) * 1000

    # 2. New approach: build/persist once, then query persisted inverted index
    idx_path = tmp_path / "bm25_50k.pkl"
    index = PersistedBM25Index(index_path=idx_path)
    index.add_documents(chunks, persist=True)

    t1 = time.perf_counter()
    results = index.search("ERR_UNIQUE_99999", k=5)
    incremental_ms = (time.perf_counter() - t1) * 1000

    print(
        f"\n[BM25 50k Benchmark] rebuild_per_query={rebuild_ms:.2f}ms | "
        f"persisted_incremental_query={incremental_ms:.2f}ms | "
        f"speedup={rebuild_ms / max(incremental_ms, 0.01):.1f}x"
    )

    assert results and results[0].metadata["chunk_id"] == "c_12345"
    assert incremental_ms < rebuild_ms * 0.25


def test_conversation_memory_ttl_and_max_sessions():
    mem = ConversationMemory(ttl_seconds=1, max_sessions=2)
    mem.add_turn("s1", "q1", "a1")
    mem.add_turn("s2", "q2", "a2")
    mem.add_turn("s3", "q3", "a3")

    sessions = mem.get_all_sessions()
    assert len(sessions) == 2
    assert "s1" not in sessions
    assert set(sessions) == {"s2", "s3"}

    time.sleep(1.05)
    assert mem.get_history("s2") == []
    assert mem.get_all_sessions() == []


def test_web_search_disabled_by_default_and_single_tracing(monkeypatch):
    monkeypatch.delenv("WEB_SEARCH_PROVIDER", raising=False)
    nodes = create_nodes(AgentDependencies())
    out = nodes["web_search"]({"question": "Hi", "chat_history": ""})
    # Falls back to direct_answer when disabled (or handles error cleanly without DuckDuckGo)
    assert "direct_answer" in out.get("nodes_visited", [])

    status = get_tracing_status()
    assert "langsmith_enabled" in status
    assert "langfuse_enabled" not in status
