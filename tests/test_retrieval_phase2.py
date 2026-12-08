import json
from pathlib import Path

from fastapi.testclient import TestClient
from langchain.schema import Document

from backend.api import routes
from backend.api.main import app
from backend.evaluation.retrieval_benchmark import run_retrieval_benchmark, score_retrieval_case
from backend.retrieval.fusion import RRFFusion
from backend.retrieval.pipeline import RetrievalPipeline
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.sparse import SparseRetriever, tokenize


class InMemoryRetrievalStore:
    """Lightweight deterministic store for unit-testing dense/sparse/filtering without mutating chroma_db."""

    def __init__(self, docs: list[Document]):
        self._docs = docs

    @staticmethod
    def _matches_filter(doc: Document, metadata_filter: dict | None) -> bool:
        if not metadata_filter:
            return True
        return all(doc.metadata.get(k) == v for k, v in metadata_filter.items())

    def get_all_documents(self, metadata_filter: dict | None = None) -> list[Document]:
        return [
            Document(page_content=d.page_content, metadata=dict(d.metadata))
            for d in self._docs
            if self._matches_filter(d, metadata_filter)
        ]

    def similarity_search(
        self,
        query: str,
        k: int = 10,
        metadata_filter: dict | None = None,
    ) -> list[Document]:
        # Deterministic keyword-overlap proxy when testing dense interface in isolation
        query_tokens = set(tokenize(query))
        candidates = self.get_all_documents(metadata_filter=metadata_filter)
        scored = []
        for doc in candidates:
            doc_tokens = set(tokenize(doc.page_content))
            overlap = len(query_tokens & doc_tokens)
            scored.append((doc, overlap))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "similarity_score": round(score / max(len(query_tokens), 1), 4), "rank": i + 1},
            )
            for i, (doc, score) in enumerate(scored[:k])
        ]


def _sample_docs() -> list[Document]:
    return [
        Document(
            page_content="Circuit breaker activates on ERR_GW_504 and fails over to Groq llama-3.3-70b-versatile.",
            metadata={"chunk_id": "c1", "source": "incident_runbook.txt", "source_type": "txt"},
        ),
        Document(
            page_content="Dense retrieval uses 384-dimensional embeddings for conceptual similarity search.",
            metadata={"chunk_id": "c2", "source": "rag_architecture.md", "source_type": "txt"},
        ),
        Document(
            page_content="BM25Okapi catches exact identifiers like ERR_QDRANT_409 and RRF_K=60.",
            metadata={"chunk_id": "c3", "source": "rag_architecture.md", "source_type": "txt"},
        ),
        Document(
            page_content="RRF keeps top-15 candidates before cross-encoder reranking narrows down to top-5.",
            metadata={"chunk_id": "c4", "source": "rag_architecture.md", "source_type": "txt"},
        ),
        Document(
            page_content="Quarterly sales report for EMEA region.",
            metadata={"chunk_id": "c5", "source": "sales.xlsx", "source_type": "excel"},
        ),
    ]


def test_sparse_tokenizer_handles_punctuation_and_codes():
    tokens = tokenize("What triggers ERR_GW_504? Check RRF_K=60!")
    assert "err_gw_504" in tokens
    assert "rrf_k" in tokens
    assert "60" in tokens


def test_sparse_retriever_respects_metadata_filter():
    store = InMemoryRetrievalStore(_sample_docs())
    sparse = SparseRetriever(store=store)

    unfiltered = sparse.retrieve("ERR_QDRANT_409", k=5)
    assert len(unfiltered) == 1
    assert unfiltered[0].metadata["chunk_id"] == "c3"

    filtered_out = sparse.retrieve("ERR_QDRANT_409", k=5, metadata_filter={"source_type": "excel"})
    assert filtered_out == []


def test_rrf_fusion_math_and_top_k_window():
    docs = _sample_docs()
    dense_list = [docs[0], docs[1], docs[2]]  # c1 rank1, c2 rank2, c3 rank3
    sparse_list = [docs[2], docs[0]]          # c3 rank1, c1 rank2

    fusion = RRFFusion(k=60)
    fused = fusion.fuse(dense_list, sparse_list, top_k=15)

    assert fused[0].metadata["chunk_id"] == "c1"
    assert fused[0].metadata["found_by"] == "both"
    expected_c1 = round(1 / 61 + 1 / 62, 6)
    assert fused[0].metadata["rrf_score"] == expected_c1
    assert fused[1].metadata["chunk_id"] == "c3"
    assert fused[2].metadata["chunk_id"] == "c2"
    assert fused[2].metadata["found_by"] == "dense"


def test_cross_encoder_reranker_real_model_ordering():
    reranker = CrossEncoderReranker()
    candidates = [
        Document(page_content="Bananas and apples are healthy fruits.", metadata={"chunk_id": "noise"}),
        Document(
            page_content="Reciprocal Rank Fusion combines dense vector search and BM25 rankings using 1/(k+rank).",
            metadata={"chunk_id": "target"},
        ),
    ]

    reranked = reranker.rerank("How does Reciprocal Rank Fusion combine rankings?", candidates, top_k=2)
    assert reranked[0].metadata["chunk_id"] == "target"
    assert reranked[0].metadata["rerank_score"] > reranked[1].metadata["rerank_score"]


def test_retrieval_pipeline_all_modes_and_benchmark(tmp_path: Path):
    from backend.retrieval.dense import DenseRetriever

    store = InMemoryRetrievalStore(_sample_docs())
    pipeline = RetrievalPipeline(
        dense=DenseRetriever(store=store),
        sparse=SparseRetriever(store=store),
        fusion=RRFFusion(k=60),
        reranker=CrossEncoderReranker(),
    )

    dataset = json.loads(Path("data/retrieval_eval_sample.json").read_text())[:4]
    out_file = tmp_path / "bench.json"

    report = run_retrieval_benchmark(
        dataset=dataset,
        pipeline=pipeline,
        top_k=3,
        output_path=out_file,
    )

    assert out_file.exists()
    assert len(report["strategies"]) == 4
    modes = [s["mode"] for s in report["strategies"]]
    assert modes == ["dense", "sparse", "hybrid", "hybrid_rerank"]
    for strat in report["strategies"]:
        assert 0.0 <= strat["hit_rate_at_k"] <= 1.0
        assert strat["avg_latency_ms"] >= 0.0


def test_score_retrieval_case_metrics():
    docs = _sample_docs()
    scores = score_retrieval_case(
        docs=[docs[1], docs[0]],
        expected_source="incident_runbook.txt",
        expected_terms=["ERR_GW_504", "Circuit breaker"],
    )
    assert scores["hit"] == 1.0
    assert scores["mrr"] == 0.5
    assert scores["term_recall"] == 1.0


def test_retrieve_endpoint_with_monkeypatched_pipeline(monkeypatch):
    from backend.retrieval.dense import DenseRetriever

    store = InMemoryRetrievalStore(_sample_docs())
    pipeline = RetrievalPipeline(
        dense=DenseRetriever(store=store),
        sparse=SparseRetriever(store=store),
        fusion=RRFFusion(k=60),
    )
    monkeypatch.setattr(routes, "get_retrieval_pipeline", lambda: pipeline)

    client = TestClient(app)
    res = client.post(
        "/api/v1/retrieve",
        json={"question": "ERR_GW_504", "mode": "sparse", "top_k": 2, "source_type": "txt"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "sparse"
    assert body["count"] == 1
    assert "ERR_GW_504" in body["documents"][0]["content"]
