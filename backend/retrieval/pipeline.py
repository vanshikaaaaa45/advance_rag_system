"""
retrieval/pipeline.py — Unified configurable retrieval pipeline.

Supports 4 retrieval modes so both production queries and A/B benchmarks
share the exact same execution path:
- "dense": Vector similarity search only
- "sparse": BM25 keyword search only
- "hybrid": Dense + BM25 + RRF fusion
- "hybrid_rerank": Dense + BM25 + RRF fusion + Cross-Encoder reranking
"""

from dataclasses import dataclass, field
import time
from typing import Literal, Optional

from langchain.schema import Document

from backend.config import TOP_K_DENSE, TOP_K_FUSION, TOP_K_RERANK, TOP_K_SPARSE
from backend.retrieval.dense import DenseRetriever
from backend.retrieval.fusion import RRFFusion
from backend.retrieval.index_lock import get_index_lock, get_index_version
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.sparse import SparseRetriever

RetrievalMode = Literal["dense", "sparse", "hybrid", "hybrid_rerank"]
VALID_RETRIEVAL_MODES: tuple[RetrievalMode, ...] = (
    "dense",
    "sparse",
    "hybrid",
    "hybrid_rerank",
)


@dataclass
class RetrievalResult:
    documents: list[Document]
    mode: RetrievalMode
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        return round(self.timings_ms.get("total_ms", 0.0), 2)


class RetrievalPipeline:
    """Orchestrates dense, sparse, RRF fusion, and cross-encoder reranking."""

    def __init__(
        self,
        dense: Optional[DenseRetriever] = None,
        sparse: Optional[SparseRetriever] = None,
        fusion: Optional[RRFFusion] = None,
        reranker: Optional[CrossEncoderReranker] = None,
    ):
        self._dense = dense
        self._sparse = sparse
        self._fusion = fusion
        self._reranker = reranker

    @property
    def dense(self) -> DenseRetriever:
        if self._dense is None:
            self._dense = DenseRetriever()
        return self._dense

    @property
    def sparse(self) -> SparseRetriever:
        if self._sparse is None:
            self._sparse = SparseRetriever()
        return self._sparse

    @property
    def fusion(self) -> RRFFusion:
        if self._fusion is None:
            self._fusion = RRFFusion()
        return self._fusion

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = TOP_K_RERANK,
        metadata_filter: Optional[dict] = None,
        rerank_query: Optional[str] = None,
    ) -> RetrievalResult:
        """Execute retrieval under the chosen strategy and record step timings."""
        if mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Choose from {VALID_RETRIEVAL_MODES}")

        total_start = time.perf_counter()
        timings: dict[str, float] = {}

        if mode == "dense":
            t0 = time.perf_counter()
            with get_index_lock():
                timings["index_version"] = float(get_index_version())
                docs = self.dense.retrieve(query, k=top_k, metadata_filter=metadata_filter)
            timings["dense_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        elif mode == "sparse":
            t0 = time.perf_counter()
            with get_index_lock():
                timings["index_version"] = float(get_index_version())
                docs = self.sparse.retrieve(query, k=top_k, metadata_filter=metadata_filter)
            timings["sparse_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        else:
            with get_index_lock():
                timings["index_version"] = float(get_index_version())
                t0 = time.perf_counter()
                dense_docs = self.dense.retrieve(
                    query, k=max(TOP_K_DENSE, top_k), metadata_filter=metadata_filter
                )
                timings["dense_ms"] = round((time.perf_counter() - t0) * 1000, 2)

                t1 = time.perf_counter()
                sparse_docs = self.sparse.retrieve(
                    query, k=max(TOP_K_SPARSE, top_k), metadata_filter=metadata_filter
                )
                timings["sparse_ms"] = round((time.perf_counter() - t1) * 1000, 2)

            t2 = time.perf_counter()
            fusion_pool = top_k if mode == "hybrid" else max(TOP_K_FUSION, top_k)
            docs = self.fusion.fuse(dense_docs, sparse_docs, top_k=fusion_pool)
            timings["fusion_ms"] = round((time.perf_counter() - t2) * 1000, 2)

            if mode == "hybrid_rerank":
                t3 = time.perf_counter()
                docs = self.reranker.rerank(rerank_query or query, docs, top_k=top_k)
                timings["rerank_ms"] = round((time.perf_counter() - t3) * 1000, 2)

        timings["total_ms"] = round((time.perf_counter() - total_start) * 1000, 2)
        return RetrievalResult(documents=docs, mode=mode, timings_ms=timings)

