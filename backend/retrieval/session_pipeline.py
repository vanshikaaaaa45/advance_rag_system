"""
backend/retrieval/session_pipeline.py — Session-aware retrieval wrapper for READ_ONLY_DEMO mode.

Queries the shared read-only corpus AND (only if active) the caller's own
TTL-bounded demo_session_<id> collection, keeping sessions isolated.
"""

from typing import Optional

from langchain.schema import Document

from backend.config import TOP_K_RERANK
from backend.ingestion.embedder import EmbeddingStore
from backend.retrieval.dense import DenseRetriever
from backend.retrieval.pipeline import RetrievalMode, RetrievalPipeline, RetrievalResult
from backend.retrieval.sparse import SparseRetriever
from backend.security import (
    demo_session_manager,
    is_read_only_demo,
    sanitize_session_collection_name,
)


class SessionScopedRetrievalPipeline:
    """Combines shared read-only RetrievalPipeline with a single active demo session pipeline."""

    def __init__(self, base_pipeline: RetrievalPipeline, session_pipeline: RetrievalPipeline):
        self.base_pipeline = base_pipeline
        self.session_pipeline = session_pipeline

    @staticmethod
    def _doc_score(doc: Document) -> float:
        meta = doc.metadata or {}
        for key in ("rerank_score", "rrf_score", "similarity_score", "bm25_score"):
            if key in meta and meta[key] is not None:
                return float(meta[key])
        return 0.0

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = TOP_K_RERANK,
        metadata_filter: Optional[dict] = None,
        rerank_query: Optional[str] = None,
    ) -> RetrievalResult:
        base_res = self.base_pipeline.retrieve(
            query=query,
            mode=mode,
            top_k=top_k,
            metadata_filter=metadata_filter,
            rerank_query=rerank_query,
        )
        sess_res = self.session_pipeline.retrieve(
            query=query,
            mode=mode,
            top_k=top_k,
            metadata_filter=metadata_filter,
            rerank_query=rerank_query,
        )

        merged: list[Document] = []
        seen: set[str] = set()
        for doc in [*sess_res.documents, *base_res.documents]:
            key = str(doc.metadata.get("chunk_id") or doc.page_content[:120])
            if key not in seen:
                seen.add(key)
                merged.append(doc)

        merged.sort(key=self._doc_score, reverse=True)
        timings = {
            **base_res.timings_ms,
            "session_ms": sess_res.total_ms,
        }
        return RetrievalResult(documents=merged[:top_k], mode=mode, timings_ms=timings)


def get_session_aware_retrieval(
    base_pipeline: RetrievalPipeline,
    session_id: Optional[str],
) -> RetrievalPipeline | SessionScopedRetrievalPipeline:
    """Return a session-scoped pipeline in READ_ONLY_DEMO mode when the session has active uploads."""
    if not (is_read_only_demo() and session_id and demo_session_manager.is_active(session_id)):
        return base_pipeline
    col_name = sanitize_session_collection_name(session_id)
    session_store = EmbeddingStore(collection_name=col_name)
    session_pipeline = RetrievalPipeline(
        dense=DenseRetriever(store=session_store),
        sparse=SparseRetriever(store=session_store),
    )
    return SessionScopedRetrievalPipeline(base_pipeline=base_pipeline, session_pipeline=session_pipeline)
