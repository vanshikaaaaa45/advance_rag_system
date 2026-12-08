"""
retrieval/fusion.py — Reciprocal Rank Fusion (RRF).
"""

from collections import defaultdict

from langchain.schema import Document
from loguru import logger

from backend.config import RRF_K, TOP_K_FUSION


class RRFFusion:
    """Combines dense and sparse ranked lists into one via Reciprocal Rank Fusion."""

    def __init__(self, k: int = RRF_K):
        self.k = k

    def fuse(
        self,
        dense_results: list[Document],
        sparse_results: list[Document],
        top_k: int = TOP_K_FUSION,
    ) -> list[Document]:
        if not dense_results and not sparse_results:
            logger.warning("RRF: both result lists are empty")
            return []

        rrf_scores: dict[str, float] = defaultdict(float)
        doc_map: dict[str, Document] = {}
        dense_ids: set[str] = set()
        sparse_ids: set[str] = set()

        for rank, doc in enumerate(dense_results, start=1):
            chunk_id = doc.metadata.get("chunk_id") or doc.page_content[:50]
            rrf_scores[chunk_id] += 1.0 / (self.k + rank)
            doc_map[chunk_id] = doc
            dense_ids.add(chunk_id)

        for rank, doc in enumerate(sparse_results, start=1):
            chunk_id = doc.metadata.get("chunk_id") or doc.page_content[:50]
            rrf_scores[chunk_id] += 1.0 / (self.k + rank)
            sparse_ids.add(chunk_id)
            if chunk_id not in doc_map:
                doc_map[chunk_id] = doc

        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        fused: list[Document] = []
        for final_rank, chunk_id in enumerate(sorted_ids[:top_k], start=1):
            base_doc = doc_map[chunk_id]
            in_dense = chunk_id in dense_ids
            in_sparse = chunk_id in sparse_ids
            found_by = (
                "both" if in_dense and in_sparse
                else "dense" if in_dense
                else "sparse"
            )
            fused.append(
                Document(
                    page_content=base_doc.page_content,
                    metadata={
                        **base_doc.metadata,
                        "rrf_score": round(rrf_scores[chunk_id], 6),
                        "final_rank": final_rank,
                        "found_by": found_by,
                    },
                )
            )

        logger.info(
            f"RRF fusion: {len(dense_results)} dense + {len(sparse_results)} sparse "
            f"→ {len(fused)} fused results"
        )
        return fused
