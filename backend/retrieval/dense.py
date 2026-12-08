"""
retrieval/dense.py — Dense vector retrieval.
"""

from typing import Optional

from langchain.schema import Document
from loguru import logger

from backend.config import TOP_K_DENSE
from backend.ingestion.embedder import EmbeddingStore


class DenseRetriever:
    def __init__(self, store: Optional[EmbeddingStore] = None):
        self.store = store or EmbeddingStore()

    def retrieve(
        self,
        query: str,
        k: int = TOP_K_DENSE,
        metadata_filter: Optional[dict] = None,
    ) -> list[Document]:
        """Retrieve top-K semantically similar chunks with optional metadata filtering."""
        logger.info(f"Dense retrieval: '{query[:50]}...' top-{k}")
        return self.store.similarity_search(query, k=k, metadata_filter=metadata_filter)
