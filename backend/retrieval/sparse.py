"""
retrieval/sparse.py — BM25 sparse keyword retrieval.
"""

import re
from typing import Optional

from langchain.schema import Document
from loguru import logger
from rank_bm25 import BM25Okapi

from backend.config import TOP_K_SPARSE
from backend.ingestion.embedder import EmbeddingStore


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer so punctuation does not break exact matches."""
    return _TOKEN_RE.findall(text.lower())


class SparseRetriever:
    def __init__(self, store: Optional[EmbeddingStore] = None):
        self.store = store or EmbeddingStore()

    def retrieve(
        self,
        query: str,
        k: int = TOP_K_SPARSE,
        metadata_filter: Optional[dict] = None,
    ) -> list[Document]:
        """BM25 keyword search over stored chunks (optionally metadata-filtered)."""
        all_docs = self.store.get_all_documents(metadata_filter=metadata_filter)
        if not all_docs:
            logger.warning("BM25: no documents in store")
            return []

        tokenized_query = tokenize(query)
        if not tokenized_query:
            return []

        logger.info(f"BM25: building index over {len(all_docs)} documents")
        tokenized_corpus = [tokenize(doc.page_content) for doc in all_docs]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(tokenized_query)

        scored_docs = sorted(
            zip(all_docs, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        results: list[Document] = []
        for rank, (doc, score) in enumerate(scored_docs[:k]):
            if score <= 0:
                break
            results.append(
                Document(
                    page_content=doc.page_content,
                    metadata={
                        **doc.metadata,
                        "bm25_score": round(float(score), 4),
                        "bm25_rank": rank + 1,
                    },
                )
            )

        logger.info(f"BM25: returned {len(results)} results for '{query[:40]}'")
        return results
