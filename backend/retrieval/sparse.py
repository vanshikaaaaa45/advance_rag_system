"""
retrieval/sparse.py — Persistent, incremental BM25 sparse keyword retrieval.
"""

from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import pickle
import re
from typing import Optional

from langchain.schema import Document
from loguru import logger

from backend.config import TOP_K_SPARSE
from backend.ingestion.embedder import EmbeddingStore
from backend.retrieval.index_lock import bump_index_version, get_index_lock

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer so punctuation does not break exact matches."""
    return _TOKEN_RE.findall(text.lower())


class PersistedBM25Index:
    """
    Incremental, disk-persisted Okapi BM25 inverted index.
    Supports O(postings) search, incremental upsert/delete, and atomic persistence.
    """

    def __init__(
        self,
        index_path: Optional[Path] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.index_path = Path(index_path) if index_path is not None else None
        self.k1 = k1
        self.b = b
        self._lock = get_index_lock()

        self.docs: dict[str, Document] = {}
        self.term_freqs: dict[str, Counter[str]] = {}
        self.doc_lens: dict[str, int] = {}
        self.doc_freqs: dict[str, int] = {}
        self.inverted_index: dict[str, set[str]] = {}
        self.total_doc_len: int = 0
        self.version: int = 0

        if self.index_path is not None and self.index_path.exists():
            self._load()

    def count(self) -> int:
        with self._lock:
            return len(self.docs)

    @staticmethod
    def _doc_id_for(doc: Document) -> str:
        meta = doc.metadata or {}
        if meta.get("chunk_id"):
            return str(meta["chunk_id"])
        source = str(meta.get("source", ""))
        return hashlib.sha256(f"{source}:{doc.page_content}".encode("utf-8")).hexdigest()[:24]

    def _remove_doc_locked(self, doc_id: str) -> None:
        if doc_id not in self.docs:
            return
        tf = self.term_freqs.pop(doc_id)
        dl = self.doc_lens.pop(doc_id)
        self.total_doc_len -= dl
        self.docs.pop(doc_id)
        for term in tf:
            postings = self.inverted_index.get(term)
            if postings is not None:
                postings.discard(doc_id)
                if not postings:
                    self.inverted_index.pop(term, None)
            df = self.doc_freqs.get(term, 0) - 1
            if df <= 0:
                self.doc_freqs.pop(term, None)
            else:
                self.doc_freqs[term] = df

    def add_documents(self, chunks: list[Document], persist: bool = True) -> int:
        if not chunks:
            return 0
        with self._lock:
            for chunk in chunks:
                doc_id = self._doc_id_for(chunk)
                if doc_id in self.docs:
                    self._remove_doc_locked(doc_id)
                tokens = tokenize(chunk.page_content)
                tf = Counter(tokens)
                self.docs[doc_id] = Document(page_content=chunk.page_content, metadata=dict(chunk.metadata))
                self.term_freqs[doc_id] = tf
                dl = len(tokens)
                self.doc_lens[doc_id] = dl
                self.total_doc_len += dl
                for term in tf:
                    self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
                    self.inverted_index.setdefault(term, set()).add(doc_id)

            self.version += 1
            bump_index_version()
            if persist and self.index_path is not None:
                self._save_locked()
        return len(chunks)

    def delete_by_source(self, source_name: str, persist: bool = True) -> int:
        with self._lock:
            target_ids = [
                doc_id
                for doc_id, doc in self.docs.items()
                if doc.metadata.get("source") == source_name
            ]
            for doc_id in target_ids:
                self._remove_doc_locked(doc_id)
            if target_ids:
                self.version += 1
                bump_index_version()
                if persist and self.index_path is not None:
                    self._save_locked()
            return len(target_ids)

    def reset(self) -> None:
        with self._lock:
            self.docs.clear()
            self.term_freqs.clear()
            self.doc_lens.clear()
            self.doc_freqs.clear()
            self.inverted_index.clear()
            self.total_doc_len = 0
            self.version += 1
            bump_index_version()
            if self.index_path is not None and self.index_path.exists():
                self.index_path.unlink()

    def rebuild(self, docs: list[Document], persist: bool = True) -> None:
        with self._lock:
            self.docs.clear()
            self.term_freqs.clear()
            self.doc_lens.clear()
            self.doc_freqs.clear()
            self.inverted_index.clear()
            self.total_doc_len = 0
            self.add_documents(docs, persist=persist)

    def search(
        self,
        query: str,
        k: int = TOP_K_SPARSE,
        metadata_filter: Optional[dict] = None,
    ) -> list[Document]:
        query_terms = tokenize(query)
        if not query_terms:
            return []

        with self._lock:
            n_docs = len(self.docs)
            if n_docs == 0:
                return []
            avgdl = self.total_doc_len / n_docs if n_docs > 0 else 1.0

            candidates: set[str] = set()
            for term in query_terms:
                postings = self.inverted_index.get(term)
                if postings:
                    candidates.update(postings)

            if not candidates:
                return []

            scores: dict[str, float] = {}
            for term in query_terms:
                postings = self.inverted_index.get(term)
                if not postings:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                for doc_id in postings:
                    doc = self.docs[doc_id]
                    if metadata_filter and not all(
                        doc.metadata.get(mk) == mv for mk, mv in metadata_filter.items() if mv not in (None, "")
                    ):
                        continue
                    tf = self.term_freqs[doc_id][term]
                    dl = self.doc_lens[doc_id]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                    scores[doc_id] = scores.get(doc_id, 0.0) + idf * ((tf * (self.k1 + 1.0)) / denom)

            if not scores:
                return []

            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
            return [
                Document(
                    page_content=self.docs[doc_id].page_content,
                    metadata={
                        **self.docs[doc_id].metadata,
                        "bm25_score": round(float(score), 4),
                        "bm25_rank": rank + 1,
                    },
                )
                for rank, (doc_id, score) in enumerate(ranked)
                if score > 0
            ]

    def _save_locked(self) -> None:
        assert self.index_path is not None
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.index_path.with_suffix(".pkl.tmp")
        state = {
            "docs": self.docs,
            "term_freqs": self.term_freqs,
            "doc_lens": self.doc_lens,
            "doc_freqs": self.doc_freqs,
            "inverted_index": self.inverted_index,
            "total_doc_len": self.total_doc_len,
            "version": self.version,
        }
        with open(tmp_path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, self.index_path)

    def _load(self) -> None:
        assert self.index_path is not None
        try:
            with self._lock:
                with open(self.index_path, "rb") as f:
                    state = pickle.load(f)
                self.docs = state["docs"]
                self.term_freqs = state["term_freqs"]
                self.doc_lens = state["doc_lens"]
                self.doc_freqs = state["doc_freqs"]
                self.inverted_index = state["inverted_index"]
                self.total_doc_len = state["total_doc_len"]
                self.version = state.get("version", 0)
            logger.info(f"BM25: loaded persisted index ({len(self.docs)} docs) from {self.index_path}")
        except Exception as exc:
            logger.warning(f"BM25: failed to load persisted index ({exc}); will rebuild")


_BM25_REGISTRY: dict[str, PersistedBM25Index] = {}


def get_bm25_index(persist_dir: Optional[Path] = None, collection_name: str = "rag_documents") -> PersistedBM25Index:
    if persist_dir is None:
        return PersistedBM25Index(index_path=None)
    path = Path(persist_dir) / f"bm25_{collection_name}.pkl"
    key = str(path.resolve())
    if key not in _BM25_REGISTRY:
        _BM25_REGISTRY[key] = PersistedBM25Index(index_path=path)
    return _BM25_REGISTRY[key]


class SparseRetriever:
    def __init__(
        self,
        store: Optional[EmbeddingStore] = None,
        index: Optional[PersistedBM25Index] = None,
    ):
        self.store = store or EmbeddingStore()
        if index is not None:
            self.index = index
        elif hasattr(self.store, "_persist_dir") and hasattr(self.store, "_collection_name"):
            self.index = get_bm25_index(self.store._persist_dir, self.store._collection_name)
        else:
            self.index = PersistedBM25Index(index_path=None)

    def _ensure_synced(self) -> None:
        if hasattr(self.store, "count"):
            store_count = self.store.count()
            if store_count != self.index.count():
                all_docs = self.store.get_all_documents()
                self.index.rebuild(all_docs, persist=self.index.index_path is not None)
        elif self.index.count() == 0:
            all_docs = self.store.get_all_documents()
            if all_docs:
                self.index.rebuild(all_docs, persist=self.index.index_path is not None)

    def retrieve(
        self,
        query: str,
        k: int = TOP_K_SPARSE,
        metadata_filter: Optional[dict] = None,
    ) -> list[Document]:
        """BM25 keyword search over persisted/incremental index (optionally metadata-filtered)."""
        with get_index_lock():
            self._ensure_synced()
            results = self.index.search(query=query, k=k, metadata_filter=metadata_filter)
        if not results:
            logger.info(f"BM25: 0 results for '{query[:40]}'")
        else:
            logger.info(f"BM25: returned {len(results)} results for '{query[:40]}'")
        return results
