"""
embedder.py — Embedding and vector store management.

WHAT ARE EMBEDDINGS?
An embedding model converts text → a list of numbers (a vector).
"The cat sat on the mat" → [0.23, -0.41, 0.87, ..., 0.12]  (384 numbers)

Similar meaning = similar vectors (close in vector space).
"The dog rested on the rug" → nearly same vector as above.
"Quantum physics equations" → very different vector.

This lets us do SEMANTIC search — find chunks that MEAN the same thing
as the query, even if they use different words.

WHY sentence-transformers?
- Runs 100% locally — no API calls, no cost, no internet needed
- all-MiniLM-L6-v2 is small (80MB) but very fast and good quality
- Same model used for both indexing AND querying (critical!)

WHY CHROMADB?
- Stores text + embedding vector + metadata together
- Persists to disk — survives server restarts
- Fast approximate nearest neighbour search via HNSW index
- Free, local, no external service needed

SINGLETON PATTERN:
Loading the embedding model takes ~2 seconds.
We use a singleton so it's loaded once and reused for every request.
"""

import os
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from loguru import logger

from backend.config import (
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K_DENSE,
)
from backend.retrieval.index_lock import get_index_lock


class EmbeddingStore:
    """
    Manages embedding generation and ChromaDB storage/retrieval.
    Singleton: only one instance exists across the entire app lifecycle.
    """

    _instance: Optional["EmbeddingStore"] = None

    def __new__(cls, persist_dir: Optional[Path] = None, collection_name: str = CHROMA_COLLECTION_NAME):
        if persist_dir is not None or collection_name != CHROMA_COLLECTION_NAME:
            instance = super().__new__(cls)
            instance._initialized = False
            return instance
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, persist_dir: Optional[Path] = None, collection_name: str = CHROMA_COLLECTION_NAME):
        if self._initialized:
            return

        self._persist_dir = persist_dir or CHROMA_DIR
        self._collection_name = collection_name
        logger.info("Initializing embedding model and ChromaDB...")

        # ── Load embedding model ──────────────────────────────────────────
        # Try cached local model first when offline to avoid slow network retries.
        model_kwargs = {"device": "cpu"}
        if os.getenv("HF_HUB_OFFLINE") == "1":
            model_kwargs["local_files_only"] = True

        try:
            self.embedding_model = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs=model_kwargs,
                encode_kwargs={
                    "normalize_embeddings": True,  # Normalize → cosine similarity works correctly
                    "batch_size": 32,
                }
            )
        except Exception:
            self.embedding_model = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu", "local_files_only": True},
                encode_kwargs={
                    "normalize_embeddings": True,
                    "batch_size": 32,
                }
            )
        logger.info(f"Embedding model loaded: {EMBEDDING_MODEL}")

        # ── Set up ChromaDB ───────────────────────────────────────────────
        # PersistentClient saves to disk → data survives restarts
        self._persist_dir.mkdir(parents=True, exist_ok=True)

        self.chroma_client = chromadb.PersistentClient(
            path=str(self._persist_dir),
            settings=Settings(anonymized_telemetry=False)
        )

        # get_or_create: safe to call multiple times
        self.collection = self.chroma_client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        self._initialized = True
        logger.info(
            f"ChromaDB ready: '{self._collection_name}' "
            f"with {self.collection.count()} existing chunks"
        )

    def add_documents(self, chunks: list[Document]) -> int:
        """
        Embed chunks and upsert into ChromaDB.

        UPSERT = insert if new ID, update if ID already exists.
        This makes re-ingestion safe — no duplicates.
        """
        if not chunks:
            return 0

        logger.info(f"Embedding {len(chunks)} chunks...")

        texts = [c.page_content for c in chunks]
        ids = [c.metadata["chunk_id"] for c in chunks]

        # ChromaDB only accepts str/int/float/bool in metadata
        metadatas = []
        for chunk in chunks:
            meta = {}
            for k, v in chunk.metadata.items():
                meta[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
            metadatas.append(meta)

        # This is where the actual embedding computation happens
        # sentence-transformers processes in batches of 32
        embeddings = self.embedding_model.embed_documents(texts)

        with get_index_lock():
            self.collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            from backend.retrieval.sparse import get_bm25_index

            get_bm25_index(self._persist_dir, self._collection_name).add_documents(chunks)

        logger.info(
            f"Stored {len(chunks)} chunks. "
            f"Collection total: {self.collection.count()}"
        )
        return len(chunks)

    @staticmethod
    def _build_where(metadata_filter: Optional[dict]) -> Optional[dict]:
        """Convert a flat key-value filter dict into a valid ChromaDB where filter."""
        if not metadata_filter:
            return None
        cleaned = {k: v for k, v in metadata_filter.items() if v is not None and v != ""}
        if not cleaned:
            return None
        if len(cleaned) == 1:
            return cleaned
        return {"$and": [{k: v} for k, v in cleaned.items()]}

    def similarity_search(
        self,
        query: str,
        k: int = TOP_K_DENSE,
        metadata_filter: Optional[dict] = None,
    ) -> list[Document]:
        """
        Semantic search: find K chunks most similar to the query.
        Supports optional metadata filtering (e.g. {"source_type": "pdf"}).
        """
        with get_index_lock():
            if self.collection.count() == 0:
                logger.warning("Collection empty — ingest documents first")
                return []

            where = self._build_where(metadata_filter)
            query_embedding = self.embedding_model.embed_query(query)

            query_kwargs = {
                "query_embeddings": [query_embedding],
                "n_results": min(k, self.collection.count()),
                "include": ["documents", "metadatas", "distances"],
            }
            if where is not None:
                query_kwargs["where"] = where

            results = self.collection.query(**query_kwargs)

        documents = []
        docs_list = results["documents"][0] if results.get("documents") else []
        metas_list = results["metadatas"][0] if results.get("metadatas") else []
        dists_list = results["distances"][0] if results.get("distances") else []

        for i, (text, meta, dist) in enumerate(zip(docs_list, metas_list, dists_list)):
            doc = Document(
                page_content=text,
                metadata={**meta, "similarity_score": round(1 - dist, 4), "rank": i + 1}
            )
            documents.append(doc)

        logger.info(f"Dense search returned {len(documents)} results")
        return documents

    def get_all_documents(self, metadata_filter: Optional[dict] = None) -> list[Document]:
        """Retrieve stored chunks (optionally filtered) for BM25 indexing."""
        if self.collection.count() == 0:
            return []
        where = self._build_where(metadata_filter)
        get_kwargs = {"include": ["documents", "metadatas"]}
        if where is not None:
            get_kwargs["where"] = where
        results = self.collection.get(**get_kwargs)
        return [
            Document(page_content=t, metadata=dict(m))
            for t, m in zip(results.get("documents") or [], results.get("metadatas") or [])
        ]

    def delete_collection(self):
        """Wipe all stored documents and start fresh."""
        with get_index_lock():
            self.chroma_client.delete_collection(self._collection_name)
            self.collection = self.chroma_client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            from backend.retrieval.sparse import get_bm25_index

            get_bm25_index(self._persist_dir, self._collection_name).reset()
            logger.warning("Collection wiped and recreated")

    def count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> list[dict]:
        """Return unique ingested sources with chunk counts and metadata."""
        if self.collection.count() == 0:
            return []
        results = self.collection.get(include=["metadatas"])
        summary: dict[str, dict] = {}
        for meta in results.get("metadatas") or []:
            if not meta:
                continue
            source = str(meta.get("source", "unknown"))
            if source not in summary:
                summary[source] = {
                    "source": source,
                    "doc_id": meta.get("doc_id", ""),
                    "source_type": meta.get("source_type", "unknown"),
                    "file_ext": meta.get("file_ext", ""),
                    "chunk_count": 0,
                    "ingested_at": meta.get("ingested_at", ""),
                }
            summary[source]["chunk_count"] += 1
        return sorted(summary.values(), key=lambda x: x["source"])

    def delete_source(self, source_name: str) -> int:
        """Delete all chunks belonging to a specific source."""
        with get_index_lock():
            existing = self.collection.get(where={"source": source_name}, include=[])
            ids = existing.get("ids") or []
            if ids:
                self.collection.delete(ids=ids)
                from backend.retrieval.sparse import get_bm25_index

                get_bm25_index(self._persist_dir, self._collection_name).delete_by_source(source_name)
                logger.info(f"Deleted {len(ids)} chunks for source '{source_name}'")
            return len(ids)
