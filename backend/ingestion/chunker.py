"""
chunker.py — Document chunking and metadata normalization.
"""

from datetime import datetime, timezone
import hashlib

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from loguru import logger

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE


class DocumentChunker:
    """
    Splits documents into overlapping chunks and normalizes retrieval metadata.
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        min_chunk_chars: int = 20,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\n## ",
                "\n### ",
                "\n\n",
                "\n",
                ". ",
                "! ",
                "? ",
                ", ",
                " ",
                "",
            ],
        )
        logger.info(
            f"Chunker initialized: size={chunk_size}, overlap={chunk_overlap}"
        )

    @staticmethod
    def _build_doc_id(source: str) -> str:
        return hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _build_chunk_id(source: str, chunk_index: int, content: str) -> str:
        payload = f"{source}:{chunk_index}:{content}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def chunk(self, documents: list[Document]) -> list[Document]:
        """Split documents into chunks and enrich normalized metadata."""
        if not documents:
            logger.warning("No documents to chunk")
            return []

        ingested_at = datetime.now(timezone.utc).isoformat()
        all_chunks: list[Document] = []

        for doc in documents:
            if len(doc.page_content.strip()) < self.min_chunk_chars:
                continue

            chunks = self.splitter.split_documents([doc])
            for i, chunk in enumerate(chunks):
                source = str(chunk.metadata.get("source", "unknown"))
                source_type = str(chunk.metadata.get("source_type", "unknown"))
                doc_id = self._build_doc_id(source)
                chunk_id = self._build_chunk_id(source, i, chunk.page_content)

                chunk.metadata.update(
                    {
                        "doc_id": doc_id,
                        "chunk_id": chunk_id,
                        "chunk_index": i,
                        "chunk_total": len(chunks),
                        "char_count": len(chunk.page_content),
                        "word_count": len(chunk.page_content.split()),
                        "source": source,
                        "source_type": source_type,
                        "ingested_at": ingested_at,
                    }
                )
            all_chunks.extend(chunks)

        all_chunks = self._deduplicate(all_chunks)
        logger.info(
            f"Chunked {len(documents)} documents → {len(all_chunks)} chunks"
        )
        return all_chunks

    def _deduplicate(self, chunks: list[Document]) -> list[Document]:
        """Remove chunks with identical scoped chunk_ids."""
        seen_ids: set[str] = set()
        unique_chunks: list[Document] = []

        for chunk in chunks:
            chunk_id = chunk.metadata.get("chunk_id", "")
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                unique_chunks.append(chunk)

        removed = len(chunks) - len(unique_chunks)
        if removed > 0:
            logger.info(f"Deduplication removed {removed} duplicate chunks")

        return unique_chunks
