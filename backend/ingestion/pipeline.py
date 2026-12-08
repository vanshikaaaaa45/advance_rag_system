"""
pipeline.py — Ingestion pipeline orchestrator.
"""

from pathlib import Path

from loguru import logger

from backend.config import ROOT_DIR
from backend.ingestion.chunker import DocumentChunker
from backend.ingestion.embedder import EmbeddingStore
from backend.ingestion.loaders import MultiSourceLoader


class IngestionPipeline:
    """
    Orchestrates the full ingestion flow:
    source -> load -> chunk -> embed -> store
    """

    def __init__(self, store: EmbeddingStore | None = None):
        self.loader = MultiSourceLoader()
        self.chunker = DocumentChunker()
        self.store = store or EmbeddingStore()

    def ingest_url(self, url: str) -> dict:
        """Ingest a URL or YouTube video."""
        logger.info(f"Pipeline: ingesting URL {url}")
        try:
            docs = self.loader.load(url, source_type="auto")
            chunks = self.chunker.chunk(docs)
            count = self.store.add_documents(chunks)
            return {
                "success": True,
                "source": url,
                "source_type": docs[0].metadata.get("source_type", "url") if docs else "url",
                "docs_loaded": len(docs),
                "chunks_created": count,
            }
        except Exception as e:
            logger.error(f"Ingestion failed for {url}: {e}")
            return {"success": False, "source": url, "error": str(e)}

    def ingest_file(self, file_bytes: bytes, filename: str) -> dict:
        """Ingest an uploaded PDF, DOCX, TXT/MD, CSV, or Excel file."""
        logger.info(f"Pipeline: ingesting file {filename}")
        try:
            source_type = self.loader.detect_source_type(filename)
            docs = self.loader.load(file_bytes, source_type=source_type, filename=filename)
            chunks = self.chunker.chunk(docs)
            count = self.store.add_documents(chunks)
            return {
                "success": True,
                "source": filename,
                "source_type": source_type,
                "docs_loaded": len(docs),
                "chunks_created": count,
            }
        except Exception as e:
            logger.error(f"Ingestion failed for {filename}: {e}")
            return {"success": False, "source": filename, "error": str(e)}

    def ingest_directory(self, directory: Path | None = None) -> dict:
        """Ingest all supported sample documents from a directory."""
        target_dir = directory or (ROOT_DIR / "data" / "sample_docs")
        if not target_dir.exists():
            return {"success": False, "error": f"Directory not found: {target_dir}", "files_loaded": 0, "total_chunks_created": 0}

        results = []
        total_chunks = 0
        succeeded = 0
        for file_path in sorted(target_dir.iterdir()):
            if not file_path.is_file():
                continue
            try:
                res = self.ingest_file(file_path.read_bytes(), file_path.name)
                results.append(res)
                if res.get("success"):
                    succeeded += 1
                    total_chunks += int(res.get("chunks_created", 0))
            except Exception as exc:
                results.append({"success": False, "source": file_path.name, "error": str(exc)})

        return {
            "success": True,
            "files_loaded": succeeded,
            "total_chunks_created": total_chunks,
            "results": results,
        }

    def list_sources(self) -> list[dict]:
        """List all ingested sources with chunk counts and metadata."""
        return self.store.list_sources()

    def delete_source(self, source_name: str) -> int:
        """Remove all chunks belonging to a source."""
        return self.store.delete_source(source_name)

    def reset(self):
        """Wipe the vector store."""
        self.store.delete_collection()
        logger.warning("Vector store reset")
