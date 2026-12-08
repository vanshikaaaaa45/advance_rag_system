"""
mcp_server.py — Model Context Protocol (MCP) server exposing RAG knowledge tools.

Run standalone over stdio:
    python -m backend.mcp_server
"""

import json
import sys
from typing import Optional

from loguru import logger
from mcp.server.fastmcp import FastMCP

from backend.evaluation.logger import query_logger
from backend.ingestion.embedder import EmbeddingStore
from backend.retrieval.dense import DenseRetriever
from backend.retrieval.pipeline import RetrievalPipeline, VALID_RETRIEVAL_MODES
from backend.retrieval.sparse import SparseRetriever


def build_mcp_server(
    store: Optional[EmbeddingStore] = None,
    retrieval_pipeline: Optional[RetrievalPipeline] = None,
) -> FastMCP:
    """Create a FastMCP server bound to the given store and retrieval pipeline."""
    mcp = FastMCP("advanced-rag-knowledge-server")

    _state: dict = {
        "store": store,
        "retrieval": retrieval_pipeline,
    }

    def _get_store() -> EmbeddingStore:
        if _state["store"] is None:
            _state["store"] = EmbeddingStore()
        return _state["store"]

    def _get_retrieval() -> RetrievalPipeline:
        if _state["retrieval"] is None:
            active_store = _get_store()
            _state["retrieval"] = RetrievalPipeline(
                dense=DenseRetriever(store=active_store),
                sparse=SparseRetriever(store=active_store),
            )
        return _state["retrieval"]

    @mcp.tool()
    def search_documents(
        query: str,
        mode: str = "hybrid_rerank",
        source_type: str = "",
        source: str = "",
        top_k: int = 5,
    ) -> str:
        """
        Search ingested documents using dense, sparse (BM25), hybrid (RRF), or hybrid_rerank.
        Optionally filter by source_type (pdf, docx, txt, csv, excel, url, youtube) or source name.
        """
        selected_mode = mode if mode in VALID_RETRIEVAL_MODES else "hybrid_rerank"
        metadata_filter = {}
        if source_type:
            metadata_filter["source_type"] = source_type
        if source:
            metadata_filter["source"] = source

        result = _get_retrieval().retrieve(
            query=query,
            mode=selected_mode,  # type: ignore[arg-type]
            top_k=max(1, min(top_k, 20)),
            metadata_filter=metadata_filter or None,
        )

        payload = {
            "mode": result.mode,
            "timings_ms": result.timings_ms,
            "count": len(result.documents),
            "documents": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                }
                for doc in result.documents
            ],
        }
        return json.dumps(payload)

    @mcp.tool()
    def list_sources() -> str:
        """List all ingested knowledge base sources with chunk counts and file types."""
        sources = _get_store().list_sources()
        return json.dumps({"count": len(sources), "sources": sources})

    @mcp.tool()
    def get_document_chunks(source_name: str, limit: int = 10) -> str:
        """Fetch stored chunks belonging to a specific ingested source document."""
        docs = _get_store().get_all_documents(metadata_filter={"source": source_name})
        capped = docs[: max(1, min(limit, 50))]
        return json.dumps(
            {
                "source": source_name,
                "count": len(capped),
                "chunks": [
                    {"content": d.page_content, "metadata": d.metadata}
                    for d in capped
                ],
            }
        )

    @mcp.tool()
    def get_rag_metrics() -> str:
        """Return aggregated RAG observability metrics (latency, route counts, RAGAS averages)."""
        return json.dumps(query_logger.get_summary_metrics())

    return mcp


def main():
    # Stdio MCP reserves stdout strictly for JSON-RPC frames; send logs to stderr.
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    server = build_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

