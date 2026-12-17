"""
routes.py — All API endpoints for the RAG system.
"""

import json
from pathlib import Path
import time
from typing import Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, Request, UploadFile
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from backend.agent.graph import build_rag_graph, get_graph
from backend.agent.memory import memory
from backend.agent.nodes import AgentDependencies
from backend.agent.schemas import CitationItem
from backend.config import ROOT_DIR
from backend.evaluation.logger import query_logger
from backend.evaluation.ragas_eval import (
    DEFAULT_GOLDEN_DATASET_PATH,
    load_saved_eval_report,
    run_golden_evaluation,
)
from backend.evaluation.retrieval_benchmark import (
    DEFAULT_DATASET_PATH,
    load_saved_benchmark,
    run_retrieval_benchmark,
)
from backend.evaluation.tracing import get_tracing_status
from backend.ingestion.embedder import EmbeddingStore
from backend.ingestion.pipeline import IngestionPipeline
from backend.llm import build_citations
from backend.mcp_client import RAGMCPClient
from backend.retrieval.pipeline import RetrievalMode, RetrievalPipeline
from backend.retrieval.session_pipeline import get_session_aware_retrieval
from backend.security import (
    SSRFError,
    demo_session_manager,
    enforce_query_rate_limit,
    get_max_batch_files,
    is_read_only_demo,
    require_admin_api_key,
    sanitize_session_collection_name,
    validate_upload_metadata,
)

router = APIRouter()

_pipeline: IngestionPipeline | None = None


def get_pipeline() -> IngestionPipeline:
    """Lazy-initialize the ingestion pipeline so app startup and tests stay fast."""
    global _pipeline
    if _pipeline is None:
        _pipeline = IngestionPipeline()
    return _pipeline


_retrieval_pipeline: RetrievalPipeline | None = None


def get_retrieval_pipeline() -> RetrievalPipeline:
    """Lazy-initialize the configurable retrieval pipeline."""
    global _retrieval_pipeline
    if _retrieval_pipeline is None:
        _retrieval_pipeline = RetrievalPipeline()
    return _retrieval_pipeline


def _resolve_session_id(
    session_id_query: Optional[str] = None,
    x_session_id: Optional[str] = None,
) -> Optional[str]:
    val = (session_id_query or x_session_id or "").strip()
    return val or None


async def _authorize_ingest_target(
    request: Request,
    session_id: Optional[str] = None,
    x_session_id: Optional[str] = Header(default=None),
) -> tuple[IngestionPipeline, Optional[str]]:
    """
    In normal mode, require ADMIN_API_KEY and write to the default collection.
    In READ_ONLY_DEMO mode, require either ADMIN_API_KEY or a valid session_id for
    a TTL-bounded per-session collection (keeping the sample corpus read-only).
    """
    resolved_session = _resolve_session_id(session_id, x_session_id)
    if is_read_only_demo():
        if not resolved_session:
            await require_admin_api_key(request)
            return get_pipeline(), None
        col_name = demo_session_manager.touch(resolved_session)
        base_pipeline = get_pipeline()
        if hasattr(base_pipeline, "store") and hasattr(base_pipeline.store, "chroma_client"):
            demo_session_manager.cleanup_expired(base_pipeline.store.chroma_client)
        session_store = EmbeddingStore(collection_name=col_name)
        return IngestionPipeline(store=session_store), col_name

    await require_admin_api_key(request)
    return get_pipeline(), None


# ── Pydantic Models ────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "What is RAG and how does it work?",
                "session_id": "user-123",
                "use_web_search": False,
                "retrieval_mode": "hybrid_rerank",
            }
        }
    )

    question: str = Field(..., description="The user's question", min_length=3)
    session_id: Optional[str] = Field(None, description="For multi-turn conversations")
    use_web_search: bool = Field(False, description="Allow agent to search the web")
    retrieval_mode: RetrievalMode = Field("hybrid_rerank", description="Retrieval strategy")
    source_type: Optional[str] = Field(None, description="Optional metadata filter by source_type")
    source: Optional[str] = Field(None, description="Optional metadata filter by source name")


class SourceDocument(BaseModel):
    content: str
    source: str
    page: Optional[int] = None
    sheet_name: Optional[str] = None
    section: Optional[str] = None
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceDocument]
    citations: list[CitationItem] = Field(default_factory=list)
    session_id: str
    route: str = "vectorstore"
    is_grounded: bool = True
    rewrite_count: int = 0
    nodes_visited: list[str] = Field(default_factory=list)
    step_timings_ms: dict[str, float] = Field(default_factory=dict)
    mcp_tool_calls: list[dict] = Field(default_factory=list)
    token_usage: dict = Field(default_factory=dict)
    latency_ms: float
    retrieval_scores: dict = Field(default_factory=dict)


class IngestRequest(BaseModel):
    url: str = Field(..., description="URL or YouTube link to ingest")
    source_name: Optional[str] = None


class IngestResponse(BaseModel):
    chunks_created: int
    source: str
    message: str


class MetricsResponse(BaseModel):
    total_queries: int
    avg_latency_ms: float
    avg_faithfulness: float
    avg_relevancy: float
    avg_judge_score: float = 0.0
    total_tokens: int = 0
    total_estimated_cost_usd: float = 0.0
    top_sources: list[str]


class RagasEvalRequest(BaseModel):
    max_samples: int = Field(5, ge=1, le=50)
    include_ragas: bool = True
    dataset_path: Optional[str] = None


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=2)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=20)
    source_type: Optional[str] = None
    source: Optional[str] = None
    session_id: Optional[str] = None


class RetrievalBenchmarkRequest(BaseModel):
    top_k: int = Field(5, ge=1, le=20)
    dataset_path: Optional[str] = None


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse, dependencies=[Depends(enforce_query_rate_limit)])
async def query(request: QueryRequest):
    """Main RAG query endpoint — runs the full stateful LangGraph pipeline."""
    start = time.time()
    logger.info(f"Query received: {request.question[:60]}...")

    try:
        session_id = request.session_id or f"session-{int(time.time())}"
        metadata_filter = {}
        if request.source_type:
            metadata_filter["source_type"] = request.source_type
        if request.source:
            metadata_filter["source"] = request.source

        chat_history = memory.get_context_string(session_id)
        if is_read_only_demo() and demo_session_manager.is_active(session_id):
            scoped_retrieval = get_session_aware_retrieval(get_retrieval_pipeline(), session_id)
            graph = build_rag_graph(deps=AgentDependencies(retrieval_pipeline=scoped_retrieval))
        else:
            graph = get_graph()
        initial_state = {
            "question": request.question,
            "session_id": session_id,
            "chat_history": chat_history,
            "use_web_search": request.use_web_search,
            "retrieval_mode": request.retrieval_mode,
            "metadata_filter": metadata_filter or None,
            "route": "",
            "route_reason": "",
            "needs_hyde": True,
            "rewritten_query": "",
            "tried_queries": [],
            "documents": [],
            "citations": [],
            "answer": "",
            "rewrite_count": 0,
            "generation_count": 0,
            "needs_rewrite": False,
            "is_grounded": True,
            "unsupported_claims": [],
            "nodes_visited": [],
            "step_timings_ms": {},
            "retrieval_timings_ms": {},
        }

        final_state = graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": session_id}},
        )

        answer = final_state.get("answer", "No answer generated.")
        docs = final_state.get("documents", [])
        raw_citations = final_state.get("citations") or build_citations(docs)
        latency_ms = (time.time() - start) * 1000

        memory.add_turn(session_id, request.question, answer)

        token_usage = final_state.get("token_usage") or {}
        sources_used = list({c["source"] for c in raw_citations if c.get("source")})

        query_logger.log_query(
            question=request.question,
            answer=answer,
            route=final_state.get("route", "unknown"),
            latency_ms=latency_ms,
            num_docs=len(docs),
            rewrite_count=final_state.get("rewrite_count", 0),
            step_timings=final_state.get("step_timings_ms", {}),
            prompt_tokens=int(token_usage.get("prompt_tokens", 0)),
            completion_tokens=int(token_usage.get("completion_tokens", 0)),
            total_tokens=int(token_usage.get("total_tokens", 0)),
            estimated_cost_usd=float(token_usage.get("estimated_cost_usd", 0.0)),
            sources_used=sources_used,
        )

        sources = [
            SourceDocument(
                content=c["snippet"],
                source=c["source"],
                page=c.get("page"),
                sheet_name=c.get("sheet_name"),
                section=c.get("section"),
                score=c.get("score", 0.0),
            )
            for c in raw_citations
        ]
        citations = [CitationItem.model_validate(c) for c in raw_citations]

        logger.info(f"Query answered in {latency_ms:.0f}ms")

        return QueryResponse(
            answer=answer,
            sources=sources,
            citations=citations,
            session_id=session_id,
            route=final_state.get("route", "vectorstore"),
            is_grounded=final_state.get("is_grounded", True),
            rewrite_count=final_state.get("rewrite_count", 0),
            nodes_visited=final_state.get("nodes_visited", []),
            step_timings_ms=final_state.get("step_timings_ms", {}),
            mcp_tool_calls=final_state.get("mcp_tool_calls", []),
            token_usage=token_usage,
            latency_ms=round(latency_ms, 2),
            retrieval_scores=final_state.get("retrieval_timings_ms", {}),
        )

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/url", response_model=IngestResponse)
async def ingest_url(
    request: IngestRequest,
    http_request: Request,
    session_id: Optional[str] = Query(default=None),
    x_session_id: Optional[str] = Header(default=None),
):
    """Ingest a URL or YouTube video into the vector store."""
    pipeline, _col = await _authorize_ingest_target(http_request, session_id, x_session_id)
    logger.info(f"Ingest URL request: {request.url}")
    result = pipeline.ingest_url(request.url)
    if not result["success"]:
        err_msg = str(result.get("error", ""))
        status_code = 400 if ("SSRF" in err_msg or "Unsupported" in err_msg or "Blocked" in err_msg or "URL" in err_msg) else 500
        raise HTTPException(status_code=status_code, detail=err_msg)
    return IngestResponse(
        chunks_created=result["chunks_created"],
        source=result["source"],
        message=f"Ingested {result['docs_loaded']} pages -> {result['chunks_created']} chunks stored."
    )


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    http_request: Request,
    file: UploadFile = File(...),
    session_id: Optional[str] = Query(default=None),
    x_session_id: Optional[str] = Header(default=None),
):
    """Upload and ingest a PDF, DOCX, TXT/MD, CSV, or Excel file."""
    filename = file.filename or "upload"
    logger.info(f"File upload: {filename} ({file.content_type})")
    file_bytes = await file.read()
    validate_upload_metadata(filename, len(file_bytes))
    pipeline, _col = await _authorize_ingest_target(http_request, session_id, x_session_id)
    result = pipeline.ingest_file(file_bytes, filename)
    if not result["success"]:
        status_code = 400 if "Unsupported file" in str(result.get("error", "")) else 500
        raise HTTPException(status_code=status_code, detail=result.get("error"))
    return IngestResponse(
        chunks_created=result["chunks_created"],
        source=result["source"],
        message=f"Ingested '{filename}' -> {result['chunks_created']} chunks stored."
    )


@router.post("/ingest/files")
async def ingest_files(
    http_request: Request,
    files: list[UploadFile] = File(...),
    session_id: Optional[str] = Query(default=None),
    x_session_id: Optional[str] = Header(default=None),
):
    """Upload and ingest multiple files in a single batch request."""
    max_files = get_max_batch_files()
    if len(files) > max_files:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files in batch ({len(files)}). Maximum allowed: {max_files}.",
        )
    loaded_files: list[tuple[str, bytes]] = []
    for f in files:
        filename = f.filename or "upload"
        file_bytes = await f.read()
        validate_upload_metadata(filename, len(file_bytes))
        loaded_files.append((filename, file_bytes))
    pipeline, _col = await _authorize_ingest_target(http_request, session_id, x_session_id)
    results = []
    total_chunks = 0
    succeeded = 0
    for filename, file_bytes in loaded_files:
        res = pipeline.ingest_file(file_bytes, filename)
        results.append(res)
        if res.get("success"):
            succeeded += 1
            total_chunks += int(res.get("chunks_created", 0))
    return {
        "files_total": len(files),
        "files_succeeded": succeeded,
        "total_chunks_created": total_chunks,
        "results": results,
    }


@router.post("/ingest/samples", dependencies=[Depends(require_admin_api_key)])
async def ingest_sample_docs():
    """Load the built-in multi-format sample docs (PDF, DOCX, XLSX, CSV, TXT, MD) into ChromaDB."""
    if is_read_only_demo():
        raise HTTPException(status_code=403, detail="Sample corpus is read-only in demo mode.")
    result = get_pipeline().ingest_directory()
    if not result.get("success"):
        raise HTTPException(status_code=404, detail=result.get("error"))
    return result


@router.get("/sources")
async def list_sources(
    session_id: Optional[str] = Query(default=None),
    x_session_id: Optional[str] = Header(default=None),
):
    """List all ingested sources and their chunk counts."""
    sources = list(get_pipeline().list_sources())
    resolved_session = _resolve_session_id(session_id, x_session_id)
    if is_read_only_demo() and resolved_session and demo_session_manager.is_active(resolved_session):
        col_name = sanitize_session_collection_name(resolved_session)
        session_sources = EmbeddingStore(collection_name=col_name).list_sources()
        sources.extend(session_sources)
    return {"sources": sources}


@router.delete("/sources/{source_name:path}", dependencies=[Depends(require_admin_api_key)])
async def delete_source(source_name: str):
    """Remove all chunks associated with a specific source."""
    if is_read_only_demo():
        raise HTTPException(status_code=403, detail="Sample corpus is read-only in demo mode.")
    deleted = get_pipeline().delete_source(source_name)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Source '{source_name}' not found")
    return {"source": source_name, "deleted_chunks": deleted}


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Aggregated system, RAGAS, token, and cost metrics."""
    summary = query_logger.get_summary_metrics()
    return MetricsResponse(
        total_queries=summary["total_queries"],
        avg_latency_ms=summary["avg_latency_ms"],
        avg_faithfulness=summary["avg_faithfulness"],
        avg_relevancy=summary["avg_answer_relevancy"],
        avg_judge_score=summary["avg_judge_score"],
        total_tokens=summary["total_tokens"],
        total_estimated_cost_usd=summary["total_estimated_cost_usd"],
        top_sources=summary["top_sources"],
    )


@router.get("/tracing/status")
async def tracing_status():
    """Return active LangSmith / Langfuse observability configuration."""
    return get_tracing_status()


@router.get("/eval/ragas")
async def get_ragas_report():
    """Return the latest saved golden dataset RAGAS + LLM-as-a-judge evaluation report."""
    report = load_saved_eval_report()
    if report is None:
        return {"message": "No golden evaluation run yet.", "samples": []}
    return report


@router.post("/eval/ragas", dependencies=[Depends(require_admin_api_key)])
async def trigger_ragas_eval(request: RagasEvalRequest):
    """Run RAGAS and LLM-as-a-judge evaluation on the golden dataset."""
    dataset_file = Path(request.dataset_path) if request.dataset_path else DEFAULT_GOLDEN_DATASET_PATH
    if not dataset_file.is_absolute():
        dataset_file = ROOT_DIR / dataset_file
    if not dataset_file.exists():
        raise HTTPException(status_code=404, detail=f"Golden dataset not found: {dataset_file}")

    return run_golden_evaluation(
        dataset_path=dataset_file,
        graph=get_graph(),
        include_ragas=request.include_ragas,
        max_samples=request.max_samples,
    )


@router.get("/metrics/detail")
async def get_metrics_detail():
    """Full metrics including latency history and recent queries."""
    return query_logger.get_summary_metrics()


@router.get("/metrics/latency")
async def get_latency_history():
    """Latency over time for charting."""
    return query_logger.get_latency_history()


@router.post("/retrieve")
async def retrieve_documents(
    request: RetrieveRequest,
    x_session_id: Optional[str] = Header(default=None),
):
    """Run configurable retrieval (dense, sparse, hybrid, hybrid_rerank) with optional metadata filtering."""
    metadata_filter = {}
    if request.source_type:
        metadata_filter["source_type"] = request.source_type
    if request.source:
        metadata_filter["source"] = request.source

    resolved_session = _resolve_session_id(request.session_id, x_session_id)
    pipeline = get_session_aware_retrieval(get_retrieval_pipeline(), resolved_session)
    result = pipeline.retrieve(
        query=request.question,
        mode=request.mode,
        top_k=request.top_k,
        metadata_filter=metadata_filter or None,
    )
    return {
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


@router.get("/eval/retrieval-benchmark")
async def get_retrieval_benchmark():
    """Return the latest saved retrieval comparison benchmark report."""
    report = load_saved_benchmark()
    if report is None:
        return {"message": "No retrieval benchmark run yet.", "strategies": []}
    return report


@router.post("/eval/retrieval-benchmark", dependencies=[Depends(require_admin_api_key)])
async def trigger_retrieval_benchmark(request: RetrievalBenchmarkRequest):
    """Run side-by-side retrieval comparison benchmark (dense, sparse, hybrid, hybrid_rerank)."""
    dataset_file = Path(request.dataset_path) if request.dataset_path else DEFAULT_DATASET_PATH
    if not dataset_file.is_absolute():
        dataset_file = ROOT_DIR / dataset_file
    if not dataset_file.exists():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_file}")

    dataset = json.loads(dataset_file.read_text())
    return run_retrieval_benchmark(
        dataset=dataset,
        pipeline=get_retrieval_pipeline(),
        top_k=request.top_k,
    )


@router.get("/mcp/tools")
async def list_mcp_tools():
    """Discover all tools exposed by the RAG MCP server."""
    client = RAGMCPClient()
    tools = await client.alist_tools()
    return {
        "count": len(tools),
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in tools
        ],
    }


@router.delete("/collection", dependencies=[Depends(require_admin_api_key)])
async def reset_collection():
    """Wipe the vector store and start fresh."""
    if is_read_only_demo():
        raise HTTPException(status_code=403, detail="Sample corpus is read-only in demo mode.")
    logger.warning("Collection reset requested")
    get_pipeline().reset()
    return {"message": "Collection wiped. All documents removed."}
