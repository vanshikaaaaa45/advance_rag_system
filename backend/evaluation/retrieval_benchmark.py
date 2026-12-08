"""
evaluation/retrieval_benchmark.py — Side-by-side retrieval strategy benchmark.

Compares dense, sparse (BM25), hybrid (RRF), and hybrid_rerank (RRF + Cross-Encoder)
over the exact same test queries and records HitRate@K, MRR@K, Recall@K, and latency.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from typing import Optional

from langchain.schema import Document
from loguru import logger

from backend.config import ROOT_DIR
from backend.retrieval.pipeline import (
    RetrievalMode,
    RetrievalPipeline,
    VALID_RETRIEVAL_MODES,
)

DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "retrieval_eval_sample.json"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "logs" / "retrieval_benchmark.json"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int((len(ordered) - 1) * pct))
    return round(ordered[idx], 2)


def _doc_matches_target(doc: Document, expected_source: Optional[str], expected_terms: list[str]) -> bool:
    """A retrieved chunk counts as relevant if source matches (when specified) and any expected term matches."""
    if expected_source:
        actual_source = str(doc.metadata.get("source", ""))
        if expected_source not in actual_source:
            return False

    text_lower = doc.page_content.lower()
    if not expected_terms:
        return bool(expected_source)
    return any(term.lower() in text_lower for term in expected_terms)


def score_retrieval_case(
    docs: list[Document],
    expected_source: Optional[str],
    expected_terms: list[str],
) -> dict[str, float]:
    """Compute HitRate@K, MRR@K, and Term Recall@K for one query."""
    if not docs:
        return {"hit": 0.0, "mrr": 0.0, "term_recall": 0.0}

    first_relevant_rank: Optional[int] = None
    matched_terms: set[str] = set()

    for rank, doc in enumerate(docs, start=1):
        if first_relevant_rank is None and _doc_matches_target(doc, expected_source, expected_terms):
            first_relevant_rank = rank
        text_lower = doc.page_content.lower()
        for term in expected_terms:
            if term.lower() in text_lower:
                matched_terms.add(term.lower())

    hit = 1.0 if first_relevant_rank is not None else 0.0
    mrr = round(1.0 / first_relevant_rank, 4) if first_relevant_rank else 0.0
    term_recall = round(len(matched_terms) / len(expected_terms), 4) if expected_terms else hit
    return {"hit": hit, "mrr": mrr, "term_recall": term_recall}


def run_retrieval_benchmark(
    dataset: list[dict],
    pipeline: Optional[RetrievalPipeline] = None,
    modes: tuple[RetrievalMode, ...] = VALID_RETRIEVAL_MODES,
    top_k: int = 5,
    output_path: Optional[Path] = DEFAULT_OUTPUT_PATH,
) -> dict:
    """Run all configured retrieval strategies on the same dataset and aggregate real metrics."""
    if not dataset:
        raise ValueError("Benchmark dataset is empty")

    pipeline = pipeline or RetrievalPipeline()
    strategies_summary: list[dict] = []

    for mode in modes:
        hits: list[float] = []
        mrrs: list[float] = []
        recalls: list[float] = []
        latencies: list[float] = []

        for item in dataset:
            query = item["question"]
            expected_source = item.get("expected_source")
            expected_terms = item.get("expected_terms", [])
            metadata_filter = item.get("metadata_filter")

            result = pipeline.retrieve(
                query=query,
                mode=mode,
                top_k=top_k,
                metadata_filter=metadata_filter,
            )
            metrics = score_retrieval_case(result.documents, expected_source, expected_terms)
            hits.append(metrics["hit"])
            mrrs.append(metrics["mrr"])
            recalls.append(metrics["term_recall"])
            latencies.append(result.total_ms)

        strategies_summary.append(
            {
                "mode": mode,
                "top_k": top_k,
                "num_queries": len(dataset),
                "hit_rate_at_k": round(statistics.mean(hits), 4),
                "mrr_at_k": round(statistics.mean(mrrs), 4),
                "term_recall_at_k": round(statistics.mean(recalls), 4),
                "avg_latency_ms": round(statistics.mean(latencies), 2),
                "p50_latency_ms": _percentile(latencies, 0.50),
                "p95_latency_ms": _percentile(latencies, 0.95),
            }
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "num_queries": len(dataset),
        "strategies": strategies_summary,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2))
        logger.info(f"Saved retrieval benchmark report to {output_path}")

    return report


def load_saved_benchmark(output_path: Path = DEFAULT_OUTPUT_PATH) -> Optional[dict]:
    if not output_path.exists():
        return None
    return json.loads(output_path.read_text())


def main():
    import argparse
    import tempfile

    from backend.ingestion.chunker import DocumentChunker
    from backend.ingestion.embedder import EmbeddingStore
    from backend.ingestion.loaders import MultiSourceLoader
    from backend.retrieval.dense import DenseRetriever
    from backend.retrieval.sparse import SparseRetriever

    parser = argparse.ArgumentParser(description="Run 4-strategy retrieval benchmark")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run in an isolated temp ChromaDB using data/sample_docs and data/retrieval_eval_sample.json",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_PATH))
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = ROOT_DIR / dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    dataset = json.loads(dataset_path.read_text())
    sample_docs_dir = ROOT_DIR / "data" / "sample_docs"

    if args.sample:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = EmbeddingStore(persist_dir=Path(tmp_dir), collection_name="sample_benchmark")
            loader = MultiSourceLoader()
            chunker = DocumentChunker()
            for file_path in sorted(sample_docs_dir.iterdir()):
                if file_path.is_file():
                    docs = loader.load(str(file_path), source_type="auto")
                    store.add_documents(chunker.chunk(docs))

            pipeline = RetrievalPipeline(
                dense=DenseRetriever(store=store),
                sparse=SparseRetriever(store=store),
            )
            report = run_retrieval_benchmark(
                dataset=dataset,
                pipeline=pipeline,
                top_k=args.top_k,
            )
    else:
        store = EmbeddingStore()
        if store.count() == 0 and sample_docs_dir.exists():
            loader = MultiSourceLoader()
            chunker = DocumentChunker()
            for file_path in sorted(sample_docs_dir.iterdir()):
                if file_path.is_file():
                    docs = loader.load(str(file_path), source_type="auto")
                    store.add_documents(chunker.chunk(docs))
        report = run_retrieval_benchmark(
            dataset=dataset,
            pipeline=RetrievalPipeline(),
            top_k=args.top_k,
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
