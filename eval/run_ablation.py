"""
eval/run_ablation.py — Reproducible ablation & retrieval regression runner.

Usage:
    # Retrieval-only benchmark (no LLM key needed):
    python -m eval.run_ablation --top-k 5

    # Full agentic + cross-family LLM-judged ablation:
    python -m eval.run_ablation --top-k 5 --with-llm
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from typing import Optional

from langchain.schema import Document
from loguru import logger

from backend.agent.graph import build_rag_graph
from backend.agent.nodes import AgentDependencies
from backend.ingestion.chunker import DocumentChunker
from backend.ingestion.loaders import MultiSourceLoader
from backend.retrieval.dense import DenseRetriever
from backend.retrieval.fusion import RRFFusion
from backend.retrieval.pipeline import RetrievalPipeline, VALID_RETRIEVAL_MODES
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.sparse import SparseRetriever
from eval.judge import get_judge_llm, judge_answer
from eval.metrics import (
    bootstrap_ci,
    is_abstention,
    score_citation_accuracy,
    score_retrieval_metrics,
)

EVAL_DIR = Path(__file__).parent
DEFAULT_QUESTIONS_PATH = EVAL_DIR / "questions.json"
DEFAULT_CORPUS_DIR = EVAL_DIR / "corpus"
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"
DEFAULT_BASELINE_PATH = EVAL_DIR / "baseline_retrieval.json"


class _InMemoryEvalStore:
    """Self-contained in-memory vector + chunk store for reproducible offline evals."""

    def __init__(self, chunks: list[Document], embedding_model):
        self._chunks = chunks
        self._embedding_model = embedding_model
        texts = [c.page_content for c in chunks]
        self._vectors = embedding_model.embed_documents(texts) if texts else []

    def count(self) -> int:
        return len(self._chunks)

    def get_all_documents(self, metadata_filter: Optional[dict] = None) -> list[Document]:
        if not metadata_filter:
            return list(self._chunks)
        return [
            d for d in self._chunks
            if all(d.metadata.get(k) == v for k, v in metadata_filter.items())
        ]

    def similarity_search(
        self,
        query: str,
        k: int = 10,
        metadata_filter: Optional[dict] = None,
    ) -> list[Document]:
        if not self._chunks:
            return []
        q_vec = self._embedding_model.embed_query(query)
        scored: list[tuple[Document, float]] = []
        for doc, vec in zip(self._chunks, self._vectors):
            if metadata_filter and not all(doc.metadata.get(mk) == mv for mk, mv in metadata_filter.items()):
                continue
            sim = sum(a * b for a, b in zip(q_vec, vec))
            scored.append((doc, float(sim)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            Document(
                page_content=d.page_content,
                metadata={**d.metadata, "similarity_score": round(s, 4), "rank": idx + 1},
            )
            for idx, (d, s) in enumerate(scored[:k])
        ]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int((len(ordered) - 1) * pct))
    return round(ordered[idx], 2)


def load_corpus_chunks(corpus_dir: Path) -> tuple[list[Document], list[str]]:
    """Load and chunk all available files in corpus_dir."""
    loader = MultiSourceLoader()
    chunker = DocumentChunker()
    chunks: list[Document] = []
    loaded_files: list[str] = []

    if not corpus_dir.exists():
        return chunks, loaded_files

    for path in sorted(corpus_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            docs = loader.load(str(path), source_type="auto")
            file_chunks = chunker.chunk(docs)
            chunks.extend(file_chunks)
            loaded_files.append(path.name)
        except Exception as exc:
            logger.warning(f"Skipping {path.name}: {exc}")

    return chunks, loaded_files


def build_eval_retrieval_pipeline(chunks: list[Document]) -> RetrievalPipeline:
    from backend.ingestion.embedder import EmbeddingStore

    embed_store = EmbeddingStore()
    mem_store = _InMemoryEvalStore(chunks, embed_store.embedding_model)
    return RetrievalPipeline(
        dense=DenseRetriever(store=mem_store),
        sparse=SparseRetriever(store=mem_store),
        fusion=RRFFusion(k=60),
        reranker=CrossEncoderReranker(),
    )


def run_retrieval_ablation(
    questions: list[dict],
    pipeline: RetrievalPipeline,
    top_k: int = 5,
) -> list[dict]:
    """Run all 4 retrieval modes and compute metrics + 95% bootstrap CIs."""
    answerable = [q for q in questions if q.get("category") != "unanswerable"]
    summaries: list[dict] = []

    for mode in VALID_RETRIEVAL_MODES:
        hits, recalls, mrrs, ndcgs, latencies = [], [], [], [], []
        per_category: dict[str, list[float]] = {}

        for item in answerable:
            res = pipeline.retrieve(query=item["question"], mode=mode, top_k=top_k)
            scores = score_retrieval_metrics(
                res.documents,
                gold_source=item.get("gold_source", ""),
                expected_terms=item.get("expected_terms", []),
                gold_span=item.get("gold_span", ""),
                k=top_k,
            )
            hits.append(scores["hit"])
            recalls.append(scores["recall"])
            mrrs.append(scores["mrr"])
            ndcgs.append(scores["ndcg"])
            latencies.append(res.total_ms)
            per_category.setdefault(item["category"], []).append(scores["hit"])

        summaries.append(
            {
                "mode": mode,
                "top_k": top_k,
                "num_queries": len(answerable),
                "hit_at_k": bootstrap_ci(hits),
                "recall_at_k": bootstrap_ci(recalls),
                "mrr_at_k": bootstrap_ci(mrrs),
                "ndcg_at_k": bootstrap_ci(ndcgs),
                "latency_ms": {
                    "avg": round(statistics.mean(latencies), 2) if latencies else 0.0,
                    "p50": _percentile(latencies, 0.50),
                    "p95": _percentile(latencies, 0.95),
                },
                "hit_by_category": {
                    cat: round(statistics.mean(vals), 4)
                    for cat, vals in sorted(per_category.items())
                },
            }
        )

    return summaries


def run_agent_ablations(
    questions: list[dict],
    pipeline: RetrievalPipeline,
    top_k: int = 5,
    max_questions: Optional[int] = None,
) -> list[dict]:
    """Run HyDE on/off and Self-RAG on/off ablations with cross-family LLM judge."""
    subset = questions[:max_questions] if max_questions else questions
    judge_llm = get_judge_llm()
    configs = [
        {"name": "hybrid_rerank_hyde_off_selfrag_off", "hyde": False, "self_rag": False},
        {"name": "hybrid_rerank_hyde_on_selfrag_off", "hyde": True, "self_rag": False},
        {"name": "hybrid_rerank_hyde_on_selfrag_on", "hyde": True, "self_rag": True},
    ]

    deps = AgentDependencies(retrieval_pipeline=pipeline)
    graph = build_rag_graph(deps=deps)
    results: list[dict] = []

    for cfg in configs:
        judge_scores, citation_accs, unanswerable_ok = [], [], []
        latencies, total_tokens, total_cost = [], 0, 0.0

        for item in subset:
            t0 = time.perf_counter()
            state = {
                "question": item["question"],
                "session_id": f"eval-{cfg['name']}-{item['id']}",
                "chat_history": "",
                "use_web_search": False,
                "retrieval_mode": "hybrid_rerank",
                "route": "vectorstore",
                "needs_hyde": cfg["hyde"],
                "rewrite_count": 0 if cfg["self_rag"] else 99,
                "generation_count": 0 if cfg["self_rag"] else 99,
                "tried_queries": [],
                "documents": [],
                "citations": [],
                "nodes_visited": [],
                "step_timings_ms": {},
                "retrieval_timings_ms": {},
            }
            out = graph.invoke(state, config={"configurable": {"thread_id": state["session_id"]}})
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            latencies.append(elapsed_ms)

            usage = out.get("token_usage") or {}
            total_tokens += int(usage.get("total_tokens", 0))
            total_cost += float(usage.get("estimated_cost_usd", 0.0))

            answer = out.get("answer", "")
            citations = out.get("citations") or []

            if item["category"] == "unanswerable":
                unanswerable_ok.append(1.0 if is_abstention(answer) else 0.0)
            else:
                verdict = judge_answer(
                    question=item["question"],
                    answer=answer,
                    ground_truth=item["ground_truth"],
                    contexts=[d.page_content for d in out.get("documents", [])],
                    llm=judge_llm,
                )
                judge_scores.append(verdict.score)
                citation_accs.append(
                    score_citation_accuracy(answer, citations, item.get("gold_source", ""))
                )

        results.append(
            {
                "config": cfg["name"],
                "hyde": cfg["hyde"],
                "self_rag": cfg["self_rag"],
                "num_questions": len(subset),
                "judge_score": bootstrap_ci(judge_scores),
                "citation_accuracy": bootstrap_ci(citation_accs),
                "unanswerable_handling_rate": bootstrap_ci(unanswerable_ok),
                "latency_ms": {
                    "avg": round(statistics.mean(latencies), 2) if latencies else 0.0,
                    "p50": _percentile(latencies, 0.50),
                    "p95": _percentile(latencies, 0.95),
                },
                "total_tokens": total_tokens,
                "estimated_cost_usd": round(total_cost, 6),
            }
        )

    return results


def render_markdown_table(report: dict) -> str:
    """Generate a clean markdown results table from the raw JSON report."""
    lines = [
        f"# Evaluation Results ({report['generated_at']})",
        "",
        f"- Corpus files loaded: {len(report['corpus_files'])} ({', '.join(report['corpus_files'])})",
        f"- Questions evaluated: {report['num_questions']} | Top-K: {report['top_k']}",
        "",
        "## Retrieval Ablation (with 95% Bootstrap CI)",
        "",
        "| Mode | Hit@K (95% CI) | Recall@K (95% CI) | MRR@K (95% CI) | nDCG@K (95% CI) | Avg Latency (ms) | P95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in report.get("retrieval_ablation", []):
        def _fmt(ci_dict: dict) -> str:
            return f"{ci_dict['mean']:.3f} [{ci_dict['ci_low']:.3f}, {ci_dict['ci_high']:.3f}]"

        lines.append(
            f"| `{s['mode']}` | {_fmt(s['hit_at_k'])} | {_fmt(s['recall_at_k'])} | "
            f"{_fmt(s['mrr_at_k'])} | {_fmt(s['ndcg_at_k'])} | "
            f"{s['latency_ms']['avg']:.1f} | {s['latency_ms']['p95']:.1f} |"
        )

    agent_runs = report.get("agent_ablation")
    if agent_runs:
        lines.extend(
            [
                "",
                "## Agentic Ablation (HyDE / Self-RAG, Cross-Family Judge)",
                "",
                "| Config | Judge Score (95% CI) | Citation Acc | Unanswerable Rate | Avg Latency (ms) | Tokens | Cost (USD) |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for a in agent_runs:
            j = a["judge_score"]
            c = a["citation_accuracy"]
            u = a["unanswerable_handling_rate"]
            lines.append(
                f"| `{a['config']}` | {j['mean']:.3f} [{j['ci_low']:.3f}, {j['ci_high']:.3f}] | "
                f"{c['mean']:.3f} | {u['mean']:.3f} | {a['latency_ms']['avg']:.1f} | "
                f"{a['total_tokens']} | ${a['estimated_cost_usd']:.4f} |"
            )
    else:
        lines.extend(
            [
                "",
                "## Agentic Ablation (LLM-Judged)",
                "",
                "Status: **NOT RUN** (no LLM API key / offline environment). Run with:",
                "```bash",
                "python -m eval.download_corpus && python -m eval.run_ablation --top-k 5 --with-llm",
                "```",
            ]
        )

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Run TraceRAG evaluation & ablation suite.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--max-llm-questions", type=int, default=None)
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    chunks, loaded_files = load_corpus_chunks(args.corpus_dir)
    if not chunks:
        raise RuntimeError(f"No chunks loaded from {args.corpus_dir}. Run `python -m eval.download_corpus` first.")

    # Filter questions to those whose gold_source is in loaded_files (or unanswerable)
    loaded_set = set(loaded_files)
    active_questions = [
        q for q in questions
        if q.get("category") == "unanswerable" or q.get("gold_source") in loaded_set
    ]

    pipeline = build_eval_retrieval_pipeline(chunks)
    retrieval_ablation = run_retrieval_ablation(active_questions, pipeline, top_k=args.top_k)

    agent_ablation = None
    if args.with_llm:
        agent_ablation = run_agent_ablations(
            active_questions,
            pipeline,
            top_k=args.top_k,
            max_questions=args.max_llm_questions,
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "top_k": args.top_k,
        "corpus_files": loaded_files,
        "num_questions": len(active_questions),
        "retrieval_ablation": retrieval_ablation,
        "agent_ablation": agent_ablation,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "ablation_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    md = render_markdown_table(report)
    (args.results_dir / "results_table.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
