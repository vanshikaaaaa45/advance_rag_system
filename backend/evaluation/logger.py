"""
evaluation/logger.py — Query logging, token/cost tracking, and metrics aggregation.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import time
from typing import Optional

from loguru import logger


class QueryLogger:
    """Tracks query latency, token usage, cost, citations, and evaluation metrics."""

    _instance = None

    def __new__(cls, log_file: Optional[Path] = None):
        if log_file is not None:
            inst = super().__new__(cls)
            inst._initialized = False
            return inst
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, log_file: Optional[Path] = None):
        if self._initialized:
            return

        self._logs: list[dict] = []
        self._log_file = log_file or Path("logs/query_log.jsonl")
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        self._load_from_file()
        self._initialized = True
        logger.info(f"QueryLogger initialized with {len(self._logs)} existing records")

    def log_query(
        self,
        question: str,
        answer: str,
        route: str,
        latency_ms: float,
        num_docs: int,
        rewrite_count: int = 0,
        ragas_scores: Optional[dict] = None,
        step_timings: Optional[dict] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: Optional[int] = None,
        estimated_cost_usd: float = 0.0,
        sources_used: Optional[list[str]] = None,
        judge_score: Optional[float] = None,
    ):
        computed_total = (
            total_tokens if total_tokens is not None else prompt_tokens + completion_tokens
        )
        record = {
            "timestamp": time.time(),
            "question": question[:200],
            "answer_length": len(answer),
            "route": route,
            "latency_ms": round(latency_ms, 1),
            "num_docs_retrieved": num_docs,
            "rewrite_count": rewrite_count,
            "ragas_scores": ragas_scores or {},
            "step_timings": step_timings or {},
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(computed_total),
            "estimated_cost_usd": round(float(estimated_cost_usd), 6),
            "sources_used": list(sources_used or []),
            "judge_score": judge_score,
        }

        self._logs.append(record)
        self._append_to_file(record)

    def get_summary_metrics(self) -> dict:
        if not self._logs:
            return self._empty_metrics()

        latencies = [r["latency_ms"] for r in self._logs]
        latencies_sorted = sorted(latencies)
        n = len(latencies_sorted)
        p50 = latencies_sorted[n // 2]
        p99 = latencies_sorted[min(n - 1, int(n * 0.99))]

        route_counts: dict[str, int] = defaultdict(int)
        source_counter: Counter[str] = Counter()
        for r in self._logs:
            route_counts[r.get("route", "unknown")] += 1
            for src in r.get("sources_used", []):
                if src:
                    source_counter[src] += 1

        evaluated = [r for r in self._logs if r.get("ragas_scores")]
        avg_faithfulness = (
            statistics.mean(r["ragas_scores"].get("faithfulness", 0.0) for r in evaluated)
            if evaluated
            else 0.0
        )
        avg_relevancy = (
            statistics.mean(r["ragas_scores"].get("answer_relevancy", 0.0) for r in evaluated)
            if evaluated
            else 0.0
        )
        avg_precision = (
            statistics.mean(r["ragas_scores"].get("context_precision", 0.0) for r in evaluated)
            if evaluated
            else 0.0
        )

        judged = [r["judge_score"] for r in self._logs if r.get("judge_score") is not None]
        avg_judge_score = statistics.mean(judged) if judged else 0.0

        rewrites = [r for r in self._logs if r.get("rewrite_count", 0) > 0]
        rewrite_rate = len(rewrites) / len(self._logs)

        total_tokens = sum(int(r.get("total_tokens", 0)) for r in self._logs)
        total_cost = sum(float(r.get("estimated_cost_usd", 0.0)) for r in self._logs)

        step_totals: dict[str, list[float]] = defaultdict(list)
        for r in self._logs:
            for step_name, ms in (r.get("step_timings") or {}).items():
                if isinstance(ms, (int, float)):
                    step_totals[step_name].append(float(ms))
        avg_step_timings = {
            step_name: round(statistics.mean(vals), 2)
            for step_name, vals in step_totals.items()
            if vals
        }

        return {
            "total_queries": len(self._logs),
            "avg_latency_ms": round(statistics.mean(latencies), 1),
            "p50_latency_ms": round(p50, 1),
            "p99_latency_ms": round(p99, 1),
            "min_latency_ms": round(min(latencies), 1),
            "max_latency_ms": round(max(latencies), 1),
            "route_distribution": dict(route_counts),
            "avg_faithfulness": round(avg_faithfulness, 4),
            "avg_answer_relevancy": round(avg_relevancy, 4),
            "avg_context_precision": round(avg_precision, 4),
            "avg_judge_score": round(avg_judge_score, 4),
            "evaluated_queries": len(evaluated),
            "rewrite_rate": round(rewrite_rate, 3),
            "total_tokens": total_tokens,
            "avg_tokens_per_query": round(total_tokens / len(self._logs), 1),
            "total_estimated_cost_usd": round(total_cost, 6),
            "avg_step_timings_ms": avg_step_timings,
            "top_sources": [src for src, _ in source_counter.most_common(5)],
            "recent_queries": [
                {
                    "question": r["question"][:80],
                    "latency_ms": r["latency_ms"],
                    "route": r["route"],
                    "total_tokens": r.get("total_tokens", 0),
                    "ragas": r.get("ragas_scores", {}),
                }
                for r in self._logs[-10:]
            ],
        }

    def get_latency_history(self, last_n: int = 50) -> list[dict]:
        recent = self._logs[-last_n:]
        return [
            {
                "index": i,
                "latency_ms": r["latency_ms"],
                "route": r.get("route", "unknown"),
                "total_tokens": r.get("total_tokens", 0),
            }
            for i, r in enumerate(recent)
        ]

    def _empty_metrics(self) -> dict:
        return {
            "total_queries": 0,
            "avg_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
            "min_latency_ms": 0.0,
            "max_latency_ms": 0.0,
            "route_distribution": {},
            "avg_faithfulness": 0.0,
            "avg_answer_relevancy": 0.0,
            "avg_context_precision": 0.0,
            "avg_judge_score": 0.0,
            "evaluated_queries": 0,
            "rewrite_rate": 0.0,
            "total_tokens": 0,
            "avg_tokens_per_query": 0.0,
            "total_estimated_cost_usd": 0.0,
            "avg_step_timings_ms": {},
            "top_sources": [],
            "recent_queries": [],
        }

    def _append_to_file(self, record: dict):
        try:
            with open(self._log_file, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            logger.error(f"Failed to write log: {e}")

    def _load_from_file(self):
        if not self._log_file.exists():
            return
        try:
            with open(self._log_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self._logs.append(json.loads(line))
        except Exception as e:
            logger.error(f"Failed to load logs: {e}")


query_logger = QueryLogger()
