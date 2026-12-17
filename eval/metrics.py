"""
eval/metrics.py — Retrieval & Answer evaluation metrics with bootstrap confidence intervals.
"""

import math
import random
import re
from typing import Optional

from langchain.schema import Document

_CITATION_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)
_ABSTENTION_PHRASES = (
    "i don't have enough information",
    "i do not have enough information",
    "couldn't find relevant information",
    "could not find relevant information",
    "not mentioned in the provided",
    "cannot answer this",
    "no relevant documents",
    "insufficient information",
)


def bootstrap_ci(
    values: list[float],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap confidence interval for small-N evals."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    n = len(values)
    mean_val = sum(values) / n
    if n == 1:
        return {"mean": round(mean_val, 4), "ci_low": round(mean_val, 4), "ci_high": round(mean_val, 4), "n": 1}

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - ci) / 2.0
    low_idx = max(0, int(alpha * n_boot))
    high_idx = min(n_boot - 1, int((1.0 - alpha) * n_boot))
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(means[low_idx], 4),
        "ci_high": round(means[high_idx], 4),
        "n": n,
    }


def _is_doc_relevant(
    doc: Document,
    gold_source: str,
    expected_terms: list[str],
    gold_span: str = "",
) -> bool:
    if gold_source:
        actual_source = str(doc.metadata.get("source", ""))
        if gold_source not in actual_source:
            return False
    text_lower = doc.page_content.lower()
    if expected_terms:
        return any(t.lower() in text_lower for t in expected_terms)
    if gold_span:
        words = [w for w in re.findall(r"[a-z0-9_]+", gold_span.lower()) if len(w) > 3]
        if words:
            overlap = sum(1 for w in words if w in text_lower) / len(words)
            return overlap >= 0.4
    return bool(gold_source)


def score_retrieval_metrics(
    docs: list[Document],
    gold_source: str,
    expected_terms: list[str],
    gold_span: str = "",
    k: Optional[int] = None,
) -> dict[str, float]:
    """Compute hit@k, recall@k (term recall), MRR@k, and nDCG@k for one query."""
    window = docs[:k] if k else docs
    if not window:
        return {"hit": 0.0, "recall": 0.0, "mrr": 0.0, "ndcg": 0.0}

    rels: list[int] = []
    matched_terms: set[str] = set()
    first_rank: Optional[int] = None

    for idx, doc in enumerate(window, start=1):
        rel = 1 if _is_doc_relevant(doc, gold_source, expected_terms, gold_span) else 0
        rels.append(rel)
        if rel == 1 and first_rank is None:
            first_rank = idx
        text_lower = doc.page_content.lower()
        for term in expected_terms:
            if term.lower() in text_lower:
                matched_terms.add(term.lower())

    hit = 1.0 if first_rank is not None else 0.0
    mrr = (1.0 / first_rank) if first_rank is not None else 0.0
    recall = (len(matched_terms) / len(expected_terms)) if expected_terms else hit

    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(rels, start=1))
    ideal_rels = sorted(rels, reverse=True)
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "hit": round(hit, 4),
        "recall": round(recall, 4),
        "mrr": round(mrr, 4),
        "ndcg": round(ndcg, 4),
    }


def is_abstention(answer: str) -> bool:
    """Return True if the model properly abstained on an unanswerable question."""
    lowered = (answer or "").strip().lower()
    return any(phrase in lowered for phrase in _ABSTENTION_PHRASES)


def score_citation_accuracy(answer: str, citations: list[dict], gold_source: str) -> float:
    """
    Measure whether inline [Source N] citations in the answer resolve to valid
    retrieved citations and (when gold_source is known) point to the gold source.
    """
    if not gold_source:
        return 1.0 if not _CITATION_RE.findall(answer or "") else 0.0
    cited_indices = [int(m) for m in _CITATION_RE.findall(answer or "")]
    if not cited_indices:
        return 0.0
    by_idx = {int(c.get("source_index", -1)): str(c.get("source", "")) for c in citations}
    valid = [1.0 if (idx in by_idx and gold_source in by_idx[idx]) else 0.0 for idx in cited_indices]
    return round(sum(valid) / len(valid), 4)
