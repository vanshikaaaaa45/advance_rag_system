import json
from pathlib import Path

from langchain.schema import Document
import pytest

from eval.judge import assert_different_model_family, infer_model_family
from eval.metrics import (
    bootstrap_ci,
    is_abstention,
    score_citation_accuracy,
    score_retrieval_metrics,
)
from eval.run_ablation import (
    build_eval_retrieval_pipeline,
    load_corpus_chunks,
    run_retrieval_ablation,
)


def test_eval_questions_schema_and_categories():
    questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    assert len(questions) >= 60
    categories = {q["category"] for q in questions}
    assert categories == {"exact_keyword", "paraphrase", "multi_hop", "table_csv", "unanswerable"}

    for q in questions:
        assert q["id"]
        assert q["question"]
        assert q["ground_truth"]
        if q["category"] != "unanswerable":
            assert q["gold_source"]
            assert q["gold_span"]


def test_metrics_and_bootstrap_ci():
    docs = [
        Document(page_content="unrelated text", metadata={"source": "other.md"}),
        Document(page_content="HTTP 429 Too Many Requests RFC6585", metadata={"source": "http_status_codes_reference.csv"}),
    ]
    scores = score_retrieval_metrics(
        docs,
        gold_source="http_status_codes_reference.csv",
        expected_terms=["429", "RFC6585"],
        k=5,
    )
    assert scores["hit"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["mrr"] == 0.5
    assert 0.0 < scores["ndcg"] <= 1.0

    ci = bootstrap_ci([1.0, 1.0, 0.5, 1.0, 0.0], n_boot=200)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    assert is_abstention("I don't have enough information in the provided documents.")
    assert not is_abstention("The status code is 429.")

    acc = score_citation_accuracy(
        "It returns 429 [Source 1].",
        [{"source_index": 1, "source": "http_status_codes_reference.csv"}],
        "http_status_codes_reference.csv",
    )
    assert acc == 1.0


def test_cross_family_judge_enforcement():
    assert infer_model_family("openai/gpt-oss-120b") == "gpt-oss"
    assert infer_model_family("llama-3.3-70b-versatile") == "llama"
    assert infer_model_family("claude-3-5-haiku-latest") == "anthropic"

    assert_different_model_family("openai/gpt-oss-120b", "llama-3.3-70b-versatile")
    with pytest.raises(ValueError):
        assert_different_model_family("llama-3.3-70b-versatile", "llama-3.1-8b-instant")


def test_ci_retrieval_regression_gate_offline():
    baseline = json.loads(Path("eval/baseline_retrieval.json").read_text(encoding="utf-8"))
    questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    chunks, loaded_files = load_corpus_chunks(Path("eval/corpus"))
    assert chunks, "eval/corpus must contain at least http_status_codes_reference.csv"

    loaded_set = set(loaded_files)
    active_questions = [
        q for q in questions
        if q.get("category") == "unanswerable" or q.get("gold_source") in loaded_set
    ]
    pipeline = build_eval_retrieval_pipeline(chunks)
    summaries = run_retrieval_ablation(active_questions, pipeline, top_k=baseline["top_k"])
    by_mode = {s["mode"]: s for s in summaries}

    for mode, thresh in baseline["thresholds"].items():
        actual = by_mode[mode]
        if "min_hit_at_k" in thresh:
            assert actual["hit_at_k"]["mean"] >= thresh["min_hit_at_k"]
        if "min_recall_at_k" in thresh:
            assert actual["recall_at_k"]["mean"] >= thresh["min_recall_at_k"]
        if "min_mrr_at_k" in thresh:
            assert actual["mrr_at_k"]["mean"] >= thresh["min_mrr_at_k"]
        if "min_ndcg_at_k" in thresh:
            assert actual["ndcg_at_k"]["mean"] >= thresh["min_ndcg_at_k"]
