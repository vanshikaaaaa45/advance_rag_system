"""
evaluation/ragas_eval.py — RAGAS evaluation and structured LLM-as-a-judge scoring.
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import time
from typing import Optional

from datasets import Dataset
from langchain.schema import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger
from pydantic import BaseModel, Field
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from backend.agent.nodes import _invoke_structured
from backend.config import ROOT_DIR
from backend.ingestion.embedder import EmbeddingStore
from backend.llm import get_llm

DEFAULT_GOLDEN_DATASET_PATH = ROOT_DIR / "data" / "eval_dataset.json"
DEFAULT_EVAL_REPORT_PATH = ROOT_DIR / "logs" / "ragas_eval_report.json"


class JudgeVerdict(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0, description="Overall quality score from 0.0 to 1.0")
    correctness: bool = Field(..., description="Whether the answer aligns with ground_truth")
    groundedness: bool = Field(..., description="Whether claims stay grounded in retrieved contexts")
    reasoning: str = Field(default="", description="Short justification for the verdict")


LLM_JUDGE_PROMPT = ChatPromptTemplate.from_template(
    """You are an impartial LLM-as-a-judge evaluating a RAG system response.

Question: {question}
Ground Truth Reference: {ground_truth}
Retrieved Contexts:
{contexts}

System Answer:
{answer}

Score from 0.0 to 1.0 on factual correctness vs Ground Truth and groundedness in Retrieved Contexts.
Return JudgeVerdict JSON."""
)


def run_llm_judge(
    question: str,
    answer: str,
    ground_truth: str,
    contexts: list[str],
    llm=None,
) -> JudgeVerdict:
    """Evaluate a single Q&A output with a structured LLM-as-a-judge verdict."""
    active_llm = llm or get_llm(fast=True)
    ctx_block = "\n---\n".join(c[:500] for c in contexts) if contexts else "None"

    def _fallback(raw: str) -> JudgeVerdict:
        lowered = raw.lower()
        correct = "false" not in lowered
        return JudgeVerdict(
            score=0.8 if correct else 0.2,
            correctness=correct,
            groundedness=correct,
            reasoning="Parsed from text fallback",
        )

    return _invoke_structured(
        active_llm,
        LLM_JUDGE_PROMPT,
        {
            "question": question,
            "ground_truth": ground_truth,
            "contexts": ctx_block,
            "answer": answer,
        },
        JudgeVerdict,
        _fallback,
    )


def run_ragas_evaluation(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: Optional[list[str]] = None,
    llm=None,
    store: Optional[EmbeddingStore] = None,
) -> dict:
    """Run RAGAS metrics (faithfulness, answer_relevancy, context_precision, optional context_recall)."""
    logger.info(f"Running RAGAS evaluation on {len(questions)} samples...")

    eval_data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
    }
    if ground_truths:
        eval_data["ground_truth"] = ground_truths

    dataset = Dataset.from_dict(eval_data)

    try:
        active_llm = llm or get_llm(fast=True)
        ragas_llm = LangchainLLMWrapper(active_llm)

        active_store = store or EmbeddingStore()
        ragas_embeddings = LangchainEmbeddingsWrapper(active_store.embedding_model)

        metrics = [faithfulness, answer_relevancy, context_precision]
        metric_names = ["faithfulness", "answer_relevancy", "context_precision"]
        if ground_truths:
            metrics.append(context_recall)
            metric_names.append("context_recall")

        start = time.time()
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            raise_exceptions=False,
        )
        elapsed = time.time() - start

        result_df = result.to_pandas()
        scores: dict[str, float] = {}
        for metric_name in metric_names:
            if metric_name in result_df.columns:
                val = float(result_df[metric_name].mean())
                scores[metric_name] = round(val, 4) if not math.isnan(val) else 0.0

        logger.info(f"RAGAS evaluation complete in {elapsed:.1f}s: {scores}")
        return {
            "success": True,
            "scores": scores,
            "num_samples": len(questions),
            "elapsed_seconds": round(elapsed, 2),
            "per_sample": result_df.to_dict(orient="records"),
        }
    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e}")
        return {
            "success": False,
            "error": str(e),
            "scores": {},
            "num_samples": len(questions),
        }


def run_golden_evaluation(
    dataset_path: Path = DEFAULT_GOLDEN_DATASET_PATH,
    graph=None,
    judge_llm=None,
    include_ragas: bool = True,
    max_samples: Optional[int] = None,
    output_path: Optional[Path] = DEFAULT_EVAL_REPORT_PATH,
) -> dict:
    """
    Evaluate the LangGraph RAG pipeline over the golden dataset using
    LLM-as-a-judge and (optionally) RAGAS metrics.
    """
    from backend.agent.graph import get_graph

    if not dataset_path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {dataset_path}")

    dataset = json.loads(dataset_path.read_text())
    if max_samples is not None:
        dataset = dataset[:max_samples]

    active_graph = graph or get_graph()
    questions: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []
    ground_truths: list[str] = []
    judge_results: list[dict] = []

    for item in dataset:
        q = item["question"]
        gt = item["ground_truth"]
        state = {
            "question": q,
            "session_id": f"eval-{item.get('id', 'sample')}",
            "chat_history": "",
            "use_web_search": False,
            "retrieval_mode": "hybrid_rerank",
            "metadata_filter": None,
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
            "discovered_tools": [],
            "mcp_tool_calls": [],
        }
        final_state = active_graph.invoke(
            state,
            config={"configurable": {"thread_id": state["session_id"]}},
        )
        answer = final_state.get("answer", "")
        docs = final_state.get("documents", [])
        ctx_list = [d.page_content for d in docs]

        verdict = run_llm_judge(
            question=q,
            answer=answer,
            ground_truth=gt,
            contexts=ctx_list,
            llm=judge_llm,
        )

        questions.append(q)
        answers.append(answer)
        contexts.append(ctx_list)
        ground_truths.append(gt)
        judge_results.append(
            {
                "id": item.get("id", ""),
                "question": q,
                "score": verdict.score,
                "correctness": verdict.correctness,
                "groundedness": verdict.groundedness,
                "reasoning": verdict.reasoning,
            }
        )

    ragas_summary = (
        run_ragas_evaluation(
            questions=questions,
            answers=answers,
            contexts=contexts,
            ground_truths=ground_truths,
        )
        if include_ragas
        else {"success": True, "scores": {}, "num_samples": len(questions)}
    )

    avg_judge = round(statistics.mean(r["score"] for r in judge_results), 4) if judge_results else 0.0
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "num_samples": len(dataset),
        "avg_judge_score": avg_judge,
        "judge_pass_rate": round(
            sum(1 for r in judge_results if r["correctness"] and r["groundedness"]) / max(len(judge_results), 1),
            4,
        ),
        "ragas_scores": ragas_summary.get("scores", {}),
        "ragas_success": ragas_summary.get("success", False),
        "samples": judge_results,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2))
        logger.info(f"Saved golden evaluation report to {output_path}")

    return report


def evaluate_single(
    question: str,
    answer: str,
    context_docs: list[Document],
) -> dict:
    contexts = [[doc.page_content for doc in context_docs]]
    return run_ragas_evaluation(questions=[question], answers=[answer], contexts=contexts)


def load_saved_eval_report(output_path: Path = DEFAULT_EVAL_REPORT_PATH) -> Optional[dict]:
    if not output_path.exists():
        return None
    return json.loads(output_path.read_text())
