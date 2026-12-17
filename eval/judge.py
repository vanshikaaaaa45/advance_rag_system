"""
eval/judge.py — Cross-family LLM-as-a-judge configuration for independent answer evaluation.

Ensures the judge model belongs to a DIFFERENT model family than the generator
(e.g., generator=openai/gpt-oss-120b or llama-3.3-70b-versatile vs judge=claude-3-5-haiku-latest or gpt-4o-mini).
"""

import os
from typing import Optional

from backend.config import GROQ_MODEL, LLM_PROVIDER, OLLAMA_MODEL
from backend.evaluation.ragas_eval import JudgeVerdict, run_llm_judge


def infer_model_family(model_name: str) -> str:
    lowered = (model_name or "").strip().lower()
    if "claude" in lowered or "anthropic" in lowered:
        return "anthropic"
    if "gpt-oss" in lowered:
        return "gpt-oss"
    if "gpt-" in lowered or lowered.startswith("o1") or lowered.startswith("o3"):
        return "openai"
    if "llama" in lowered:
        return "llama"
    if "gemini" in lowered:
        return "google"
    if "qwen" in lowered:
        return "qwen"
    if "mistral" in lowered or "mixtral" in lowered:
        return "mistral"
    return lowered.split("/")[0] or "unknown"


def get_generator_model_name() -> str:
    return GROQ_MODEL if LLM_PROVIDER == "groq" else OLLAMA_MODEL


def assert_different_model_family(generator_model: str, judge_model: str) -> None:
    gen_family = infer_model_family(generator_model)
    judge_family = infer_model_family(judge_model)
    if gen_family == judge_family:
        raise ValueError(
            f"Judge model '{judge_model}' (family={judge_family}) must be from a DIFFERENT "
            f"model family than generator '{generator_model}' (family={gen_family})."
        )


def get_judge_llm(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
):
    """
    Build an independent judge LLM from a different model family than the generator.
    Reads EVAL_JUDGE_PROVIDER and EVAL_JUDGE_MODEL from env if not passed explicitly.
    """
    active_provider = (provider or os.getenv("EVAL_JUDGE_PROVIDER", "groq")).strip().lower()
    default_model = (
        "llama-3.3-70b-versatile"
        if infer_model_family(get_generator_model_name()) != "llama"
        else "qwen/qwen3-32b"
    )
    active_model = (model_name or os.getenv("EVAL_JUDGE_MODEL", default_model)).strip()

    assert_different_model_family(get_generator_model_name(), active_model)

    if active_provider == "groq":
        from langchain_groq import ChatGroq

        api_key = os.getenv("EVAL_JUDGE_API_KEY") or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY or EVAL_JUDGE_API_KEY is required for Groq judge.")
        return ChatGroq(api_key=api_key, model_name=active_model, temperature=0.0, max_tokens=512)

    if active_provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("EVAL_JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY or EVAL_JUDGE_API_KEY is required for OpenAI judge.")
        return ChatOpenAI(api_key=api_key, model=active_model, temperature=0.0)

    if active_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        api_key = os.getenv("EVAL_JUDGE_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY or EVAL_JUDGE_API_KEY is required for Anthropic judge.")
        return ChatAnthropic(api_key=api_key, model=active_model, temperature=0.0)

    raise ValueError(f"Unsupported EVAL_JUDGE_PROVIDER: {active_provider}")


def judge_answer(
    question: str,
    answer: str,
    ground_truth: str,
    contexts: list[str],
    llm=None,
) -> JudgeVerdict:
    active_llm = llm or get_judge_llm()
    return run_llm_judge(
        question=question,
        answer=answer,
        ground_truth=ground_truth,
        contexts=contexts,
        llm=active_llm,
    )
