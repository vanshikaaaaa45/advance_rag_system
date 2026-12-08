"""
evaluation/tracing.py — Tracing status, token usage extraction, and cost estimation.
"""

import os
from typing import Any

from loguru import logger

# Price per 1M tokens (input, output) in USD; Groq free tier / local Ollama default to 0.0
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.0, 0.0),
    "openai/gpt-oss-20b": (0.0, 0.0),
    "qwen/qwen3.8-27b": (0.0, 0.0),
    "llama-3.3-70b-versatile": (0.0, 0.0),
    "llama-3.1-8b-instant": (0.0, 0.0),
    "llama3.1": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def get_tracing_status() -> dict[str, Any]:
    """Return active observability provider configuration without exposing secrets."""
    langsmith_enabled = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true" and bool(
        os.getenv("LANGCHAIN_API_KEY")
    )
    langfuse_enabled = bool(
        os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
    )
    return {
        "langsmith_enabled": langsmith_enabled,
        "langsmith_project": os.getenv("LANGCHAIN_PROJECT", "advanced-rag"),
        "langfuse_enabled": langfuse_enabled,
    }


def get_langchain_callbacks() -> list[Any]:
    """Build optional Langfuse callback handlers when configured in environment."""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []
    try:
        from langfuse.callback import CallbackHandler

        return [CallbackHandler()]
    except Exception as exc:
        logger.debug(f"Langfuse callback unavailable: {exc}")
        return []


def estimate_tokens(text: str) -> int:
    """Approximate token count (~4 chars/token) when provider usage metadata is absent."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def extract_token_usage(message: Any, prompt_text: str = "", answer_text: str = "") -> dict[str, Any]:
    """Extract measured usage_metadata from a LangChain AIMessage, or fall back to estimation."""
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict) and usage.get("total_tokens"):
        return {
            "prompt_tokens": int(usage.get("input_tokens", 0)),
            "completion_tokens": int(usage.get("output_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "token_source": "measured",
        }

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict) and token_usage.get("total_tokens"):
            return {
                "prompt_tokens": int(token_usage.get("prompt_tokens", 0)),
                "completion_tokens": int(token_usage.get("completion_tokens", 0)),
                "total_tokens": int(token_usage.get("total_tokens", 0)),
                "token_source": "measured",
            }

    p_tok = estimate_tokens(prompt_text)
    c_tok = estimate_tokens(answer_text)
    return {
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": p_tok + c_tok,
        "token_source": "estimated",
    }


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, model_name: str = "llama-3.3-70b-versatile") -> float:
    """Compute estimated USD cost from token counts and model pricing table."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_name, (0.0, 0.0))
    cost = (prompt_tokens / 1_000_000) * in_rate + (completion_tokens / 1_000_000) * out_rate
    return round(cost, 6)

