# Production Deployment & Observability Policy

## Containerization Standards
Every production RAG service must run as separate FastAPI backend (port 8000) and Streamlit frontend (port 8501) containers connected via an internal Docker Compose network. Persistent volumes must mount chroma_db, data, and logs.

## Evaluation & CI Gates
Pull requests must pass automated pytest regression tests before merge. Retrieval HitRate@5 must remain at or above 0.85 on the golden benchmark dataset.

## Tracing & Cost Governance
All LLM calls must log prompt_tokens, completion_tokens, total_tokens, and step latency in logs/query_log.jsonl, with optional LangSmith or Langfuse trace propagation enabled via environment variables.

