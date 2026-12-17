# Multi-stage Dockerfile for TraceRAG
# Targets:
#   - backend:  FastAPI service (port 8000)
#   - frontend: Streamlit UI (port 8501)
#   - hf:       HuggingFace Spaces standalone app (default final stage, port 7860)

FROM python:3.11-slim AS base
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONPATH=/app

FROM base AS backend
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./backend
COPY data ./data
RUN mkdir -p logs chroma_db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS frontend
RUN pip install --no-cache-dir streamlit==1.38.0 requests==2.32.3 pandas
COPY frontend ./frontend
ENV STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0"]

FROM base AS hf
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p logs data chroma_db
EXPOSE 7860
ENV READ_ONLY_DEMO=true \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
CMD ["streamlit", "run", "frontend/app_hf.py", "--server.port=7860", "--server.address=0.0.0.0"]
