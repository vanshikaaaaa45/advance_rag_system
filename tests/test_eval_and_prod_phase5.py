import json
from pathlib import Path

from fastapi.testclient import TestClient
from langchain.schema import Document
from langchain_core.messages import AIMessage

from backend.api import routes
from backend.api.main import app
from backend.evaluation.logger import QueryLogger
from backend.evaluation.ragas_eval import run_golden_evaluation, run_llm_judge
from backend.evaluation.retrieval_benchmark import run_retrieval_benchmark
from backend.evaluation.tracing import estimate_cost_usd, extract_token_usage, get_tracing_status
from backend.ingestion.chunker import DocumentChunker
from backend.ingestion.loaders import MultiSourceLoader
from backend.retrieval.dense import DenseRetriever
from backend.retrieval.fusion import RRFFusion
from backend.retrieval.pipeline import RetrievalPipeline
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.sparse import SparseRetriever
from tests.test_agentic_phase3 import ScriptedChatModel
from tests.test_retrieval_phase2 import InMemoryRetrievalStore


def test_golden_dataset_schema_and_coverage():
    dataset_path = Path("data/eval_dataset.json")
    assert dataset_path.exists()
    data = json.loads(dataset_path.read_text())
    assert len(data) >= 12
    for row in data:
        assert row["id"]
        assert row["question"]
        assert row["ground_truth"]
        assert row["expected_source"]
        assert len(row["expected_terms"]) >= 2


def test_retrieval_regression_gate_on_sample_corpus(tmp_path: Path):
    loader = MultiSourceLoader()
    chunker = DocumentChunker()
    all_chunks: list[Document] = []
    for file_path in sorted(Path("data/sample_docs").iterdir()):
        if file_path.is_file():
            docs = loader.load(str(file_path), source_type="auto")
            all_chunks.extend(chunker.chunk(docs))

    store = InMemoryRetrievalStore(all_chunks)
    pipeline = RetrievalPipeline(
        dense=DenseRetriever(store=store),
        sparse=SparseRetriever(store=store),
        fusion=RRFFusion(k=60),
        reranker=CrossEncoderReranker(),
    )

    dataset = json.loads(Path("data/retrieval_eval_sample.json").read_text())
    report = run_retrieval_benchmark(
        dataset=dataset,
        pipeline=pipeline,
        top_k=3,
        output_path=tmp_path / "ci_bench.json",
    )

    hybrid_rerank = next(s for s in report["strategies"] if s["mode"] == "hybrid_rerank")
    assert hybrid_rerank["hit_rate_at_k"] >= 0.85
    assert hybrid_rerank["mrr_at_k"] >= 0.80


def test_llm_judge_and_golden_eval_pipeline(tmp_path: Path):
    fake_judge = ScriptedChatModel(
        messages=iter([
            AIMessage(
                content=json.dumps(
                    {
                        "score": 0.92,
                        "correctness": True,
                        "groundedness": True,
                        "reasoning": "Matches ground truth and retrieved context.",
                    }
                )
            )
        ]),
        observed_prompts=[],
    )
    verdict = run_llm_judge(
        question="What triggers circuit-breaker failover?",
        answer="ERR_GW_504 triggers circuit-breaker failover to Groq.",
        ground_truth="ERR_GW_504 triggers circuit-breaker failover.",
        contexts=["ERR_GW_504 triggers circuit-breaker failover to Groq."],
        llm=fake_judge,
    )
    assert verdict.score == 0.92
    assert verdict.correctness is True

    class FakeGraph:
        def invoke(self, state, config=None):
            return {
                "answer": "Mocked grounded answer",
                "documents": [Document(page_content="Mocked grounded context", metadata={"source": "doc.md"})],
            }

    judge_two = ScriptedChatModel(
        messages=iter([
            AIMessage(content=json.dumps({"score": 0.9, "correctness": True, "groundedness": True, "reasoning": "OK"})),
            AIMessage(content=json.dumps({"score": 0.85, "correctness": True, "groundedness": True, "reasoning": "OK"})),
        ]),
        observed_prompts=[],
    )
    eval_report = run_golden_evaluation(
        dataset_path=Path("data/eval_dataset.json"),
        graph=FakeGraph(),
        judge_llm=judge_two,
        include_ragas=False,
        max_samples=2,
        output_path=tmp_path / "ragas_report.json",
    )
    assert eval_report["num_samples"] == 2
    assert eval_report["avg_judge_score"] == 0.875
    assert eval_report["judge_pass_rate"] == 1.0


def test_query_logger_and_metrics_endpoint_not_hardcoded(tmp_path: Path, monkeypatch):
    isolated_logger = QueryLogger(log_file=tmp_path / "qlog.jsonl")
    isolated_logger.log_query(
        question="What is RRF?",
        answer="Reciprocal Rank Fusion",
        route="vectorstore",
        latency_ms=120.5,
        num_docs=3,
        ragas_scores={"faithfulness": 0.91, "answer_relevancy": 0.88, "context_precision": 0.85},
        step_timings={"route_query": 40.0, "retrieve": 60.0},
        prompt_tokens=250,
        completion_tokens=80,
        estimated_cost_usd=0.00012,
        sources_used=["rag_architecture.md"],
        judge_score=0.9,
    )

    monkeypatch.setattr(routes, "query_logger", isolated_logger)
    client = TestClient(app)

    res = client.get("/api/v1/metrics")
    assert res.status_code == 200
    body = res.json()
    assert body["total_queries"] == 1
    assert body["avg_faithfulness"] == 0.91
    assert body["avg_relevancy"] == 0.88
    assert body["avg_judge_score"] == 0.9
    assert body["total_tokens"] == 330
    assert body["top_sources"] == ["rag_architecture.md"]

    detail = client.get("/api/v1/metrics/detail").json()
    assert detail["avg_step_timings_ms"]["retrieve"] == 60.0

    tracing_res = client.get("/api/v1/tracing/status")
    assert tracing_res.status_code == 200
    assert "langsmith_enabled" in tracing_res.json()


def test_token_usage_and_cost_helpers():
    msg = AIMessage(
        content="Hello",
        usage_metadata={"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
    )
    usage = extract_token_usage(msg)
    assert usage["total_tokens"] == 1500
    assert usage["token_source"] == "measured"
    assert estimate_cost_usd(1000, 500, "gpt-4o-mini") > 0.0
    assert estimate_cost_usd(1000, 500, "llama-3.3-70b-versatile") == 0.0
    assert isinstance(get_tracing_status(), dict)


def test_docker_and_ci_files_exist():
    for rel in [
        "Dockerfile",
        "docker-compose.yml",
        "requirements.txt",
        ".dockerignore",
        ".github/workflows/ci.yml",
        ".github/workflows/eval_nightly.yml",
    ]:
        assert Path(rel).exists(), f"Missing {rel}"

