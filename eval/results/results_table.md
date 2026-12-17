# Evaluation Results (2026-12-17T08:58:18.349210+00:00)

- Corpus files loaded: 1 (http_status_codes_reference.csv)
- Questions evaluated: 30 | Top-K: 5

## Retrieval Ablation (with 95% Bootstrap CI)

| Mode | Hit@K (95% CI) | Recall@K (95% CI) | MRR@K (95% CI) | nDCG@K (95% CI) | Avg Latency (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `dense` | 0.900 [0.750, 1.000] | 0.887 [0.738, 1.000] | 0.835 [0.670, 0.975] | 0.829 [0.671, 0.951] | 6.3 | 7.6 |
| `sparse` | 1.000 [1.000, 1.000] | 0.892 [0.792, 0.975] | 0.887 [0.775, 0.975] | 0.912 [0.840, 0.974] | 0.3 | 0.4 |
| `hybrid` | 0.950 [0.850, 1.000] | 0.938 [0.825, 1.000] | 0.917 [0.783, 1.000] | 0.912 [0.788, 0.990] | 6.5 | 7.3 |
| `hybrid_rerank` | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.975 [0.925, 1.000] | 0.969 [0.928, 0.997] | 50.3 | 52.3 |

## Agentic Ablation (LLM-Judged)

Status: **NOT RUN** (no LLM API key / offline environment). Run with:
```bash
python -m eval.download_corpus && python -m eval.run_ablation --top-k 5 --with-llm
```
