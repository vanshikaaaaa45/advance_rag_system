# Evaluation Results (2026-12-17T09:23:46.491512+00:00)

- Corpus files loaded: 6 (fastapi_security_docs.md, http_status_codes_reference.csv, hyde_paper_gao2023.pdf, rag_paper_lewis2020.pdf, rrf_paper_cormack2009.pdf, selfrag_paper_asai2023.pdf)
- Questions evaluated: 59 | Top-K: 5

## Retrieval Ablation (with 95% Bootstrap CI)

| Mode | Hit@K (95% CI) | Recall@K (95% CI) | MRR@K (95% CI) | nDCG@K (95% CI) | Avg Latency (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `dense` | 0.878 [0.775, 0.959] | 0.774 [0.677, 0.862] | 0.682 [0.572, 0.785] | 0.717 [0.620, 0.805] | 12.3 | 12.8 |
| `sparse` | 0.878 [0.775, 0.959] | 0.760 [0.658, 0.847] | 0.651 [0.541, 0.756] | 0.698 [0.602, 0.786] | 0.7 | 0.6 |
| `hybrid` | 0.918 [0.837, 0.980] | 0.827 [0.745, 0.908] | 0.732 [0.637, 0.824] | 0.776 [0.693, 0.855] | 13.0 | 13.5 |
| `hybrid_rerank` | 0.918 [0.837, 0.980] | 0.827 [0.745, 0.908] | 0.811 [0.713, 0.903] | 0.824 [0.733, 0.904] | 89.4 | 117.9 |

## Agentic Ablation (LLM-Judged)

Status: **NOT RUN** (no LLM API key / offline environment). Run with:
```bash
python -m eval.download_corpus && python -m eval.run_ablation --top-k 5 --with-llm
```
