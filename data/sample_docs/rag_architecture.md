# Hybrid Retrieval Architecture Guide

## Dense Vector Search
Dense retrieval encodes text into 384-dimensional normalized vectors using sentence-transformers/all-MiniLM-L6-v2. It excels at matching paraphrased questions and conceptual similarity when exact wording differs.

## Sparse Keyword Search (BM25)
BM25Okapi scores exact lexical matches using term frequency, inverse document frequency, and document length normalization. It reliably catches error codes such as ERR_QDRANT_409, model identifiers like ms-marco-MiniLM-L-6-v2, and configuration constants like RRF_K=60.

## Reciprocal Rank Fusion and Cross-Encoder Reranking
Reciprocal Rank Fusion merges ranked candidate pools from dense and sparse search using 1 / (k + rank) with k=60, producing a top-15 candidate pool. A cross-encoder reranker then jointly scores (query, chunk) pairs to select the top-5 most relevant chunks for generation.

