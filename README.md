# Semantic Search and RAG

A reproducible Python project demonstrating document ingestion, chunking, embeddings, vector indexing, semantic retrieval, retrieval-augmented generation (RAG), evaluation and optional embedding fine-tuning.

The project runs locally. Retrieval and tests do not require an LLM API key. For semantic retrieval, install the sentence-transformers extra; deterministic feature hashing is available for offline tests and smoke checks.

## Architecture

```mermaid
flowchart TD
 A[Markdown and text files] --> B[Loader and chunker]
 B --> C[Embedding model]
 C --> D[Persisted vector index]
 Q[User query] --> E[Query embedding]
 E --> D
 D --> F[Top-k passages]
 F --> G{LLM configured?}
 G -->|Yes| H[Grounded answer generation]
 G -->|No| I[Return retrieved context]
 H --> J[Answer and source passages]
 I --> J
 D --> K[Retrieval evaluation and benchmark]
```

## Features

- Markdown and plain-text ingestion with overlapping chunks.
- Sentence-transformers embeddings for semantic retrieval.
- Deterministic hashing embeddings for offline development (a lexical baseline, not a trained semantic model).
- Persisted NumPy vector index with cosine-similarity ranking.
- Optional OpenAI-compatible answer generation.
- Precision@K, Recall@K and Mean Reciprocal Rank evaluation.
- Retrieval-only latency benchmark (mean, median and p95).
- Optional sentence-transformers fine-tuning using anchor/positive pairs and MultipleNegativesRankingLoss.
- Offline pytest suite and GitHub Actions CI.

## Quick start

Python 3.10+:

```bash
git clone https://github.com/Dev-Psalmist/semantic-search-rag.git
cd semantic-search-rag
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install real semantic embeddings:

```bash
python -m pip install -e ".[dev,embeddings]"
```

Install optional LLM support and configure credentials:

```bash
python -m pip install -e ".[llm]"
cp .env.example .env
```

Set OPENAI_API_KEY and OPENAI_MODEL in .env. OPENAI_BASE_URL may specify an OpenAI-compatible endpoint. Never commit .env or API keys.

## Run

Index the sample documents and query them:

```bash
rag-search ingest --source data/documents --index data/index
rag-search query "How is vector search evaluated?" --index data/index --top-k 3
```

Without an LLM key, the CLI returns retrieved context. With a configured key and model, the passages are sent to the chat completion endpoint. The system prompt instructs the model to use only supplied context and acknowledge missing evidence.

## Evaluation and benchmarking

The labelled queries are in data/evaluation/queries.json. Use the same embedding backend for indexing and evaluation:

```bash
USE_HASH_EMBEDDINGS=1 rag-search ingest
USE_HASH_EMBEDDINGS=1 python scripts/evaluate.py --k 3
USE_HASH_EMBEDDINGS=1 python scripts/benchmark.py --iterations 30
```

Evaluation relevance labels use source filenames. Precision@K is relevant results divided by K; Recall@K is relevant results divided by all known relevant labels; MRR rewards a relevant result near the top of the ranking.

The scripts write JSON reports under artifacts/. No benchmark score is hard-coded or claimed as a general performance result. Results depend on hardware, corpus size, embedding backend and runtime conditions. The benchmark excludes model loading and LLM generation.

## Embedding fine-tuning

data/training/pairs.jsonl contains a few illustrative query-positive pairs. They are a starter example, not enough data to train a useful production model. Prepare a larger reviewed dataset and a held-out evaluation set before drawing quality conclusions.

```bash
python -m pip install -e ".[embeddings]" torch
python scripts/finetune_embeddings.py --epochs 1 --batch-size 8
```

The script fine-tunes a sentence-transformers model using MultipleNegativesRankingLoss and saves it under artifacts/. Set EMBEDDING_MODEL to the saved model path and rebuild the vector index before using the fine-tuned model. Keep training and evaluation data separate to prevent leakage.

## Tests and lint

```bash
USE_HASH_EMBEDDINGS=1 python -m pytest
ruff check rag_search tests scripts
```

Tests use deterministic embeddings and temporary directories; they make no external model or LLM calls. GitHub Actions runs pytest and Ruff on pushes and pull requests.

## Structure

```text
rag_search/       ingestion, embeddings, vector index, generation, evaluation and CLI
scripts/          evaluation, latency benchmark and fine-tuning
data/documents/   example knowledge base
data/evaluation/  labelled retrieval queries
data/training/    illustrative query-positive pairs
tests/            offline unit tests
```

## Limitations

- The sample corpus and labels are educational fixtures, not a representative benchmark.
- Hashing embeddings are a baseline and do not provide deep semantic understanding.
- The NumPy index is intended for a small demonstration, not a high-scale production service.
- Generated answers depend on an external provider and require verification.
- Fine-tuning requires a substantially larger dataset and held-out evaluation before quality claims.

## License

MIT. See LICENSE.
