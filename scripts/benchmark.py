"""Repeatable local retrieval benchmark; generation/API latency is excluded."""
import argparse
import json
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

from rag_search.embeddings import build_embedder
from rag_search.index import VectorIndex


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="data/index")
    parser.add_argument("--query", default="How do vector search metrics work?")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default="artifacts/benchmark.json")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    index = VectorIndex.load(args.index, build_embedder())
    samples = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        index.search(args.query, args.top_k)
        samples.append((time.perf_counter() - start) * 1000)
    report = {
        "query": args.query,
        "iterations": args.iterations,
        "documents": len(index.documents),
        "top_k": args.top_k,
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[min(len(samples) - 1, int(0.95 * len(samples)))],
        "note": "Local retrieval-only measurement; excludes embedding model startup and LLM generation.",
    }
    print(json.dumps(report, indent=2))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
