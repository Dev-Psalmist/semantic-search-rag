import json
import time
from pathlib import Path

from rag_search.embeddings import build_embedder
from rag_search.index import VectorIndex


def ranking_metrics(dataset: list[dict], rankings: dict[str, list[str]], k: int = 5) -> dict[str, float]:
    if k < 1:
        raise ValueError("k must be positive")
    precisions, recalls, reciprocal_ranks = [], [], []
    for item in dataset:
        relevant = set(item.get("relevant_ids", []))
        ranked = rankings.get(item["query"], [])[:k]
        hits = sum(doc_id in relevant for doc_id in ranked)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant) if relevant else 0.0)
        rank = next((i + 1 for i, doc_id in enumerate(ranked) if doc_id in relevant), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
    count = max(len(dataset), 1)
    return {
        f"precision_at_{k}": sum(precisions) / count,
        f"recall_at_{k}": sum(recalls) / count,
        "mrr": sum(reciprocal_ranks) / count,
    }


def evaluate(index_dir: str, dataset_path: str, k: int = 5) -> dict:
    embedder = build_embedder()
    index = VectorIndex.load(index_dir, embedder)
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    rankings, latencies = {}, []
    for item in dataset:
        started = time.perf_counter()
        results = index.search(item["query"], top_k=k)
        latencies.append((time.perf_counter() - started) * 1000)
        rankings[item["query"]] = [Path(r.document.source).name for r in results]
    metrics = ranking_metrics(dataset, rankings, k)
    metrics.update({
        "queries": len(dataset),
        "documents": len(index.documents),
        "mean_retrieval_latency_ms": sum(latencies) / max(len(latencies), 1),
        "embedding_backend": type(embedder).__name__,
    })
    return metrics
