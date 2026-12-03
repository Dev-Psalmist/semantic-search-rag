from rag_search.evaluation import ranking_metrics


def test_ranking_metrics_known_values():
    metrics = ranking_metrics(
        [{"query": "q1", "relevant_ids": ["b"]}],
        {"q1": ["a", "b", "c"]},
        k=2,
    )
    assert metrics["precision_at_2"] == 0.5
    assert metrics["recall_at_2"] == 1.0
    assert metrics["mrr"] == 0.5


def test_empty_relevance_is_not_counted_as_relevant():
    metrics = ranking_metrics(
        [{"query": "q", "relevant_ids": []}],
        {"q": ["a"]},
        k=1,
    )
    assert metrics["mrr"] == 0.0
