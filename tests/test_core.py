import json

import numpy as np
import pytest

from rag_search.chunking import chunk_text
from rag_search.embeddings import HashingEmbedder
from rag_search.index import VectorIndex
from rag_search.models import Document


def test_chunk_text_overlaps_and_reconstructs_content():
    chunks = chunk_text("one two three four five", chunk_size=3, overlap=1)
    assert chunks == ["one two three", "three four five"]


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=2, overlap=2)


def test_hash_embeddings_are_normalised_and_deterministic():
    embedder = HashingEmbedder(dimensions=64)
    first = embedder.encode(["campus network outage", "software installation"])
    second = embedder.encode(["campus network outage", "software installation"])
    assert np.allclose(first, second)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)


def test_vector_index_search_and_persistence(tmp_path):
    embedder = HashingEmbedder(dimensions=256)
    index = VectorIndex(embedder)
    docs = [
        Document("network", "campus wifi network connection outage"),
        Document("food", "cafeteria meal menu and dining hours"),
    ]
    index.add(docs)
    results = index.search("wifi network problem", top_k=1)
    assert results[0].document.id == "network"
    index.save(tmp_path)
    restored = VectorIndex.load(tmp_path, embedder)
    assert restored.search("wifi connection", top_k=1)[0].document.id == "network"


def test_search_rejects_non_positive_top_k():
    index = VectorIndex(HashingEmbedder())
    index.add([Document("a", "example document")])
    with pytest.raises(ValueError):
        index.search("example", top_k=0)
