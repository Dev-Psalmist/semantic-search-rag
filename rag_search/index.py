import json
from pathlib import Path

import numpy as np

from rag_search.embeddings import Embedder
from rag_search.models import Document, SearchResult


class VectorIndex:
    """Cosine-similarity vector index persisted as JSON metadata and NumPy vectors."""
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.documents: list[Document] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)

    def add(self, documents: list[Document]) -> None:
        if not documents:
            return
        vectors = self.embedder.encode([doc.text for doc in documents])
        if self.vectors.size and vectors.shape[1] != self.vectors.shape[1]:
            raise ValueError("Embedding dimension mismatch")
        self.documents.extend(documents)
        self.vectors = vectors if not self.vectors.size else np.vstack([self.vectors, vectors])

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not self.documents:
            return []
        vector = self.embedder.encode([query])[0]
        scores = self.vectors @ vector
        order = np.argsort(-scores)[:top_k]
        return [SearchResult(self.documents[int(i)], float(scores[i])) for i in order]

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "documents.json").write_text(
            json.dumps([doc.to_dict() for doc in self.documents], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        np.save(path / "vectors.npy", self.vectors)

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder) -> "VectorIndex":
        path = Path(directory)
        index = cls(embedder)
        index.documents = [Document.from_dict(x) for x in json.loads(
            (path / "documents.json").read_text(encoding="utf-8")
        )]
        index.vectors = np.load(path / "vectors.npy").astype(np.float32)
        if len(index.documents) != len(index.vectors):
            raise ValueError("Index metadata and vector count do not match")
        return index
