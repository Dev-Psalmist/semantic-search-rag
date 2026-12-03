from pathlib import Path

from rag_search.chunking import load_documents
from rag_search.embeddings import build_embedder
from rag_search.generation import generate_answer
from rag_search.index import VectorIndex


def ingest(source: str | Path, index_dir: str | Path) -> int:
    documents = load_documents(source)
    if not documents:
        raise ValueError(f"No .txt or .md documents found in {source}")
    index = VectorIndex(build_embedder())
    index.add(documents)
    index.save(index_dir)
    return len(documents)


def ask(question: str, index_dir: str | Path, top_k: int = 5) -> tuple[str, list]:
    index = VectorIndex.load(index_dir, build_embedder())
    results = index.search(question, top_k=top_k)
    contexts = [f"[{r.document.source}] {r.document.text}" for r in results]
    return generate_answer(question, contexts), results
