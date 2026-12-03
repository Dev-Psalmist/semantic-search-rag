import hashlib
from pathlib import Path

from rag_search.models import Document


def chunk_text(text: str, chunk_size: int = 180, overlap: int = 30) -> list[str]:
    """Split text into word-window chunks; overlap preserves boundary context."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def load_documents(
    directory: str | Path, chunk_size: int = 180, overlap: int = 30
) -> list[Document]:
    root = Path(directory)
    docs: list[Document] = []
    paths = sorted(root.rglob("*.txt")) + sorted(root.rglob("*.md"))
    for path in paths:
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        for number, chunk in enumerate(chunk_text(content, chunk_size, overlap)):
            stable = hashlib.sha256(
                f"{path.as_posix()}:{number}:{chunk}".encode()
            ).hexdigest()[:16]
            docs.append(
                Document(
                    id=stable,
                    text=chunk,
                    source=str(path),
                    metadata={"chunk": number},
                )
            )
    return docs
