from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    source: str = "unknown"
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Document":
        return cls(
            id=str(value["id"]),
            text=str(value["text"]),
            source=str(value.get("source", "unknown")),
            metadata=value.get("metadata") or {},
        )


@dataclass(frozen=True)
class SearchResult:
    document: Document
    score: float
