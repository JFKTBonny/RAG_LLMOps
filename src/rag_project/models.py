"""Plain data objects passed between pipeline stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """A piece of a source document, ready to be embedded and indexed."""

    id: str
    text: str
    source: str  # file name relative to the data dir
    doc_hash: str  # hash of the whole source file, used for incremental indexing
    section: str = ""
    page: int | None = None
    chunk_index: int = 0

    def metadata(self) -> dict[str, Any]:
        # Chroma metadata values cannot be None.
        meta: dict[str, Any] = {
            "source": self.source,
            "doc_hash": self.doc_hash,
            "section": self.section,
            "chunk_index": self.chunk_index,
        }
        if self.page is not None:
            meta["page"] = self.page
        return meta


@dataclass
class RetrievedChunk:
    id: str
    text: str
    metadata: dict[str, Any]
    score: float = 0.0  # meaning depends on the stage: RRF score, then rerank score

    @property
    def citation(self) -> str:
        parts = [str(self.metadata.get("source", "?"))]
        if self.metadata.get("page") is not None:
            parts.append(f"p.{self.metadata['page']}")
        if self.metadata.get("section"):
            parts.append(str(self.metadata["section"]))
        return " · ".join(parts)


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[RetrievedChunk]
    answered: bool  # False when the pipeline declined (no relevant context)
    model: str
    prompt_version: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    faithfulness: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sources"] = [
            {
                "id": s.id,
                "citation": s.citation,
                "score": round(float(s.score), 4),
                "text": s.text,
                "metadata": s.metadata,
            }
            for s in self.sources
        ]
        return data
