"""Persistent vector store (Chroma) plus an in-memory BM25 keyword index.

Chroma persists embeddings on disk, so the service starts in seconds instead of
re-embedding the corpus on every launch. BM25 is rebuilt in memory from the
stored chunks; at larger scale it would live in a search engine such as
OpenSearch or Elasticsearch, or a vector DB with built-in hybrid search.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from .embeddings import Embedder
from .models import Chunk, RetrievedChunk

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it many much of on or our the "
    "their there this to was we what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without punctuation or stopwords ("days?" -> "days")."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class IndexMismatchError(RuntimeError):
    """The index was built with a different embedding model than the one configured."""


class VectorStore:
    def __init__(self, persist_dir, collection_name: str, embedder: Embedder, client=None):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.embedder = embedder
        self.collection_name = collection_name
        self.client = client or chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self._open_collection()
        self._bm25 = None
        self._bm25_chunks: list[RetrievedChunk] = []

    # ── Collection lifecycle ─────────────────────────────────────────────
    def _open_collection(self):
        collection = self.client.get_or_create_collection(
            self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": self.embedder.name},
        )
        built_with = (collection.metadata or {}).get("embedding_model")
        if built_with and built_with != self.embedder.name:
            raise IndexMismatchError(
                f"Index '{self.collection_name}' was built with '{built_with}' but "
                f"'{self.embedder.name}' is configured. Run `rag ingest --rebuild`."
            )
        return collection

    def reset(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self._open_collection()
        self._invalidate()

    def _invalidate(self) -> None:
        self._bm25 = None

    # ── Writes ───────────────────────────────────────────────────────────
    def add(self, chunks: list[Chunk], batch_size: int = 128) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
                embeddings=self.embedder.encode([c.text for c in batch]),
            )
        self._invalidate()

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})
        self._invalidate()

    # ── Reads ────────────────────────────────────────────────────────────
    def count(self) -> int:
        return self.collection.count()

    def source_hashes(self) -> dict[str, str]:
        """Map of source file -> doc_hash for everything currently indexed."""
        result = self.collection.get(include=["metadatas"])
        return {m["source"]: m["doc_hash"] for m in result["metadatas"] or []}

    def dense_search(self, query: str, k: int) -> list[RetrievedChunk]:
        n = min(k, self.count())
        if n == 0:
            return []
        res = self.collection.query(
            query_embeddings=self.embedder.encode([query]),
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        return [
            RetrievedChunk(id=i, text=d, metadata=m, score=1.0 - dist)
            for i, d, m, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
            )
        ]

    def sparse_search(self, query: str, k: int) -> list[RetrievedChunk]:
        self._ensure_bm25()
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            RetrievedChunk(id=self._bm25_chunks[i].id, text=self._bm25_chunks[i].text,
                           metadata=self._bm25_chunks[i].metadata, score=float(scores[i]))
            for i in ranked
            if scores[i] > 0  # no shared terms at all -> not a keyword match
        ]

    def _ensure_bm25(self) -> None:
        if self._bm25 is not None:
            return
        data: dict[str, Any] = self.collection.get(include=["documents", "metadatas"])
        self._bm25_chunks = [
            RetrievedChunk(id=i, text=d, metadata=m)
            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"], strict=True)
        ]
        if self._bm25_chunks:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(c.text) for c in self._bm25_chunks])
            log.debug("BM25 index built", extra={"chunks": len(self._bm25_chunks)})
