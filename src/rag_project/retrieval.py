"""Hybrid retrieval: dense + BM25, fused with Reciprocal Rank Fusion, then reranked."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .models import RetrievedChunk
from .store import VectorStore


def reciprocal_rank_fusion(rankings: Sequence[Sequence[RetrievedChunk]], k: int = 60) -> list[RetrievedChunk]:
    """Merge ranked lists: score(d) = Σ 1 / (k + rank of d in each list).

    RRF only uses ranks, so it fuses scores on different scales (cosine
    similarity vs. BM25) without any normalisation, and documents found by both
    retrievers rise to the top.
    """
    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            fused.setdefault(chunk.id, chunk)
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [
        RetrievedChunk(id=cid, text=fused[cid].text, metadata=fused[cid].metadata, score=scores[cid])
        for cid in ordered
    ]


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Reads query and chunk together, so it is far more precise than embeddings
    alone, but too slow to run over the whole corpus: it only sees the top candidates."""

    def __init__(self, model_name: str):
        self.name = model_name
        self._model = None

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.name)
        return [float(s) for s in self._model.predict([(query, t) for t in texts], show_progress_bar=False)]


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        reranker: Reranker,
        dense_k: int = 10,
        sparse_k: int = 10,
        rrf_k: int = 60,
        rerank_candidates: int = 10,
        top_n: int = 3,
        min_rerank_score: float | None = None,
    ):
        self.store = store
        self.reranker = reranker
        self.dense_k = dense_k
        self.sparse_k = sparse_k
        self.rrf_k = rrf_k
        self.rerank_candidates = rerank_candidates
        self.top_n = top_n
        self.min_rerank_score = min_rerank_score

    def candidates(self, query: str) -> list[RetrievedChunk]:
        dense = self.store.dense_search(query, self.dense_k)
        sparse = self.store.sparse_search(query, self.sparse_k)
        return reciprocal_rank_fusion([dense, sparse], k=self.rrf_k)[: self.rerank_candidates]

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        scores = self.reranker.score(query, [c.text for c in candidates])
        rescored = [
            RetrievedChunk(id=c.id, text=c.text, metadata=c.metadata, score=s)
            for c, s in zip(candidates, scores, strict=True)
        ]
        rescored.sort(key=lambda c: c.score, reverse=True)
        if self.min_rerank_score is not None:
            rescored = [c for c in rescored if c.score >= self.min_rerank_score]
        return rescored[: self.top_n]
