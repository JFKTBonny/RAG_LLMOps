"""Embedding model wrapper.

Anything with an ``encode(texts) -> list[list[float]]`` method and a ``name``
attribute works as an embedder, which lets tests use a tiny fake one instead of
downloading a model.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 64):
        self.name = model_name
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:  # loaded lazily: importing torch is slow
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name)
        return self._model

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,  # cosine similarity == dot product
            show_progress_bar=False,
        )
        return vectors.tolist()
