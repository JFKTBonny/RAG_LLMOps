"""Shared fixtures. Fakes stand in for the embedding model, reranker and LLM, so
the suite runs in seconds with no model downloads and no Ollama."""

from __future__ import annotations

import hashlib
import math

import pytest

from rag_project.config import Settings
from rag_project.llm import LLMResult
from rag_project.pipeline import RAGPipeline
from rag_project.store import VectorStore, tokenize


class FakeEmbedder:
    """Hashed bag-of-words vectors: texts sharing words get similar vectors."""

    name = "fake-embedder"

    def encode(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * 64
            for tok in tokenize(text):
                vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class FakeReranker:
    """Score = number of query words found in the chunk."""

    def score(self, query, texts):
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(t)))) for t in texts]


class FakeLLM:
    model = "fake-llm"

    def __init__(self, reply="Employees get 20 days of paid vacation [1]."):
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt, temperature=None):
        self.prompts.append(prompt)
        return LLMResult(self.reply, prompt_tokens=len(prompt.split()), completion_tokens=len(self.reply.split()))

    def health(self):
        return {"ok": True, "model": self.model}


HANDBOOK = """COMPANY HANDBOOK

VACATION AND LEAVE
Employees are entitled to 20 days of paid vacation per calendar year.
Unused vacation days can be carried over up to a maximum of 5 days per year.

REMOTE WORK POLICY
Employees may work remotely up to 3 days per week with manager approval.
"""


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "handbook.txt").write_text(HANDBOOK)
    return d


@pytest.fixture
def settings(tmp_path, data_dir):
    return Settings(
        _env_file=None,
        data_dir=data_dir,
        chroma_dir=tmp_path / "chroma",
        eval_reports_dir=tmp_path / "reports",
        min_rerank_score=1.0,  # FakeReranker: at least one shared word
        chunk_size=40,
        chunk_overlap=10,
    )


@pytest.fixture
def store(settings):
    return VectorStore(settings.chroma_dir, settings.collection_name, FakeEmbedder())


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def pipeline(settings, store, fake_llm):
    p = RAGPipeline(settings, store=store, reranker=FakeReranker(), llm=fake_llm)
    p.ingest()
    return p
