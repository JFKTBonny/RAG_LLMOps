"""The question-answering pipeline: retrieve → rerank → generate (→ optional judge)."""

from __future__ import annotations

import logging
import re

from .config import Settings, get_settings
from .embeddings import SentenceTransformerEmbedder
from .ingestion import IngestReport, ingest
from .llm import LLM, OllamaLLM
from .logging_utils import timed
from .models import Answer
from .prompts import NO_ANSWER, format_context, render
from .retrieval import CrossEncoderReranker, HybridRetriever, Reranker
from .store import VectorStore

log = logging.getLogger(__name__)

_NUMBER = re.compile(r"\d*\.?\d+")


class RAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
        llm: LLM | None = None,
    ):
        """Components can be injected (tests use fakes); defaults are built from settings."""
        self.settings = s = settings or get_settings()
        self.store = store or VectorStore(
            s.chroma_dir, s.collection_name, SentenceTransformerEmbedder(s.embedding_model)
        )
        self.llm = llm or OllamaLLM(s.ollama_host, s.llm_model, s.llm_timeout_s, s.llm_max_retries, s.llm_temperature)
        self.retriever = HybridRetriever(
            self.store,
            reranker or CrossEncoderReranker(s.reranker_model),
            dense_k=s.dense_k,
            sparse_k=s.sparse_k,
            rrf_k=s.rrf_k,
            rerank_candidates=s.rerank_candidates,
            top_n=s.top_n,
            min_rerank_score=s.min_rerank_score,
        )

    # ── Indexing ─────────────────────────────────────────────────────────
    def ingest(self, rebuild: bool = False) -> IngestReport:
        s = self.settings
        return ingest(self.store, s.data_dir, s.chunk_size, s.chunk_overlap, rebuild=rebuild)

    # ── Query ────────────────────────────────────────────────────────────
    def validate(self, question: str) -> str:
        question = " ".join(question.split())
        if not question:
            raise ValueError("Question must not be empty")
        if len(question) > self.settings.max_question_chars:
            raise ValueError(f"Question longer than {self.settings.max_question_chars} characters")
        return question

    def ask(self, question: str, faithfulness: bool | None = None) -> Answer:
        s = self.settings
        question = self.validate(question)
        timings: dict[str, float] = {}

        with timed(timings, "total"):
            with timed(timings, "retrieve"):
                candidates = self.retriever.candidates(question)
            with timed(timings, "rerank"):
                top = self.retriever.rerank(question, candidates)

            if not top:
                # Nothing relevant: refuse without spending an LLM call on it.
                answer = Answer(question, NO_ANSWER, [], answered=False, model=s.llm_model,
                                prompt_version=s.prompt_version, timings_ms=timings)
            else:
                prompt = render("answer", s.prompt_version, context=format_context(top), question=question)
                with timed(timings, "generate"):
                    result = self.llm.generate(prompt)
                answer = Answer(
                    question=question,
                    answer=result.text,
                    sources=top,
                    answered=NO_ANSWER.lower().rstrip(".") not in result.text.lower(),
                    model=s.llm_model,
                    prompt_version=s.prompt_version,
                    timings_ms=timings,
                    usage={"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens},
                )
                if (s.faithfulness_check if faithfulness is None else faithfulness) and answer.answered:
                    with timed(timings, "faithfulness"):
                        answer.faithfulness = self.judge_faithfulness(answer)

        log.info(
            "answered" if answer.answered else "declined",
            extra={
                "candidates": len(candidates),
                "sources": [c.citation for c in answer.sources],
                "top_score": round(answer.sources[0].score, 3) if answer.sources else None,
                "timings_ms": timings,
                **answer.usage,
            },
        )
        return answer

    def judge_faithfulness(self, answer: Answer) -> float | None:
        """LLM-as-judge score in [0, 1], or None if the judge reply is not a number."""
        prompt = render("faithfulness", self.settings.prompt_version,
                        context=format_context(answer.sources), answer=answer.answer)
        reply = self.llm.generate(prompt, temperature=0.0).text
        match = _NUMBER.search(reply)
        if not match:
            log.warning("Unparseable faithfulness score", extra={"reply": reply[:80]})
            return None
        return max(0.0, min(1.0, float(match.group())))

    def warmup(self) -> None:
        """Load the embedding and reranker models and build the BM25 index now,
        so the first user request doesn't pay several seconds of startup cost."""
        candidates = self.retriever.candidates("warmup")
        self.retriever.reranker.score("warmup", [c.text for c in candidates[:1]] or ["warmup"])

    def health(self) -> dict:
        llm = self.llm.health()
        chunks = self.store.count()
        return {
            "status": "ok" if llm.get("ok") and chunks > 0 else "degraded",
            "llm": llm,
            "index": {"collection": self.settings.collection_name, "chunks": chunks,
                      "embedding_model": self.store.embedder.name},
            "prompt_version": self.settings.prompt_version,
        }
