"""Offline evaluation against a golden dataset.

Each line of the dataset (JSONL) is one test case::

    {"id": "vacation-days", "question": "...", "expected_source": "company_handbook.txt",
     "must_contain": ["20 days"], "answer_keywords": ["20"]}
    {"id": "ceo", "question": "Who is the CEO?", "answerable": false}

Retrieval metrics (no LLM needed, cheap enough for CI):
  * hit_rate - share of answerable questions where a relevant chunk is in the final top-n
  * mrr      - mean reciprocal rank of the first relevant chunk in the top-n
  * candidate_recall - share where a relevant chunk survived fusion (before reranking)

Answer metrics (need the LLM):
  * answer_accuracy - answer contains all expected keywords
  * refusal_accuracy - unanswerable questions were declined
  * faithfulness - mean LLM-judge score, only with --judge

Every run writes a JSON report with the configuration that produced it, so runs
with different prompts, models or chunk sizes can be compared side by side.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import RetrievedChunk
from .pipeline import RAGPipeline


@dataclass
class EvalCase:
    id: str
    question: str
    answerable: bool = True
    expected_source: str | None = None
    must_contain: list[str] = field(default_factory=list)
    answer_keywords: list[str] = field(default_factory=list)


def load_dataset(path: Path) -> list[EvalCase]:
    cases = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip() and not line.lstrip().startswith("#"):
            try:
                cases.append(EvalCase(**json.loads(line)))
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid test case: {exc}") from exc
    return cases


def is_relevant(chunk: RetrievedChunk, case: EvalCase) -> bool:
    if case.expected_source and chunk.metadata.get("source") != case.expected_source:
        return False
    text = chunk.text.lower()
    return all(kw.lower() in text for kw in case.must_contain)


def first_relevant_rank(chunks: list[RetrievedChunk], case: EvalCase) -> int | None:
    return next((rank for rank, c in enumerate(chunks, 1) if is_relevant(c, case)), None)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))]


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def evaluate(pipeline: RAGPipeline, cases: list[EvalCase], retrieval_only: bool = False,
             judge: bool = False) -> dict[str, Any]:
    retriever = pipeline.retriever
    results: list[dict[str, Any]] = []

    for case in cases:
        row: dict[str, Any] = {"id": case.id, "question": case.question, "answerable": case.answerable}
        candidates = retriever.candidates(case.question)

        if retrieval_only:
            top = retriever.rerank(case.question, candidates)
            row["declined"] = not top
        else:
            answer = pipeline.ask(case.question, faithfulness=judge)
            top = answer.sources
            row.update(answer=answer.answer, declined=not answer.answered,
                       latency_ms=answer.timings_ms.get("total"), faithfulness=answer.faithfulness)
            if case.answerable:
                text = answer.answer.lower()
                row["answer_correct"] = answer.answered and all(k.lower() in text for k in case.answer_keywords)

        row["sources"] = [c.citation for c in top]
        if case.answerable:
            rank = first_relevant_rank(top, case)
            row.update(rank=rank, hit=rank is not None,
                       candidate_hit=first_relevant_rank(candidates, case) is not None)
        results.append(row)

    answerable = [r for r in results if r["answerable"]]
    unanswerable = [r for r in results if not r["answerable"]]
    metrics: dict[str, Any] = {
        "cases": len(results),
        "hit_rate": _mean([float(r["hit"]) for r in answerable]),
        "mrr": _mean([1.0 / r["rank"] if r["rank"] else 0.0 for r in answerable]),
        "candidate_recall": _mean([float(r["candidate_hit"]) for r in answerable]),
        # In retrieval-only mode this only counts refusals made by the score threshold.
        "refusal_accuracy": _mean([float(r["declined"]) for r in unanswerable]),
    }
    if not retrieval_only:
        latencies = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]
        metrics.update(
            answer_accuracy=_mean([float(r["answer_correct"]) for r in answerable]),
            false_refusals=sum(1 for r in answerable if r["declined"]),
            latency_p50_ms=_percentile(latencies, 50),
            latency_p95_ms=_percentile(latencies, 95),
        )
        if judge:
            metrics["faithfulness"] = _mean([r["faithfulness"] for r in results if r.get("faithfulness") is not None])

    s = pipeline.settings
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "retrieval" if retrieval_only else "full",
        "config": {
            "embedding_model": s.embedding_model,
            "reranker_model": s.reranker_model,
            "llm_model": None if retrieval_only else s.llm_model,
            "prompt_version": s.prompt_version,
            "chunk_size": s.chunk_size,
            "chunk_overlap": s.chunk_overlap,
            "top_n": s.top_n,
            "min_rerank_score": s.min_rerank_score,
        },
        "metrics": metrics,
        "results": results,
    }


def save_report(report: dict[str, Any], reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = report["timestamp"].replace(":", "").replace("-", "")
    path = reports_dir / f"eval_{report['mode']}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
