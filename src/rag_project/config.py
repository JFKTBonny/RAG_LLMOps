"""Application settings.

Every setting can be overridden with an environment variable prefixed with
``RAG_`` (for example ``RAG_LLM_MODEL=llama3.1``) or from a ``.env`` file in the
working directory. This keeps the same code running unchanged in local dev,
Docker and CI: only the environment changes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root when running from a source checkout (editable install). In a
# container the paths below are overridden through RAG_DATA_DIR / RAG_CHROMA_DIR.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # ── Storage ──────────────────────────────────────────────────────────
    data_dir: Path = PROJECT_ROOT / "data"
    chroma_dir: Path = PROJECT_ROOT / ".chroma"
    collection_name: str = "knowledge_base"

    # ── Models ───────────────────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "llama3.2"
    ollama_host: str = "http://localhost:11434"
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 2
    llm_temperature: float = 0.1

    # ── Chunking ─────────────────────────────────────────────────────────
    chunk_size: int = Field(80, description="Max words per chunk")
    chunk_overlap: int = Field(20, description="Words shared between consecutive chunks")

    # ── Retrieval ────────────────────────────────────────────────────────
    dense_k: int = 10
    sparse_k: int = 10
    rrf_k: int = 60
    rerank_candidates: int = 10
    top_n: int = 3
    # Cross-encoder logit below which a chunk is treated as irrelevant. If no
    # chunk passes, the pipeline answers "I don't know" without calling the LLM.
    min_rerank_score: float = -5.0

    # ── Generation / guardrails ──────────────────────────────────────────
    prompt_version: str = "v1"
    max_question_chars: int = 1000
    # Running an LLM judge on every request doubles latency, so production
    # pipelines usually evaluate offline (see `rag eval`). Opt in if wanted.
    faithfulness_check: bool = False

    # ── Evaluation ───────────────────────────────────────────────────────
    eval_dataset: Path = PROJECT_ROOT / "eval" / "golden.jsonl"
    eval_reports_dir: Path = PROJECT_ROOT / "eval" / "reports"
    eval_min_hit_rate: float = 0.8

    # ── Ops ──────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_json: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
