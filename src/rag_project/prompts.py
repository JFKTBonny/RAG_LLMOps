"""Versioned prompt templates.

Prompts live in ``prompts/<name>_<version>.txt`` and are selected with the
``RAG_PROMPT_VERSION`` setting. Changing a prompt means adding a new version
file, so every answer can be traced to the exact prompt that produced it, and
two versions can be compared with ``rag eval`` before switching.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

from .models import RetrievedChunk

NO_ANSWER = "I don't have that information in the knowledge base."


@lru_cache
def load_prompt(name: str, version: str) -> str:
    path = resources.files("rag_project").joinpath("prompts", f"{name}_{version}.txt")
    if not path.is_file():
        raise FileNotFoundError(f"Prompt '{name}' version '{version}' not found")
    return path.read_text(encoding="utf-8")


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{i}] ({c.citation})\n{c.text}" for i, c in enumerate(chunks, 1))


def render(name: str, version: str, **values: str) -> str:
    return load_prompt(name, version).format(no_answer=NO_ANSWER, **values)
