"""Structure-aware chunking.

Instead of cutting text every N words regardless of meaning, documents are:

1. split into sections at headings (short ALL-CAPS lines, common in handbooks),
2. split into sentences,
3. packed into chunks of at most ``chunk_size`` words, never cutting a sentence,
   with ``overlap`` words of trailing sentences repeated in the next chunk,
4. prefixed with a header naming the document and section ("contextual chunk
   header"), so a chunk like "It is 20 days per year" still carries the topic
   it belongs to, for both the embedding model and BM25.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .models import Chunk

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class TextBlock:
    """A unit of raw text from a loader: a whole text file, or one PDF page."""

    text: str
    page: int | None = None


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line.split()) > 10 or line.endswith((".", ":", ",")):
        return False
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 3 and all(c.isupper() for c in letters)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def pack_sentences(sentences: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack sentences into chunks of at most ``chunk_size`` words."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    # A single sentence longer than a chunk is split on word boundaries.
    units: list[list[str]] = []
    for sentence in sentences:
        words = sentence.split()
        for i in range(0, len(words), chunk_size):
            units.append(words[i : i + chunk_size])

    chunks: list[str] = []
    current: list[list[str]] = []
    current_len = 0
    for unit in units:
        if current and current_len + len(unit) > chunk_size:
            chunks.append(" ".join(w for u in current for w in u))
            # Carry trailing sentences forward as overlap.
            carried: list[list[str]] = []
            carried_len = 0
            for prev in reversed(current):
                if carried_len + len(prev) > overlap:
                    break
                carried.insert(0, prev)
                carried_len += len(prev)
            if carried_len + len(unit) > chunk_size:
                carried, carried_len = [], 0
            current, current_len = carried, carried_len
        current.append(unit)
        current_len += len(unit)
    if current:
        chunks.append(" ".join(w for u in current for w in u))
    return chunks


def _sections(blocks: list[TextBlock]) -> list[tuple[str, int | None, str]]:
    """Return (section heading, page, body text) triples, in document order."""
    out: list[tuple[str, int | None, str]] = []
    section = ""
    for block in blocks:
        body: list[str] = []
        for line in block.text.splitlines():
            if is_heading(line):
                if body:
                    out.append((section, block.page, "\n".join(body)))
                    body = []
                section = " ".join(line.split()).title()
            elif line.strip():
                body.append(line.strip())
        if body:
            out.append((section, block.page, "\n".join(body)))
    return out


def chunk_document(
    blocks: list[TextBlock],
    source: str,
    doc_hash: str,
    chunk_size: int = 80,
    overlap: int = 20,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, page, body in _sections(blocks):
        header = f"[{source}" + (f" — {section}" if section else "") + "]"
        for text in pack_sentences(split_sentences(body), chunk_size, overlap):
            index = len(chunks)
            chunk_id = hashlib.sha1(f"{source}|{doc_hash}|{index}".encode()).hexdigest()[:20]
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=f"{header}\n{text}",
                    source=source,
                    doc_hash=doc_hash,
                    section=section,
                    page=page,
                    chunk_index=index,
                )
            )
    return chunks
