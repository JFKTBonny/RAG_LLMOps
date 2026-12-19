"""Read source files from the data directory into text blocks."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from .chunking import TextBlock

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def discover_documents(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    return sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)


def load_blocks(path: Path) -> list[TextBlock]:
    """Text files become one block; PDFs become one block per page (keeps page numbers)."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        blocks = [TextBlock(page.extract_text() or "", page=i) for i, page in enumerate(reader.pages, 1)]
        empty = sum(1 for b in blocks if not b.text.strip())
        if empty:
            log.warning("PDF pages without extractable text (scanned?)", extra={"file": path.name, "pages": empty})
        return blocks
    return [TextBlock(path.read_text(encoding="utf-8", errors="replace"))]
