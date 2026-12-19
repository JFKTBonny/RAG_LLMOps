"""Incremental ingestion: index new files, re-index changed ones, drop deleted ones.

Each chunk stores the hash of the file it came from, so a re-run only embeds
files whose content changed. This is the step a scheduled job or a CI/CD
pipeline would run whenever the document source is updated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_document
from .loaders import discover_documents, file_hash, load_blocks
from .store import VectorStore

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # files that produced no text
    chunks_written: int = 0
    total_chunks: int = 0


def ingest(
    store: VectorStore,
    data_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    rebuild: bool = False,
) -> IngestReport:
    report = IngestReport()
    if rebuild:
        log.info("Rebuilding index from scratch")
        store.reset()

    indexed = store.source_hashes()
    seen: set[str] = set()

    for path in discover_documents(data_dir):
        source = path.relative_to(data_dir).as_posix()
        seen.add(source)
        doc_hash = file_hash(path)
        if indexed.get(source) == doc_hash:
            report.unchanged.append(source)
            continue

        chunks = chunk_document(load_blocks(path), source, doc_hash, chunk_size, chunk_overlap)
        if source in indexed:
            store.delete_source(source)
        if not chunks:
            log.warning("No text extracted, skipping", extra={"file": source})
            report.skipped.append(source)
            continue

        store.add(chunks)
        report.chunks_written += len(chunks)
        (report.updated if source in indexed else report.added).append(source)
        log.info("Indexed document", extra={"file": source, "chunks": len(chunks)})

    for source in sorted(set(indexed) - seen):
        store.delete_source(source)
        report.removed.append(source)
        log.info("Removed deleted document from index", extra={"file": source})

    report.total_chunks = store.count()
    return report
