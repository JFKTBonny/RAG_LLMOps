import pytest

from rag_project.ingestion import ingest
from rag_project.store import IndexMismatchError, VectorStore


def _ingest(store, settings, **kw):
    return ingest(store, settings.data_dir, settings.chunk_size, settings.chunk_overlap, **kw)


def test_first_ingest_adds_documents(store, settings):
    report = _ingest(store, settings)
    assert report.added == ["handbook.txt"]
    assert report.total_chunks == store.count() > 0


def test_reingest_skips_unchanged_files(store, settings):
    _ingest(store, settings)
    report = _ingest(store, settings)
    assert report.unchanged == ["handbook.txt"]
    assert report.chunks_written == 0


def test_changed_file_is_reindexed_without_leftovers(store, settings, data_dir):
    _ingest(store, settings)
    (data_dir / "handbook.txt").write_text("POLICY\nOnly one line now.")
    report = _ingest(store, settings)
    assert report.updated == ["handbook.txt"]
    assert store.count() == 1


def test_deleted_file_is_removed_from_index(store, settings, data_dir):
    (data_dir / "extra.md").write_text("EXTRA\nSome extra notes.")
    _ingest(store, settings)
    (data_dir / "extra.md").unlink()
    report = _ingest(store, settings)
    assert report.removed == ["extra.md"]
    assert "extra.md" not in store.source_hashes()


def test_rebuild_reembeds_everything(store, settings):
    _ingest(store, settings)
    report = _ingest(store, settings, rebuild=True)
    assert report.added == ["handbook.txt"]


def test_index_built_with_other_embedding_model_is_rejected(store, settings):
    _ingest(store, settings)

    class OtherEmbedder:
        name = "other-model"

        def encode(self, texts):
            return [[0.0] * 64 for _ in texts]

    with pytest.raises(IndexMismatchError):
        VectorStore(settings.chroma_dir, settings.collection_name, OtherEmbedder())
