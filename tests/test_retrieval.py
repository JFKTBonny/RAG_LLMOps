from rag_project.models import RetrievedChunk
from rag_project.retrieval import reciprocal_rank_fusion
from rag_project.store import tokenize


def _chunks(*ids):
    return [RetrievedChunk(id=i, text=i, metadata={}) for i in ids]


def test_rrf_prefers_documents_found_by_both_retrievers():
    dense = _chunks("a", "b", "c")
    sparse = _chunks("c", "d", "b")
    fused = [c.id for c in reciprocal_rank_fusion([dense, sparse], k=60)]
    assert fused[:2] == ["c", "b"]  # in both lists
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_handles_empty_rankings():
    assert reciprocal_rank_fusion([[], []]) == []
    assert [c.id for c in reciprocal_rank_fusion([_chunks("x"), []])] == ["x"]


def test_tokenize_strips_punctuation_and_stopwords():
    assert tokenize("How many vacation days?") == ["vacation", "days"]
