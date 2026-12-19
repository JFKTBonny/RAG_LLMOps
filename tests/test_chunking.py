import pytest

from rag_project.chunking import TextBlock, chunk_document, is_heading, pack_sentences, split_sentences


@pytest.mark.parametrize(
    ("line", "expected"),
    [("VACATION AND LEAVE", True), ("CI CD PIPELINE", True), ("Employees get 20 days.", False),
     ("A", False), ("", False), ("NOTE: READ THIS.", False)],
)
def test_is_heading(line, expected):
    assert is_heading(line) is expected


def test_pack_sentences_respects_size_and_never_cuts_sentences():
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(10)]
    chunks = pack_sentences(sentences, chunk_size=20, overlap=0)
    assert all(len(c.split()) <= 20 for c in chunks)
    for chunk in chunks:
        assert chunk.endswith("words.")  # ends on a sentence boundary


def test_pack_sentences_overlap_repeats_trailing_sentence():
    sentences = ["one two three four five.", "six seven eight nine ten.", "eleven twelve thirteen fourteen fifteen."]
    chunks = pack_sentences(sentences, chunk_size=10, overlap=5)
    assert chunks[0] == "one two three four five. six seven eight nine ten."
    assert chunks[1].startswith("six seven eight nine ten.")


def test_pack_sentences_splits_overlong_sentence():
    chunks = pack_sentences([" ".join(["w"] * 25)], chunk_size=10, overlap=0)
    assert [len(c.split()) for c in chunks] == [10, 10, 5]


def test_pack_sentences_validates_arguments():
    with pytest.raises(ValueError):
        pack_sentences(["x"], chunk_size=10, overlap=10)


def test_split_sentences():
    assert split_sentences("One. Two!\nThree") == ["One.", "Two!", "Three"]


def test_chunk_document_sections_headers_and_pages():
    blocks = [
        TextBlock("VACATION\nYou get 20 days.", page=1),
        TextBlock("Still vacation text.\nREMOTE WORK\nWork from home.", page=2),
    ]
    chunks = chunk_document(blocks, "hb.pdf", "abc", chunk_size=50, overlap=0)
    assert [(c.section, c.page) for c in chunks] == [("Vacation", 1), ("Vacation", 2), ("Remote Work", 2)]
    assert chunks[0].text.startswith("[hb.pdf — Vacation]\n")
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_chunk_ids_are_deterministic_and_change_with_content():
    blocks = [TextBlock("Some text here.")]
    a = chunk_document(blocks, "f.txt", "hash1")
    b = chunk_document(blocks, "f.txt", "hash1")
    c = chunk_document(blocks, "f.txt", "hash2")
    assert a[0].id == b[0].id != c[0].id
