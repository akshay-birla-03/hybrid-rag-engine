from hybrid_rag.chunking import Chunk, TextSplitter


def test_split_short_text_single_chunk():
    splitter = TextSplitter(chunk_size=512, chunk_overlap=32)
    chunks = splitter.split_text("This is a short sentence. And another one.")
    assert len(chunks) == 1
    assert "short sentence" in chunks[0]


def test_split_respects_chunk_size():
    splitter = TextSplitter(chunk_size=60, chunk_overlap=10)
    text = " ".join(f"Sentence number {i} here." for i in range(20))
    chunks = splitter.split_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)  # size + overlap slack


def test_split_documents_creates_provenance():
    splitter = TextSplitter(chunk_size=50, chunk_overlap=5)
    docs = [{"id": "doc1", "text": "Alpha beta gamma. Delta epsilon zeta. Eta theta iota.", "source": "unit"}]
    chunks = splitter.split_documents(docs)
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.doc_id == "doc1" for c in chunks)
    assert all(c.metadata.get("source") == "unit" for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_empty_text_produces_no_chunks():
    splitter = TextSplitter()
    assert splitter.split_text("   ") == []


def test_invalid_params_raise():
    import pytest

    with pytest.raises(ValueError):
        TextSplitter(chunk_size=0)
    with pytest.raises(ValueError):
        TextSplitter(chunk_size=10, chunk_overlap=10)


def test_long_single_sentence_is_hard_split():
    splitter = TextSplitter(chunk_size=30, chunk_overlap=5)
    text = "word " * 40  # one long run with no sentence boundary
    chunks = splitter.split_text(text)
    assert len(chunks) > 1
