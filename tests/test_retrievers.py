import numpy as np

from hybrid_rag.chunking import Chunk
from hybrid_rag.embeddings import HashingEmbedder
from hybrid_rag.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
)


def _chunks():
    texts = {
        "a": "The cat sat on the warm mat by the fireplace.",
        "b": "Dogs are loyal companions and love to play fetch outdoors.",
        "c": "Machine learning models require large amounts of training data.",
        "d": "Neural networks are a class of machine learning algorithms.",
    }
    return [Chunk(id=k, text=v, doc_id=k, ordinal=0) for k, v in texts.items()]


def test_hashing_embedder_is_normalized_and_deterministic():
    emb = HashingEmbedder(dim=128)
    v1 = emb.encode(["hello world"])
    v2 = emb.encode(["hello world"])
    assert v1.shape == (1, 128)
    assert np.allclose(v1, v2)
    assert np.isclose(np.linalg.norm(v1[0]), 1.0, atol=1e-6)


def test_hashing_embedder_similarity_orders_correctly():
    emb = HashingEmbedder(dim=512)
    base = emb.encode_one("machine learning models")
    close = emb.encode_one("machine learning algorithms")
    far = emb.encode_one("the cat sat on the mat")
    assert float(base @ close) > float(base @ far)


def test_bm25_retrieves_lexical_match():
    r = BM25Retriever()
    r.index(_chunks())
    hits = r.retrieve("machine learning training data", top_k=2)
    assert hits
    assert hits[0].chunk.doc_id in {"c", "d"}
    assert hits[0].rank == 0


def test_dense_retriever_retrieves_semantic_match():
    r = DenseRetriever(HashingEmbedder(dim=512))
    r.index(_chunks())
    hits = r.retrieve("neural network algorithm", top_k=2)
    assert hits
    assert any(h.chunk.doc_id == "d" for h in hits)


def test_hybrid_beats_empty_on_mixed_query():
    hybrid = HybridRetriever(
        sparse=BM25Retriever(),
        dense=DenseRetriever(HashingEmbedder(dim=512)),
    )
    hybrid.index(_chunks())
    hits = hybrid.retrieve("machine learning", top_k=3)
    assert len(hits) >= 1
    ranks = [h.rank for h in hits]
    assert ranks == sorted(ranks)  # ranks are monotonic


def test_retrieve_on_empty_index_returns_empty():
    for r in (BM25Retriever(), DenseRetriever(), HybridRetriever()):
        assert r.retrieve("anything", top_k=5) == []


def test_bm25_idf_non_negative():
    r = BM25Retriever()
    r.index(_chunks())
    assert all(v >= 0 for v in r._idf.values())
