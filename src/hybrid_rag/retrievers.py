"""Retrievers: sparse (BM25), dense (vector), and a hybrid fusion retriever.

The hybrid retriever combines the ranked lists of a lexical and a semantic
retriever using Reciprocal Rank Fusion (RRF), which is robust to score-scale
differences and consistently outperforms either retriever alone on mixed
keyword/semantic workloads.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .chunking import Chunk
from .embeddings import BaseEmbedder, HashingEmbedder, _tokenize


@dataclass
class RetrievalResult:
    """A retrieved chunk with its relevance score and rank."""

    chunk: Chunk
    score: float
    rank: int


class BaseRetriever(ABC):
    @abstractmethod
    def index(self, chunks: Sequence[Chunk]) -> None: ...

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]: ...

    def __len__(self) -> int:  # pragma: no cover - trivial
        return getattr(self, "_size", 0)


class BM25Retriever(BaseRetriever):
    """Okapi BM25 lexical retriever (pure-numpy, no external index)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: List[Chunk] = []
        self._doc_tokens: List[List[str]] = []
        self._df: Dict[str, int] = {}
        self._idf: Dict[str, float] = {}
        self._avg_len: float = 0.0
        self._size = 0

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._doc_tokens = [_tokenize(c.text) for c in self._chunks]
        self._size = len(self._chunks)
        self._df = {}
        for tokens in self._doc_tokens:
            for term in set(tokens):
                self._df[term] = self._df.get(term, 0) + 1
        n = max(self._size, 1)
        # BM25+ style idf that stays non-negative.
        self._idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in self._df.items()
        }
        lengths = [len(t) for t in self._doc_tokens]
        self._avg_len = (sum(lengths) / len(lengths)) if lengths else 0.0

    def _score(self, query_terms: Sequence[str], doc_idx: int) -> float:
        tokens = self._doc_tokens[doc_idx]
        if not tokens:
            return 0.0
        freq: Dict[str, int] = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1
        dl = len(tokens)
        score = 0.0
        for term in query_terms:
            if term not in freq:
                continue
            idf = self._idf.get(term, 0.0)
            tf = freq[term]
            denom = tf + self.k1 * (1 - self.b + self.b * dl / (self._avg_len or 1))
            score += idf * (tf * (self.k1 + 1)) / (denom or 1)
        return score

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        if self._size == 0:
            return []
        query_terms = _tokenize(query)
        scored = [
            (self._score(query_terms, i), i) for i in range(self._size)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        results: List[RetrievalResult] = []
        for rank, (score, idx) in enumerate(scored[:top_k]):
            if score <= 0:
                continue
            results.append(RetrievalResult(self._chunks[idx], float(score), rank))
        return results


class DenseRetriever(BaseRetriever):
    """Dense vector retriever using cosine similarity over an in-memory matrix."""

    def __init__(self, embedder: Optional[BaseEmbedder] = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self._chunks: List[Chunk] = []
        self._matrix: Optional[np.ndarray] = None
        self._size = 0

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._size = len(self._chunks)
        if self._size == 0:
            self._matrix = None
            return
        self._matrix = self.embedder.encode([c.text for c in self._chunks])

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        if self._size == 0 or self._matrix is None:
            return []
        q = self.embedder.encode_one(query)
        sims = self._matrix @ q  # matrix is L2-normalized, q is normalized
        order = np.argsort(-sims)[:top_k]
        results: List[RetrievalResult] = []
        for rank, idx in enumerate(order):
            score = float(sims[idx])
            if score <= 0:
                continue
            results.append(RetrievalResult(self._chunks[int(idx)], score, rank))
        return results


class HybridRetriever(BaseRetriever):
    """Fuse a sparse and a dense retriever with Reciprocal Rank Fusion.

    RRF score for a chunk = sum over retrievers of ``weight / (rrf_k + rank)``.
    ``rrf_k`` damps the contribution of low-ranked items; the default of 60 is
    the value from the original RRF paper and works well in practice.
    """

    def __init__(
        self,
        sparse: Optional[BaseRetriever] = None,
        dense: Optional[BaseRetriever] = None,
        rrf_k: int = 60,
        sparse_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        self.sparse = sparse or BM25Retriever()
        self.dense = dense or DenseRetriever()
        self.rrf_k = rrf_k
        self.sparse_weight = sparse_weight
        self.dense_weight = dense_weight
        self._size = 0

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.sparse.index(chunks)
        self.dense.index(chunks)
        self._size = len(chunks)

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        if self._size == 0:
            return []
        pool = max(top_k * 4, 20)
        sparse_hits = self.sparse.retrieve(query, top_k=pool)
        dense_hits = self.dense.retrieve(query, top_k=pool)

        fused: Dict[str, float] = {}
        chunk_by_id: Dict[str, Chunk] = {}

        for hits, weight in (
            (sparse_hits, self.sparse_weight),
            (dense_hits, self.dense_weight),
        ):
            for hit in hits:
                cid = hit.chunk.id
                chunk_by_id[cid] = hit.chunk
                fused[cid] = fused.get(cid, 0.0) + weight / (self.rrf_k + hit.rank)

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            RetrievalResult(chunk_by_id[cid], score, rank)
            for rank, (cid, score) in enumerate(ranked)
        ]
