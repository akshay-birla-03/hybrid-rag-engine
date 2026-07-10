"""Hybrid RAG Engine.

A production-grade, dependency-light Retrieval-Augmented Generation toolkit that
combines lexical (BM25) and dense (vector) retrieval via Reciprocal Rank Fusion,
ships with a rigorous evaluation harness, and runs fully offline for testing.

Public API:
    >>> from hybrid_rag import RAGPipeline
    >>> pipe = RAGPipeline.default()
    >>> pipe.index([{"id": "1", "text": "The mitochondria is the powerhouse of the cell."}])
    >>> answer = pipe.query("What is the powerhouse of the cell?")
    >>> print(answer.text)
"""
from .chunking import Chunk, TextSplitter
from .embeddings import BaseEmbedder, HashingEmbedder
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalResult,
)
from .pipeline import RAGPipeline, RAGAnswer
from .generator import BaseGenerator, ExtractiveGenerator

__version__ = "0.1.0"

__all__ = [
    "Chunk",
    "TextSplitter",
    "BaseEmbedder",
    "HashingEmbedder",
    "BM25Retriever",
    "DenseRetriever",
    "HybridRetriever",
    "RetrievalResult",
    "RAGPipeline",
    "RAGAnswer",
    "BaseGenerator",
    "ExtractiveGenerator",
    "__version__",
]
