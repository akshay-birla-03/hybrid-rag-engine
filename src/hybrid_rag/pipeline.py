"""End-to-end RAG pipeline wiring chunking, retrieval, and generation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .chunking import Chunk, TextSplitter
from .generator import BaseGenerator, ExtractiveGenerator
from .retrievers import BaseRetriever, HybridRetriever, RetrievalResult


@dataclass
class RAGAnswer:
    """A generated answer together with its supporting citations."""

    text: str
    query: str
    contexts: List[RetrievalResult] = field(default_factory=list)

    @property
    def citations(self) -> List[str]:
        return [c.chunk.doc_id for c in self.contexts]

    def to_dict(self) -> Dict[str, object]:
        return {
            "query": self.query,
            "answer": self.text,
            "citations": self.citations,
            "contexts": [
                {
                    "chunk_id": c.chunk.id,
                    "doc_id": c.chunk.doc_id,
                    "score": round(c.score, 6),
                    "text": c.chunk.text,
                }
                for c in self.contexts
            ],
        }


class RAGPipeline:
    """Compose a splitter, retriever, and generator into one queryable object."""

    def __init__(
        self,
        retriever: Optional[BaseRetriever] = None,
        generator: Optional[BaseGenerator] = None,
        splitter: Optional[TextSplitter] = None,
        top_k: int = 5,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.generator = generator or ExtractiveGenerator()
        self.splitter = splitter or TextSplitter()
        self.top_k = top_k
        self._chunks: List[Chunk] = []
        self._indexed = False

    @classmethod
    def default(cls) -> "RAGPipeline":
        """A fully offline, zero-config pipeline (hybrid retrieval + extractive)."""
        return cls()

    def index(self, documents: Sequence[Dict[str, object]]) -> int:
        """Chunk and index documents. Returns the number of chunks indexed."""
        self._chunks = self.splitter.split_documents(list(documents))
        self.retriever.index(self._chunks)
        self._indexed = True
        return len(self._chunks)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        if not self._indexed:
            raise RuntimeError("Pipeline is not indexed. Call index() first.")
        return self.retriever.retrieve(query, top_k=top_k or self.top_k)

    def query(self, query: str, top_k: Optional[int] = None) -> RAGAnswer:
        contexts = self.retrieve(query, top_k=top_k)
        text = self.generator.generate(query, contexts)
        return RAGAnswer(text=text, query=query, contexts=contexts)

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)
