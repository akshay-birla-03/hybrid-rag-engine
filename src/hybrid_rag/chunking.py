"""Text chunking utilities for RAG indexing.

Provides a recursive, overlap-aware text splitter that respects sentence and
paragraph boundaries where possible, producing chunks suitable for retrieval.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE = re.compile(r"\s+")


@dataclass
class Chunk:
    """A unit of retrievable text with provenance metadata."""

    id: str
    text: str
    doc_id: str
    ordinal: int
    metadata: Dict[str, object] = field(default_factory=dict)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.text)


class TextSplitter:
    """Split documents into overlapping chunks on natural boundaries.

    The splitter first breaks text into sentences, then greedily packs sentences
    into chunks up to ``chunk_size`` characters, carrying ``chunk_overlap``
    characters of trailing context into the next chunk to preserve continuity.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def _normalize(text: str) -> str:
        return _WHITESPACE.sub(" ", text).strip()

    def _sentences(self, text: str) -> List[str]:
        text = self._normalize(text)
        if not text:
            return []
        parts = _SENTENCE_BOUNDARY.split(text)
        return [p for p in parts if p]

    def split_text(self, text: str) -> List[str]:
        sentences = self._sentences(text)
        if not sentences:
            return []

        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for sentence in sentences:
            # Hard-split a single sentence that exceeds the chunk size.
            if len(sentence) > self.chunk_size:
                if current:
                    chunks.append(" ".join(current))
                    current, current_len = [], 0
                for i in range(0, len(sentence), self.chunk_size - self.chunk_overlap):
                    chunks.append(sentence[i : i + self.chunk_size])
                continue

            projected = current_len + len(sentence) + (1 if current else 0)
            if projected > self.chunk_size and current:
                chunks.append(" ".join(current))
                # Build overlap tail from the end of the completed chunk.
                tail = " ".join(current)[-self.chunk_overlap :] if self.chunk_overlap else ""
                current = [tail] if tail else []
                current_len = len(tail)

            current.append(sentence)
            current_len += len(sentence) + 1

        if current:
            chunks.append(" ".join(current).strip())

        return [c for c in chunks if c.strip()]

    def split_documents(
        self, documents: List[Dict[str, object]]
    ) -> List[Chunk]:
        """Split a list of ``{"id", "text", ...}`` documents into ``Chunk``s."""
        out: List[Chunk] = []
        for doc in documents:
            doc_id = str(doc.get("id"))
            text = str(doc.get("text", ""))
            meta: Dict[str, object] = {
                k: v for k, v in doc.items() if k not in {"id", "text"}
            }
            for ordinal, piece in enumerate(self.split_text(text)):
                out.append(
                    Chunk(
                        id=f"{doc_id}::{ordinal}",
                        text=piece,
                        doc_id=doc_id,
                        ordinal=ordinal,
                        metadata=dict(meta),
                    )
                )
        return out
