"""Pluggable text embedders.

The default :class:`HashingEmbedder` is a deterministic, dependency-free
embedding based on the hashing trick with sub-word n-gram features. It requires
no model download, which keeps CI hermetic and makes the whole pipeline runnable
offline. For production quality you can drop in :class:`SentenceTransformerEmbedder`
(optional dependency) without changing any downstream code.
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import List, Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


class BaseEmbedder(ABC):
    """Interface for embedding a batch of texts into a float matrix."""

    dim: int

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` L2-normalized float32 array."""

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class HashingEmbedder(BaseEmbedder):
    """Deterministic embedder using the hashing trick over word + char n-grams.

    Produces stable, offline embeddings whose cosine similarity meaningfully
    reflects lexical and sub-word overlap. Not a substitute for a trained model,
    but strong enough to exercise dense retrieval and to serve as a zero-setup
    default.
    """

    def __init__(self, dim: int = 256, char_ngram: int = 3, seed: int = 17) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.char_ngram = char_ngram
        self.seed = seed

    def _feature_hash(self, feature: str) -> int:
        h = hashlib.md5(f"{self.seed}:{feature}".encode("utf-8")).digest()
        return int.from_bytes(h[:8], "little")

    def _char_ngrams(self, token: str) -> List[str]:
        padded = f"^{token}$"
        n = self.char_ngram
        if len(padded) < n:
            return [padded]
        return [padded[i : i + n] for i in range(len(padded) - n + 1)]

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _tokenize(text)
        if not tokens:
            return vec
        for token in tokens:
            features = [f"w={token}"] + [f"c={g}" for g in self._char_ngrams(token)]
            for feat in features:
                hashed = self._feature_hash(feat)
                idx = hashed % self.dim
                sign = 1.0 if (hashed >> 1) & 1 else -1.0
                vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)


class SentenceTransformerEmbedder(BaseEmbedder):  # pragma: no cover - optional dep
    """Wrapper around ``sentence-transformers`` models (optional).

    Import is lazy so the package never hard-depends on the model library.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Install `sentence-transformers` to use SentenceTransformerEmbedder"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        emb = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True
        )
        return emb.astype(np.float32)
