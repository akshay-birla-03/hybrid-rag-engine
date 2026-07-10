"""Answer generators.

The default :class:`ExtractiveGenerator` composes an answer from the retrieved
context without any external LLM call, keeping the pipeline fully offline and
deterministic. Swap in :class:`OpenAIGenerator` (optional) for abstractive
answers in production; the pipeline contract is identical.
"""
from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from typing import List, Sequence

from .retrievers import RetrievalResult

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+")


def _keywords(text: str) -> set:
    return set(_WORD.findall(text.lower()))


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, query: str, contexts: Sequence[RetrievalResult]) -> str: ...


class ExtractiveGenerator(BaseGenerator):
    """Select the most query-relevant sentences from the retrieved context.

    Scores every candidate sentence by keyword overlap with the query (weighted
    by the rank of the context it came from) and returns the top sentences as a
    concise extractive answer. Fully deterministic and offline.
    """

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def generate(self, query: str, contexts: Sequence[RetrievalResult]) -> str:
        if not contexts:
            return "I could not find relevant information to answer that."
        q_kw = _keywords(query)
        candidates: List[tuple] = []
        for ctx in contexts:
            rank_weight = 1.0 / (1 + ctx.rank)
            for sentence in _SENTENCE.split(ctx.chunk.text):
                sentence = sentence.strip()
                if not sentence:
                    continue
                overlap = len(q_kw & _keywords(sentence))
                if overlap == 0:
                    continue
                score = overlap * rank_weight
                candidates.append((score, sentence))

        if not candidates:
            # Fall back to the single best-ranked context snippet.
            return contexts[0].chunk.text.strip()

        seen = set()
        picked: List[str] = []
        for _, sentence in sorted(candidates, key=lambda x: x[0], reverse=True):
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            picked.append(sentence)
            if len(picked) >= self.max_sentences:
                break
        return " ".join(picked)


class OpenAIGenerator(BaseGenerator):  # pragma: no cover - optional/network
    """Abstractive generation via the OpenAI API (optional).

    Reads the API key from ``OPENAI_API_KEY``. Import and client construction are
    lazy so the base package never requires the SDK or network access.
    """

    _PROMPT = (
        "You are a helpful assistant. Answer the question using ONLY the context "
        "below. If the answer is not in the context, say you don't know.\n\n"
        "Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature

    def generate(self, query: str, contexts: Sequence[RetrievalResult]) -> str:
        from openai import OpenAI  # lazy import

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        context = "\n\n".join(f"[{i+1}] {c.chunk.text}" for i, c in enumerate(contexts))
        prompt = self._PROMPT.format(context=context, query=query)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()
