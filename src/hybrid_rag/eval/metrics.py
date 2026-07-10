"""Information-retrieval and answer-quality metrics for RAG evaluation.

Retrieval metrics operate on ordered lists of retrieved document ids against a
set of relevant ids. Answer metrics compare a generated answer to a reference.
All functions are pure and dependency-light.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, List, Sequence

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    return _WORD.findall(text.lower())


def hit_rate(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1.0 if any relevant id appears in the retrieved list, else 0.0."""
    relevant = set(relevant)
    return 1.0 if any(r in relevant for r in retrieved) else 0.0


def mrr(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Reciprocal rank of the first relevant id (0 if none retrieved)."""
    relevant = set(relevant)
    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def context_precision(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Fraction of retrieved ids that are relevant."""
    if not retrieved:
        return 0.0
    relevant = set(relevant)
    hits = sum(1 for r in retrieved if r in relevant)
    return hits / len(retrieved)


def context_recall(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Fraction of relevant ids that were retrieved."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    retrieved_set = set(retrieved)
    hits = sum(1 for r in relevant if r in retrieved_set)
    return hits / len(relevant)


def average_precision(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Average precision over the ranked retrieval list."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    score = 0.0
    hits = 0
    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(relevant), len(retrieved)) if retrieved else 0.0


def ndcg(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Normalized Discounted Cumulative Gain with binary relevance."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    dcg = 0.0
    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(len(relevant), len(retrieved))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 between a predicted and a reference answer (SQuAD-style)."""
    pred = _tokens(prediction)
    ref = _tokens(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    ref_counts: dict = {}
    for t in ref:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    overlap = 0
    for t in pred:
        if ref_counts.get(t, 0) > 0:
            ref_counts[t] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)
