"""RAG evaluation subpackage: retrieval and answer-quality metrics + harness."""
from .metrics import (
    average_precision,
    context_precision,
    context_recall,
    hit_rate,
    mrr,
    ndcg,
    token_f1,
)
from .harness import EvalCase, EvalReport, evaluate

__all__ = [
    "average_precision",
    "context_precision",
    "context_recall",
    "hit_rate",
    "mrr",
    "ndcg",
    "token_f1",
    "EvalCase",
    "EvalReport",
    "evaluate",
]
