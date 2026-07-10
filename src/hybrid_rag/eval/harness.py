"""Evaluation harness: run a pipeline over labelled cases and aggregate metrics."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, List, Optional, Sequence

from . import metrics as M


@dataclass
class EvalCase:
    """One labelled evaluation example."""

    question: str
    relevant_doc_ids: List[str]
    reference_answer: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "EvalCase":
        return cls(
            question=str(d["question"]),
            relevant_doc_ids=[str(x) for x in d.get("relevant_doc_ids", [])],
            reference_answer=(
                str(d["reference_answer"]) if d.get("reference_answer") else None
            ),
        )


@dataclass
class EvalReport:
    """Aggregated metrics plus per-case detail."""

    aggregate: Dict[str, float]
    per_case: List[Dict[str, object]] = field(default_factory=list)
    num_cases: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "num_cases": self.num_cases,
            "aggregate": self.aggregate,
            "per_case": self.per_case,
        }

    def summary(self) -> str:
        lines = [f"RAG Evaluation Report ({self.num_cases} cases)", "-" * 40]
        for k, v in self.aggregate.items():
            lines.append(f"{k:<22} {v:.4f}")
        return "\n".join(lines)


def load_cases(path: str) -> List[EvalCase]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [EvalCase.from_dict(d) for d in raw]


def evaluate(pipeline, cases: Sequence[EvalCase], top_k: int = 5) -> EvalReport:
    """Run ``pipeline`` over ``cases`` and compute retrieval + answer metrics.

    The pipeline must expose ``retrieve(query, top_k)`` and ``query(query, top_k)``
    as :class:`hybrid_rag.RAGPipeline` does.
    """
    per_case: List[Dict[str, object]] = []
    acc: Dict[str, List[float]] = {
        "hit_rate": [],
        "mrr": [],
        "context_precision": [],
        "context_recall": [],
        "map": [],
        "ndcg": [],
        "answer_f1": [],
    }

    for case in cases:
        results = pipeline.retrieve(case.question, top_k=top_k)
        retrieved_doc_ids: List[str] = []
        for r in results:
            if r.chunk.doc_id not in retrieved_doc_ids:
                retrieved_doc_ids.append(r.chunk.doc_id)

        rel = case.relevant_doc_ids
        row: Dict[str, object] = {
            "question": case.question,
            "retrieved": retrieved_doc_ids,
            "relevant": rel,
            "hit_rate": M.hit_rate(retrieved_doc_ids, rel),
            "mrr": M.mrr(retrieved_doc_ids, rel),
            "context_precision": M.context_precision(retrieved_doc_ids, rel),
            "context_recall": M.context_recall(retrieved_doc_ids, rel),
            "map": M.average_precision(retrieved_doc_ids, rel),
            "ndcg": M.ndcg(retrieved_doc_ids, rel),
        }

        if case.reference_answer is not None:
            answer = pipeline.query(case.question, top_k=top_k)
            f1 = M.token_f1(answer.text, case.reference_answer)
            row["answer_f1"] = f1
            row["answer"] = answer.text
            acc["answer_f1"].append(f1)

        for key in ("hit_rate", "mrr", "context_precision", "context_recall", "map", "ndcg"):
            acc[key].append(float(row[key]))
        per_case.append(row)

    aggregate = {k: (mean(v) if v else 0.0) for k, v in acc.items()}
    return EvalReport(aggregate=aggregate, per_case=per_case, num_cases=len(cases))
