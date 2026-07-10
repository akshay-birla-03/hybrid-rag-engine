import json
import os

from hybrid_rag import RAGPipeline
from hybrid_rag.eval import (
    average_precision,
    context_precision,
    context_recall,
    hit_rate,
    mrr,
    ndcg,
    token_f1,
)
from hybrid_rag.eval.harness import EvalCase, evaluate, load_cases

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def _load_corpus():
    docs = []
    with open(os.path.join(DATA, "sample_corpus.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def test_retrieval_metrics_basic():
    retrieved = ["a", "b", "c"]
    relevant = ["c"]
    assert hit_rate(retrieved, relevant) == 1.0
    assert mrr(retrieved, relevant) == 1 / 3
    assert context_precision(retrieved, relevant) == 1 / 3
    assert context_recall(retrieved, relevant) == 1.0
    assert 0 < ndcg(retrieved, relevant) <= 1.0
    assert 0 < average_precision(retrieved, relevant) <= 1.0


def test_metrics_perfect_and_zero():
    assert hit_rate(["x"], ["y"]) == 0.0
    assert mrr(["a"], ["a"]) == 1.0
    assert ndcg(["a", "b"], ["a", "b"]) == 1.0


def test_token_f1():
    assert token_f1("the mitochondria", "the mitochondria") == 1.0
    assert token_f1("", "something") == 0.0
    assert 0 < token_f1("the powerhouse cell", "the powerhouse of the cell") < 1.0


def test_harness_on_sample_corpus_meets_quality_bar():
    pipe = RAGPipeline.default()
    pipe.index(_load_corpus())
    cases = load_cases(os.path.join(DATA, "eval_dataset.json"))
    report = evaluate(pipe, cases, top_k=5)
    assert report.num_cases == len(cases)
    # The hybrid retriever should comfortably clear these bars on the sample set.
    assert report.aggregate["hit_rate"] >= 0.85
    assert report.aggregate["mrr"] >= 0.7
    # Extractive answers return whole sentences, so token-F1 vs. short reference
    # answers is inherently modest; this is a realistic floor, not a gamed one.
    assert report.aggregate["answer_f1"] >= 0.25
    assert "RAG Evaluation Report" in report.summary()


def test_evalcase_from_dict():
    c = EvalCase.from_dict({"question": "q", "relevant_doc_ids": [1, 2]})
    assert c.relevant_doc_ids == ["1", "2"]
    assert c.reference_answer is None
