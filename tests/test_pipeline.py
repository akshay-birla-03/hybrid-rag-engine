import json
import os

import pytest

from hybrid_rag import RAGPipeline
from hybrid_rag.pipeline import RAGAnswer

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def _load_corpus():
    docs = []
    with open(os.path.join(DATA, "sample_corpus.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def test_pipeline_index_and_query():
    pipe = RAGPipeline.default()
    n = pipe.index(_load_corpus())
    assert n >= 8
    ans = pipe.query("What is the powerhouse of the cell?")
    assert isinstance(ans, RAGAnswer)
    assert "mitochondria" in ans.text.lower()
    assert "cell-biology" in ans.citations


def test_query_before_index_raises():
    pipe = RAGPipeline.default()
    with pytest.raises(RuntimeError):
        pipe.query("anything")


def test_answer_serialization_roundtrip():
    pipe = RAGPipeline.default()
    pipe.index(_load_corpus())
    ans = pipe.query("How does BM25 rank documents?")
    d = ans.to_dict()
    assert set(d.keys()) == {"query", "answer", "citations", "contexts"}
    assert json.loads(json.dumps(d))["query"] == ans.query


def test_top_k_limits_contexts():
    pipe = RAGPipeline.default()
    pipe.index(_load_corpus())
    ans = pipe.query("retrieval", top_k=2)
    assert len(ans.contexts) <= 2
