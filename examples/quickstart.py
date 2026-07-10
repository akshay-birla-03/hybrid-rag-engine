"""Quickstart: build an offline hybrid-RAG pipeline and evaluate it."""
import json
import os

from hybrid_rag import RAGPipeline
from hybrid_rag.eval.harness import evaluate, load_cases

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")


def load_corpus():
    docs = []
    with open(os.path.join(DATA, "sample_corpus.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def main():
    pipe = RAGPipeline.default()
    n_chunks = pipe.index(load_corpus())
    print(f"Indexed {n_chunks} chunks.\n")

    for question in [
        "What is the powerhouse of the cell?",
        "How does reciprocal rank fusion combine ranked lists?",
    ]:
        answer = pipe.query(question)
        print(f"Q: {question}")
        print(f"A: {answer.text}")
        print(f"   citations: {answer.citations}\n")

    cases = load_cases(os.path.join(DATA, "eval_dataset.json"))
    report = evaluate(pipe, cases, top_k=5)
    print(report.summary())


if __name__ == "__main__":
    main()
