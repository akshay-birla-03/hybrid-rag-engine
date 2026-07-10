"""Command-line interface for indexing, querying, and evaluating."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List

from .pipeline import RAGPipeline
from .eval.harness import evaluate, load_cases


def _load_jsonl(path: str) -> List[Dict[str, object]]:
    docs = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def _build_pipeline(corpus_path: str) -> RAGPipeline:
    pipe = RAGPipeline.default()
    docs = _load_jsonl(corpus_path)
    n = pipe.index(docs)
    print(f"Indexed {len(docs)} documents into {n} chunks.", file=sys.stderr)
    return pipe


def cmd_query(args: argparse.Namespace) -> int:
    pipe = _build_pipeline(args.corpus)
    answer = pipe.query(args.question, top_k=args.top_k)
    print(json.dumps(answer.to_dict(), indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    pipe = _build_pipeline(args.corpus)
    cases = load_cases(args.dataset)
    report = evaluate(pipe, cases, top_k=args.top_k)
    print(report.summary())
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2)
        print(f"\nWrote detailed report to {args.out}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hybrid-rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    q = sub.add_parser("query", help="Answer a question over a corpus")
    q.add_argument("--corpus", required=True, help="Path to JSONL corpus")
    q.add_argument("--question", required=True)
    q.add_argument("--top-k", type=int, default=5)
    q.set_defaults(func=cmd_query)

    e = sub.add_parser("eval", help="Evaluate retrieval + answer quality")
    e.add_argument("--corpus", required=True, help="Path to JSONL corpus")
    e.add_argument("--dataset", required=True, help="Path to eval dataset JSON")
    e.add_argument("--top-k", type=int, default=5)
    e.add_argument("--out", default=None, help="Optional path for detailed JSON report")
    e.set_defaults(func=cmd_eval)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
