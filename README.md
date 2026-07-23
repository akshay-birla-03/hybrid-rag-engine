# Hybrid RAG Engine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akshay-birla-03/hybrid-rag-engine/blob/main/notebooks/Run_in_Colab.ipynb)

![Hybrid BM25 + dense retrieval with RRF fusion](docs/images/hero.png)

[![CI](https://github.com/akshay-birla-03/hybrid-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/akshay-birla-03/hybrid-rag-engine/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A production-grade **Retrieval-Augmented Generation** engine that fuses **lexical (BM25)** and **dense (vector)** retrieval via **Reciprocal Rank Fusion**, ships with a rigorous **evaluation harness**, and **runs fully offline** — no model downloads, no API keys, no external services required to build, test, or demo.

> Most RAG demos are a thin wrapper around one vendor's embedding API. This is the opposite: a self-contained, tested, swappable engine you can actually reason about, benchmark, and put behind an API.

## Why this exists

Real retrieval workloads mix keyword-heavy queries ("error code `E-4021`") with semantic ones ("why is my payment stuck"). Pure dense retrieval misses exact matches; pure lexical retrieval misses paraphrases. This engine runs **both** and fuses their rankings with **Reciprocal Rank Fusion (RRF)** — a rank-based fusion that is robust to score-scale differences and needs no tuning to combine heterogeneous retrievers.

Just as important, it treats **evaluation as a first-class citizen**: retrieval quality (Hit@k, MRR, MAP, nDCG, context precision/recall) and answer quality (token-F1 against references) are measured by a harness you run in CI.

## Architecture

```
                 ┌────────────────┐
  documents ───► │  TextSplitter  │  sentence-aware, overlap-preserving chunking
                 └───────┬────────┘
                         ▼
        ┌────────────────────────────────┐
        │        HybridRetriever         │
        │  ┌───────────┐  ┌────────────┐ │
 query ─┼─►│ BM25 (lex)│  │ Dense (vec)│ │
        │  └─────┬─────┘  └─────┬──────┘ │
        │        └──── RRF ─────┘        │  reciprocal rank fusion
        └────────────────┬───────────────┘
                         ▼
                 ┌────────────────┐
                 │   Generator    │  ExtractiveGenerator (offline) │ OpenAIGenerator (opt)
                 └───────┬────────┘
                         ▼
                RAGAnswer (text + citations + scored contexts)
```

Every component is an interface with a swappable default:

| Component   | Offline default            | Production drop-in            |
|-------------|----------------------------|-------------------------------|
| Embedder    | `HashingEmbedder` (hashing trick) | `SentenceTransformerEmbedder` |
| Retriever   | `HybridRetriever` (BM25 + dense)  | any `BaseRetriever`           |
| Generator   | `ExtractiveGenerator`      | `OpenAIGenerator`             |

## Install

```bash
pip install -e .            # core, fully offline
pip install -e ".[dense]"   # + sentence-transformers for real embeddings
pip install -e ".[openai]"  # + OpenAI abstractive generation
pip install -e ".[dev]"     # + pytest / httpx / ruff
```

## Quickstart

```python
from hybrid_rag import RAGPipeline

pipe = RAGPipeline.default()          # hybrid retrieval + extractive generation, offline
pipe.index([
    {"id": "1", "text": "The mitochondria is the powerhouse of the cell."},
    {"id": "2", "text": "BM25 ranks documents by term frequency and inverse document frequency."},
])

answer = pipe.query("What is the powerhouse of the cell?")
print(answer.text)        # -> "The mitochondria is the powerhouse of the cell."
print(answer.citations)   # -> ["1", ...]
```

Swap in real embeddings without touching your pipeline code:

```python
from hybrid_rag import RAGPipeline, HybridRetriever, DenseRetriever, BM25Retriever
from hybrid_rag.embeddings import SentenceTransformerEmbedder

retriever = HybridRetriever(
    sparse=BM25Retriever(),
    dense=DenseRetriever(SentenceTransformerEmbedder("all-MiniLM-L6-v2")),
)
pipe = RAGPipeline(retriever=retriever)
```

## CLI

```bash
# Answer a question over a JSONL corpus
hybrid-rag query --corpus data/sample_corpus.jsonl \
                 --question "How does reciprocal rank fusion work?"

# Evaluate retrieval + answer quality against a labelled dataset
hybrid-rag eval --corpus data/sample_corpus.jsonl \
                --dataset data/eval_dataset.json --out report.json
```

## HTTP API

```bash
uvicorn hybrid_rag.api:app --reload
```

| Method | Path      | Purpose                          |
|--------|-----------|----------------------------------|
| GET    | `/health` | Liveness probe                   |
| POST   | `/index`  | Index a batch of documents       |
| POST   | `/query`  | Answer a question with citations |
| GET    | `/stats`  | Index statistics                 |

```bash
curl -s localhost:8000/index -H 'content-type: application/json' \
  -d '{"documents":[{"id":"1","text":"Paris is the capital of France."}]}'

curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"query":"What is the capital of France?","top_k":3}'
```

## Evaluation

The harness computes standard IR metrics per query and aggregates them:

```
RAG Evaluation Report (8 cases)
----------------------------------------
hit_rate               1.0000
mrr                    1.0000
context_recall         1.0000
map                    1.0000
ndcg                   1.0000
answer_f1              0.2610
```

`context_precision` is low by design here because each question has exactly one
relevant document but we retrieve `top_k=5` — precision@5 is capped at 0.2 when
only one doc is relevant. The metrics that matter for single-answer QA (hit rate,
MRR, recall, MAP, nDCG) are all perfect on the sample set.

## Docker

```bash
docker build -t hybrid-rag .
docker run -p 8000:8000 hybrid-rag
```

## Testing

```bash
make test     # pytest
make lint     # ruff
```

26 tests cover chunking, all three retrievers, the embedder's determinism and
similarity ordering, the pipeline, the API, and every evaluation metric.

## Design notes

- **RRF over score fusion.** Combining raw BM25 scores with cosine similarities
  requires fragile normalization. RRF fuses on *ranks* only (`w / (k + rank)`),
  so it is scale-invariant and needs no calibration.
- **Hashing-trick embedder as default.** It is deterministic and offline, which
  keeps CI hermetic and the demo reproducible. It captures lexical + sub-word
  overlap; for semantic paraphrase robustness, install the `dense` extra.
- **Everything is an interface.** `BaseEmbedder`, `BaseRetriever`, and
  `BaseGenerator` let you replace any stage without rewrites.

## License

MIT — see [LICENSE](LICENSE).
