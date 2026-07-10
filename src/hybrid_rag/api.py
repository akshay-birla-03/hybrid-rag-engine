"""FastAPI service exposing the RAG pipeline over HTTP.

Endpoints:
    GET  /health           -> liveness probe
    POST /index            -> index a batch of documents
    POST /query            -> answer a question with citations
    GET  /stats            -> index statistics
"""
from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pipeline import RAGPipeline


class Document(BaseModel):
    id: str
    text: str
    metadata: Dict[str, object] = Field(default_factory=dict)


class IndexRequest(BaseModel):
    documents: List[Document]


class IndexResponse(BaseModel):
    indexed_documents: int
    indexed_chunks: int


class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=50)


class ContextItem(BaseModel):
    chunk_id: str
    doc_id: str
    score: float
    text: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: List[str]
    contexts: List[ContextItem]


def create_app(pipeline: Optional[RAGPipeline] = None) -> FastAPI:
    app = FastAPI(
        title="Hybrid RAG Engine",
        version="0.1.0",
        description="Hybrid (BM25 + dense) retrieval-augmented generation service.",
    )
    state = {"pipeline": pipeline or RAGPipeline.default(), "docs": 0}

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    def stats() -> Dict[str, int]:
        return {
            "documents": state["docs"],
            "chunks": state["pipeline"].num_chunks,
        }

    @app.post("/index", response_model=IndexResponse)
    def index(req: IndexRequest) -> IndexResponse:
        docs = [{"id": d.id, "text": d.text, **d.metadata} for d in req.documents]
        n_chunks = state["pipeline"].index(docs)
        state["docs"] = len(docs)
        return IndexResponse(indexed_documents=len(docs), indexed_chunks=n_chunks)

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        try:
            answer = state["pipeline"].query(req.query, top_k=req.top_k)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        d = answer.to_dict()
        return QueryResponse(
            query=d["query"],
            answer=d["answer"],
            citations=d["citations"],
            contexts=[ContextItem(**c) for c in d["contexts"]],
        )

    return app


app = create_app()
