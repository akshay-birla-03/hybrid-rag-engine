from fastapi.testclient import TestClient

from hybrid_rag.api import create_app


def _client():
    return TestClient(create_app())


def test_health():
    r = _client().get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_query_before_index_returns_409():
    r = _client().post("/query", json={"query": "hi"})
    assert r.status_code == 409


def test_index_then_query_flow():
    client = _client()
    docs = {
        "documents": [
            {"id": "d1", "text": "The Eiffel Tower is located in Paris, France."},
            {"id": "d2", "text": "The Great Wall of China is visible over long distances."},
        ]
    }
    r = client.post("/index", json=docs)
    assert r.status_code == 200
    assert r.json()["indexed_documents"] == 2
    assert r.json()["indexed_chunks"] >= 2

    r = client.post("/query", json={"query": "Where is the Eiffel Tower?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert "paris" in body["answer"].lower()
    assert "d1" in body["citations"]

    stats = client.get("/stats").json()
    assert stats["documents"] == 2


def test_query_validation_rejects_bad_top_k():
    r = _client().post("/query", json={"query": "x", "top_k": 0})
    assert r.status_code == 422
