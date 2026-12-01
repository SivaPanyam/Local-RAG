"""API contract tests for the FastAPI backend."""

from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)


def test_health_live():
    resp = client.get("/health/live")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_query_endpoint_contract(monkeypatch):
    monkeypatch.setattr(
        "app.api.ask_question",
        lambda q, top_k=3: {
            "request_id": "req123",
            "trace_id": "trace123",
            "answer": "XP is agile [1].",
            "status": "answered",
            "route": "DOCUMENT",
            "sources": [],
            "citations": [
                {
                    "citation_id": "1",
                    "document_id": "doc1",
                    "document_version": 1,
                    "source": "BCS506-module-3-pdf.pdf",
                    "page": 5,
                    "chunk_id": "0",
                    "evidence": "Extreme Programming is an agile approach.",
                }
            ],
            "invalid_citations": [],
            "citation_coverage": 1.0,
            "reliability": {
                "assessment": "high",
                "score_type": "heuristic",
                "score": 0.85,
                "signals": {},
                "explanation": "Strong match.",
            },
            "latency_ms": 42.0,
            "stages": [],
        },
    )

    resp = client.post("/api/v1/query", json={"question": "What is XP?", "top_k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "req123"
    assert body["citations"][0]["citation_id"] == "1"
    assert body["reliability"]["score_type"] == "heuristic"

    traces_resp = client.get("/api/v1/traces")
    assert traces_resp.status_code == 200
    assert any(t["trace_id"] == "trace123" for t in traces_resp.json()["traces"])


def test_evaluations_list_and_upload_validation():
    resp = client.get("/api/v1/evaluations")
    assert resp.status_code == 200
    assert "reports" in resp.json()

    bad_upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_upload.status_code == 422
    assert bad_upload.json()["error_code"] == "VALIDATION_ERROR"


def test_query_stream_endpoint_contract(monkeypatch):
    class _FakeVS:
        collection = object()

    monkeypatch.setattr("app.api.ChromaVectorStore", lambda: _FakeVS())
    monkeypatch.setattr(
        "app.api.retrieve_documents",
        lambda q, c, top_k=3: [
            {"chunk": "XP uses pair programming.", "metadata": {"source": "m3.pdf", "doc_id": "d3", "chunk_id": 0}, "distance": 0.2}
        ],
    )
    monkeypatch.setattr("app.api.generate_answer_stream", lambda p: iter(["XP uses ", "pair programming [1]."]))

    resp = client.post("/api/v1/query/stream", json={"question": "What does XP use?", "top_k": 3})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    text = resp.text
    assert "event: token" in text
    assert "event: done" in text
    assert '"citation_id": "1"' in text
