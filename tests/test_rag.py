"""Unit and integration tests for the end-to-end RAG pipeline."""

import pytest

from app.rag_pipeline import ask_question


def test_ask_question_chat_route(monkeypatch):
    monkeypatch.setattr("app.rag_pipeline.classify_question", lambda q, **kw: "CHAT")
    monkeypatch.setattr("app.rag_pipeline.generate_answer", lambda p, **kw: "Hello! How can I help?")

    res = ask_question("Hello")
    assert res["route"] == "CHAT"
    assert res["sources"] == []
    assert res["citations"] == []
    assert res["answer"] == "Hello! How can I help?"
    assert len(res["trace_id"]) == 32
    assert [s["stage"] for s in res["stages"]] == ["classification", "generation"]


def test_ask_question_document_route(monkeypatch):
    monkeypatch.setattr("app.rag_pipeline.classify_question", lambda q, **kw: "DOCUMENT")
    monkeypatch.setattr("app.rag_pipeline.create_vector_store", lambda: object())
    monkeypatch.setattr(
        "app.rag_pipeline.retrieve_documents",
        lambda q, c, top_k=3, **kw: [
            {"chunk": "XP uses pair programming.", "metadata": {"source": "m3.pdf", "doc_id": "d3", "chunk_id": 0}, "distance": 0.25}
        ],
    )
    monkeypatch.setattr("app.rag_pipeline.generate_answer", lambda p, **kw: "XP uses pair programming [1].")

    res = ask_question("What does XP use?", top_k=3)
    assert res["route"] == "DOCUMENT"
    assert len(res["sources"]) == 1
    assert len(res["citations"]) == 1
    assert res["citations"][0]["citation_id"] == "1"
    assert res["reliability"]["score_type"] == "heuristic"
    assert [s["stage"] for s in res["stages"]] == [
        "classification",
        "vector_store",
        "retrieval",
        "reranking",
        "context_engineering",
        "prompt_construction",
        "generation",
        "citation_verification",
        "reliability_assessment",
    ]


@pytest.mark.integration
def test_live_rag_pipeline():
    res = ask_question("What is Extreme Programming (XP)?", top_k=3)
    assert res["route"] == "DOCUMENT"
    assert len(res["answer"]) > 0
    assert len(res["sources"]) > 0
    assert res["reliability"]["score_type"] == "heuristic"
