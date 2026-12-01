"""Unit and integration tests for retrieval."""

import pytest

from app.retrieval import retrieve_documents


class _FakeCollection:
    def __init__(self, count_val: int, query_result=None):
        self._count = count_val
        self._query_result = query_result or {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        self.last_n_results = None

    def count(self) -> int:
        return self._count

    def query(self, query_embeddings, n_results):
        self.last_n_results = n_results
        return self._query_result


def test_retrieve_empty_question_returns_empty():
    assert retrieve_documents("   ", _FakeCollection(5)) == []


def test_retrieve_empty_collection_returns_empty():
    assert retrieve_documents("What is XP?", _FakeCollection(0)) == []


def test_retrieve_clamps_top_k_and_formats_results(monkeypatch):
    fake_col = _FakeCollection(
        count_val=2,
        query_result={
            "documents": [["chunk A", "chunk B"]],
            "metadatas": [[{"source": "a.pdf"}, {"source": "b.pdf"}]],
            "distances": [[0.2, 0.4]],
        },
    )
    monkeypatch.setattr("app.retrieval.create_embedding_model", lambda: object())
    monkeypatch.setattr("app.retrieval.create_embeddings", lambda texts, model: [[0.1, 0.2]])

    results = retrieve_documents("What is XP?", fake_col, top_k=5)
    assert fake_col.last_n_results == 2
    assert len(results) == 2
    assert results[0]["chunk"] == "chunk A"
    assert results[0]["distance"] == 0.2


@pytest.mark.integration
def test_live_retrieval():
    from app.vector_store import create_vector_store

    collection = create_vector_store()
    results = retrieve_documents("What is Extreme Programming?", collection, top_k=2)
    assert len(results) > 0
