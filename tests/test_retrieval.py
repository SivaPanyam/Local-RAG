"""Unit and integration tests for dense, sparse (BM25), and hybrid (RRF) retrieval."""

import pytest

from app.retrieval import BM25Index, reciprocal_rank_fusion, retrieve_documents


class _FakeCollection:
    def __init__(self, count_val: int, query_result=None, get_result=None):
        self._count = count_val
        self._query_result = query_result or {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        self._get_result = get_result
        self.last_n_results = None

    def count(self) -> int:
        return self._count

    def query(self, query_embeddings, n_results, where=None):
        self.last_n_results = n_results
        return self._query_result

    def get(self, include=None, where=None):
        return self._get_result or {"documents": [], "metadatas": []}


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

    results = retrieve_documents("What is XP?", fake_col, top_k=5, strategy="dense")
    assert fake_col.last_n_results == 2
    assert len(results) == 2
    assert results[0]["chunk"] == "chunk A"
    assert results[0]["distance"] == 0.2


def test_bm25_index_ranks_exact_keyword_match_highest():
    docs = [
        "Software quality is important in modern camera systems.",
        "The SafeHome ACS-DCV use case displays camera surveillance views.",
        "Agile teams hold daily Scrum meetings.",
    ]
    metas = [{"source": "m5.pdf"}, {"source": "m2.pdf"}, {"source": "m3.pdf"}]
    index = BM25Index(docs, metas)

    hits = index.search("ACS-DCV camera surveillance", top_k=2)
    assert len(hits) == 2
    assert hits[0]["metadata"]["source"] == "m2.pdf"
    assert hits[0]["bm25_score"] > hits[1]["bm25_score"]


def test_reciprocal_rank_fusion_combines_dense_and_sparse():
    dense = [
        {"chunk": "C1", "metadata": {"source": "s1", "chunk_id": 0}, "distance": 0.1},
        {"chunk": "C2", "metadata": {"source": "s2", "chunk_id": 0}, "distance": 0.2},
    ]
    sparse = [
        {"chunk": "C2", "metadata": {"source": "s2", "chunk_id": 0}, "distance": 0.3, "bm25_score": 4.2},
        {"chunk": "C3", "metadata": {"source": "s3", "chunk_id": 0}, "distance": 0.5, "bm25_score": 2.1},
    ]
    fused = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_k=3)
    # C2 appears in both lists, so it should rank first
    assert fused[0]["chunk"] == "C2"
    assert "dense_rank" in fused[0] and "sparse_rank" in fused[0]


def test_hybrid_retrieval_uses_both_dense_and_sparse(monkeypatch):
    fake_col = _FakeCollection(
        count_val=2,
        query_result={
            "documents": [["Agile XP practices", "ACS-DCV camera views"]],
            "metadatas": [[{"source": "m3.pdf", "chunk_id": 0}, {"source": "m2.pdf", "chunk_id": 1}]],
            "distances": [[0.2, 0.5]],
        },
        get_result={
            "documents": ["Agile XP practices", "ACS-DCV camera views"],
            "metadatas": [{"source": "m3.pdf", "chunk_id": 0}, {"source": "m2.pdf", "chunk_id": 1}],
        },
    )
    monkeypatch.setattr("app.retrieval.create_embedding_model", lambda: object())
    monkeypatch.setattr("app.retrieval.create_embeddings", lambda texts, model: [[0.1, 0.2]])

    results = retrieve_documents("ACS-DCV", fake_col, top_k=2, strategy="hybrid")
    assert len(results) == 2
    assert any("rrf_score" in r for r in results)


@pytest.mark.integration
def test_live_retrieval():
    from app.vector_store import create_vector_store

    collection = create_vector_store()
    results = retrieve_documents("What is Extreme Programming?", collection, top_k=2)
    assert len(results) > 0
