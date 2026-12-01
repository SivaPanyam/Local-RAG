"""Unit tests for reranking and context engineering."""

from app.context import build_context, estimate_tokens
from app.reranking import rerank_documents


def test_rerank_documents_suppresses_duplicates_and_boosts_phrase_match():
    candidates = [
        {"chunk": "General software engineering concepts.", "metadata": {"source": "m1.pdf"}, "rrf_score": 0.03},
        {"chunk": "Extreme Programming (XP) uses continual testing.", "metadata": {"source": "m3.pdf"}, "rrf_score": 0.02},
        {"chunk": "Extreme Programming (XP) uses continual testing.", "metadata": {"source": "m3_dup.pdf"}, "rrf_score": 0.02},
    ]
    reranked = rerank_documents("Extreme Programming (XP)", candidates, top_k=3)
    assert len(reranked) == 2
    assert reranked[0]["metadata"]["source"] == "m3.pdf"
    assert "rerank_score" in reranked[0]


def test_build_context_respects_token_budget_and_lost_in_middle_ordering():
    docs = [
        {"chunk": "A" * 40, "metadata": {"source": "s1.pdf"}},
        {"chunk": "B" * 40, "metadata": {"source": "s2.pdf"}},
        {"chunk": "C" * 40, "metadata": {"source": "s3.pdf"}},
        {"chunk": "D" * 400, "metadata": {"source": "s4.pdf"}},
    ]
    selected, stats = build_context(docs, max_tokens=40, ordering="lost_in_middle")
    assert stats["selected_count"] == 3
    assert stats["dropped_count"] == 1
    assert estimate_tokens("A" * 40) == 10
    # Highest-ranked s1 at start, second-highest s2 at end, s3 in middle
    sources = [d["metadata"]["source"] for d in selected]
    assert sources == ["s1.pdf", "s3.pdf", "s2.pdf"]
    assert [d["citation_id"] for d in selected] == ["1", "2", "3"]
