"""Unit tests for citation verification and heuristic reliability."""

from app.citations import ABSTENTION_TEXT, extract_citation_ids, verify_citations
from app.reliability import assess_reliability


def test_extract_and_verify_citations_detects_valid_and_fabricated():
    context_sources = [
        {"citation_id": "1", "chunk": "XP uses pair programming.", "metadata": {"source_key": "m3.pdf", "doc_id": "d3", "version": 1, "chunk_id": 0}, "distance": 0.2},
        {"citation_id": "2", "chunk": "Scrum uses sprints.", "metadata": {"source_key": "m3.pdf", "doc_id": "d3", "version": 1, "chunk_id": 1}, "distance": 0.3},
    ]

    report = verify_citations("XP uses pair programming [1]. It also uses sprints [99].", context_sources)
    assert report["abstained"] is False
    assert [c["citation_id"] for c in report["citations"]] == ["1"]
    assert report["invalid_citations"] == ["99"]
    assert report["citation_coverage"] == 1.0
    assert extract_citation_ids("See [2] and [1] and [2].") == ["2", "1"]


def test_verify_citations_and_reliability_on_abstention():
    context_sources = [{"citation_id": "1", "chunk": "Unrelated.", "metadata": {"source_key": "m1.pdf"}, "distance": 0.9}]
    report = verify_citations(ABSTENTION_TEXT, context_sources)
    assert report["abstained"] is True
    assert report["citations"] == []

    rel = assess_reliability(ABSTENTION_TEXT, context_sources, report)
    assert rel["assessment"] == "insufficient"
    assert rel["score_type"] == "heuristic"
    assert rel["score"] == 0.0


def test_reliability_high_when_strong_retrieval_and_valid_citations():
    context_sources = [
        {"citation_id": "1", "chunk": "XP uses pair programming.", "metadata": {"source_key": "m3.pdf", "doc_id": "d3", "chunk_id": 0}, "distance": 0.15, "rerank_score": 0.9}
    ]
    report = verify_citations("XP uses pair programming [1].", context_sources)
    rel = assess_reliability("XP uses pair programming [1].", context_sources, report)
    assert rel["score_type"] == "heuristic"
    assert rel["assessment"] == "high"
    assert rel["score"] >= 0.72
