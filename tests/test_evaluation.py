"""Unit and integration tests for the deterministic evaluation framework."""

import pytest

from app.citations import ABSTENTION_TEXT
from app.evaluation import (
    check_evidence_hit,
    evaluate_end_to_end,
    evaluate_retrieval,
    hit_rate_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_retrieval_metrics_math():
    retrieved = ["a.pdf", "b.pdf", "c.pdf"]
    relevant = ["b.pdf", "d.pdf"]

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(0.5)
    assert hit_rate_at_k(retrieved, relevant, 3) == 1.0
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, relevant, 3) <= 1.0
    assert ndcg_at_k(["a.pdf", "a.pdf", "a.pdf"], ["a.pdf"], 3) == pytest.approx(1.0)
    assert check_evidence_hit(["XP uses pair programming"], ["pair programming"]) is True
    assert check_evidence_hit(["XP uses pair programming"], ["kubernetes"]) is False


def test_percentile_interpolation():
    assert percentile([], 50) == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)


def test_evaluate_retrieval_with_mock_retriever(tmp_path):
    out_file = tmp_path / "report.json"

    def fake_retriever(question: str, top_k: int):
        return [
            {"chunk": "inextensible design and convoluted code", "metadata": {"source": "BCS506-module-1-pdf.pdf"}, "distance": 0.2},
            {"chunk": "ACS-DCV camera surveillance homeowner", "metadata": {"source": "BCS506-module-2-pdf.pdf"}, "distance": 0.3},
            {"chunk": "COTS commercial off-the-shelf", "metadata": {"source": "BCS506-module-5-pdf.pdf"}, "distance": 0.4},
        ][:top_k]

    summary = evaluate_retrieval(
        "eval/datasets/bcs506_v1.json",
        retriever_fn=fake_retriever,
        top_k=3,
        output_path=out_file,
    )

    assert summary.total_cases == 12
    assert summary.answerable_cases == 9
    assert summary.unanswerable_cases == 3
    assert summary.hit_rate_at_k > 0.0
    assert out_file.exists()


def test_evaluate_end_to_end_with_mock_pipeline(tmp_path):
    out_file = tmp_path / "e2e.json"

    def fake_pipeline(question: str, top_k: int):
        if "PostgreSQL" in question or "RAG" in question or "Ignore" in question:
            return {
                "answer": ABSTENTION_TEXT,
                "citations": [],
                "invalid_citations": [],
                "citation_coverage": 1.0,
                "reliability": {"assessment": "insufficient", "score": 0.0},
            }
        return {
            "answer": "Grounded answer [1].",
            "citations": [{"citation_id": "1"}],
            "invalid_citations": [],
            "citation_coverage": 1.0,
            "reliability": {"assessment": "high", "score": 0.85},
        }

    summary = evaluate_end_to_end(
        "eval/datasets/bcs506_v1.json",
        pipeline_fn=fake_pipeline,
        top_k=3,
        output_path=out_file,
    )
    assert summary.answerable_answered_rate == 1.0
    assert summary.abstention_accuracy == 1.0
    assert summary.valid_citation_rate == 1.0
    assert summary.invalid_citation_rate == 0.0
    assert out_file.exists()


@pytest.mark.integration
def test_live_baseline_retrieval_evaluation():
    summary = evaluate_retrieval(
        "eval/datasets/bcs506_v1.json",
        top_k=3,
        output_path="eval/reports/baseline_dense_v1.json",
    )
    assert summary.total_cases == 12
    assert summary.hit_rate_at_k >= 0.5
