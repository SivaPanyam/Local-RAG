"""Unit and integration tests for the deterministic evaluation framework."""

import pytest

from app.evaluation import (
    check_evidence_hit,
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


@pytest.mark.integration
def test_live_baseline_retrieval_evaluation():
    summary = evaluate_retrieval(
        "eval/datasets/bcs506_v1.json",
        top_k=3,
        output_path="eval/reports/baseline_dense_v1.json",
    )
    assert summary.total_cases == 12
    assert summary.hit_rate_at_k >= 0.5
