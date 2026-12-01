"""Unit tests for query expansion, streaming pipeline, visualizations, and evidence highlighting."""

from app.query_intelligence import expand_query, normalize_query
from app.rag_pipeline import stream_ask_question
from app.ui.visualizations import (
    build_embedding_scatter_chart,
    build_experiment_comparison_chart,
    build_stage_latency_chart,
    compute_2d_projection_df,
    highlight_evidence_html,
)


def test_normalize_and_expand_query():
    assert normalize_query("  What   is   XP? \n") == "What is XP?"
    variants = expand_query(
        "What is XP?",
        n_variants=2,
        llm_fn=lambda p: "1. Extreme Programming overview\n2. Agile XP methodology",
    )
    assert variants == [
        "What is XP?",
        "Extreme Programming overview",
        "Agile XP methodology",
    ]


def test_stream_ask_question_document_route(monkeypatch):
    monkeypatch.setattr("app.rag_pipeline.classify_question", lambda q, **kw: "DOCUMENT")
    monkeypatch.setattr("app.rag_pipeline.create_vector_store", lambda: object())
    monkeypatch.setattr(
        "app.rag_pipeline.retrieve_documents",
        lambda q, c, top_k=3, **kw: [
            {"chunk": "XP uses pair programming.", "metadata": {"source": "m3.pdf", "doc_id": "d3", "chunk_id": 0}, "distance": 0.2}
        ],
    )
    monkeypatch.setattr("app.rag_pipeline.generate_answer_stream", lambda p, **kw: iter(["XP uses ", "pair programming [1]."]))

    events = list(stream_ask_question("What does XP use?", top_k=3))
    tokens = [e["token"] for e in events if e["type"] == "token"]
    done = [e["result"] for e in events if e["type"] == "done"][0]

    assert "".join(tokens) == "XP uses pair programming [1]."
    assert done["citations"][0]["citation_id"] == "1"
    assert done["reliability"]["score_type"] == "heuristic"


def test_visualizations_and_xss_safe_highlighting():
    df = compute_2d_projection_df(
        [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0]],
        ["Query", "Match", "Other"],
        ["a", "b", "c"],
    )
    assert len(df) == 3
    assert build_embedding_scatter_chart(df) is not None
    assert build_stage_latency_chart([{"stage": "retrieval", "duration_ms": 25.0, "status": "ok"}]) is not None
    assert build_experiment_comparison_chart([{"name": "hybrid", "metrics": {"precision_at_k": 1.0}}]) is not None

    highlighted = highlight_evidence_html("Extreme Programming", "<script>alert(1)</script> Extreme Programming")
    assert "<script>" not in highlighted
    assert "&lt;script&gt;" in highlighted
    assert "<mark" in highlighted
