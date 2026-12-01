"""Unit tests for the 17 Interactive RAG Learning Laboratories catalog."""

from app.ui.learning_labs import LAB_CATALOG


def test_learning_lab_catalog_has_all_17_modules():
    assert len(LAB_CATALOG) == 17
    required_keys = {"why", "math", "impl", "failure", "quiz_q", "quiz_opts", "quiz_ans"}
    for name, info in LAB_CATALOG.items():
        assert required_keys.issubset(info.keys()), f"Missing keys in {name}"
        assert 0 <= info["quiz_ans"] < len(info["quiz_opts"])
