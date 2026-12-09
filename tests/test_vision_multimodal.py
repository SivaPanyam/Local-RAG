"""Unit tests for multimodal image validation, VLM captioning, and multi-model routing."""

from unittest.mock import MagicMock

import pytest

from app.core.exceptions import ValidationError
from app.ingestion import load_documents, validate_file
from app.rag_pipeline import ask_question
from app.vision import describe_image, generate_multimodal_answer


def test_validate_and_load_png_image(monkeypatch, tmp_path):
    png_file = tmp_path / "arch.png"
    png_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    bad_png = tmp_path / "fake.png"
    bad_png.write_bytes(b"NOT_A_PNG")
    with pytest.raises(ValidationError, match="Invalid PNG"):
        validate_file(bad_png, tmp_path)

    bad_png.unlink()
    monkeypatch.setattr("app.ingestion.describe_image", lambda p: "Diagram showing RAG architecture.")
    docs = load_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].metadata["modality"] == "image"
    assert docs[0].metadata["image_path"] == str(png_file)
    assert "RAG architecture" in docs[0].page_content


def test_vision_describe_and_multimodal_answer(monkeypatch, tmp_path):
    img = tmp_path / "chart.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 16)

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "Bar chart comparing BM25 vs Dense."}
    monkeypatch.setattr("app.vision.requests.post", lambda *a, **kw: mock_resp)

    assert "BM25" in describe_image(img)
    assert "BM25" in generate_multimodal_answer("Summarize", [img])


def test_rag_pipeline_routes_image_citations_to_vision_model(monkeypatch, tmp_path):
    img = tmp_path / "diagram.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

    monkeypatch.setattr("app.rag_pipeline.classify_question", lambda q, **kw: "DOCUMENT")
    monkeypatch.setattr("app.rag_pipeline.create_vector_store", lambda: object())
    monkeypatch.setattr(
        "app.rag_pipeline.retrieve_documents",
        lambda q, c, top_k=5, **kw: [
            {
                "chunk": "[Image: diagram.png]\nArchitecture diagram",
                "metadata": {"source": str(img), "source_key": "diagram.png", "doc_id": "d1", "chunk_id": 0, "modality": "image", "image_path": str(img)},
                "distance": 0.15,
            }
        ],
    )
    called = {}

    def fake_mm(prompt, image_paths, **kw):
        called["model"] = kw.get("model_name")
        called["images"] = len(image_paths)
        return "The diagram shows the architecture [1]."

    monkeypatch.setattr("app.rag_pipeline.generate_multimodal_answer", fake_mm)

    res = ask_question("Explain the diagram", top_k=3)
    assert called["model"] == "qwen2.5vl:3b"
    assert called["images"] == 1
    assert res["model"] == "qwen2.5vl:3b"
    assert res["citations"][0]["modality"] == "image"
