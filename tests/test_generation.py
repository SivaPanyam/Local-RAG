"""Unit and integration tests for LLM generation and routing."""

from unittest.mock import MagicMock

import pytest
import requests

from app.core.exceptions import GenerationError
from app.generation import classify_question, generate_answer, generate_answer_stream


def test_generate_answer_success(monkeypatch):
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "  XP is agile.  "}
    mock_session = MagicMock()
    mock_session.post.return_value = mock_resp

    monkeypatch.setattr("app.generation._get_session", lambda: mock_session)
    assert generate_answer("Hello") == "XP is agile."


def test_classify_question_routes_chat_vs_document(monkeypatch):
    mock_resp = MagicMock()
    mock_session = MagicMock()
    mock_session.post.return_value = mock_resp
    monkeypatch.setattr("app.generation._get_session", lambda: mock_session)

    mock_resp.json.return_value = {"response": "CHAT"}
    assert classify_question("Hi there") == "CHAT"

    mock_resp.json.return_value = {"response": "DOCUMENT"}
    assert classify_question("Explain XP") == "DOCUMENT"

    # Ambiguous / malformed response fails safe to DOCUMENT
    mock_resp.json.return_value = {"response": "UNSURE"}
    assert classify_question("What is FDD?") == "DOCUMENT"


def test_post_ollama_retries_then_raises_generation_error(monkeypatch):
    mock_session = MagicMock()
    mock_session.post.side_effect = requests.ConnectionError("connection refused")
    monkeypatch.setattr("app.generation._get_session", lambda: mock_session)
    monkeypatch.setattr("app.generation.time.sleep", lambda _: None)

    with pytest.raises(GenerationError):
        generate_answer("Hello")


def test_generate_answer_stream_yields_tokens(monkeypatch):
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    mock_resp.iter_lines.return_value = [
        '{"response": "Hello ", "done": false}',
        '{"response": "world!", "done": true}',
    ]
    mock_session = MagicMock()
    mock_session.post.return_value = mock_resp
    monkeypatch.setattr("app.generation._get_session", lambda: mock_session)

    tokens = list(generate_answer_stream("Hi"))
    assert tokens == ["Hello ", "world!"]


@pytest.mark.integration
def test_live_generation():
    answer = generate_answer("Answer in one short sentence: What does RAG stand for?")
    assert len(answer) > 0
