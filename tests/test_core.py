"""Unit tests for core configuration, exceptions, and observability."""

import json
import logging

import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.exceptions import GenerationError, IngestionError, RAGError
from app.core.observability import JsonFormatter, RequestTracer


def test_settings_defaults():
    settings = Settings()
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 150
    assert settings.top_k == 5
    assert settings.context_max_tokens == 3000
    assert settings.embedding_dim == 384
    assert settings.ollama_generate_url == "http://localhost:11434/api/generate"


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "512")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "64")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.chunk_size == 512
        assert settings.chunk_overlap == 64
    finally:
        get_settings.cache_clear()


def test_settings_invalid_overlap():
    with pytest.raises(ValidationError):
        Settings(chunk_size=200, chunk_overlap=200)


def test_structured_exceptions():
    err = IngestionError("bad file", details={"file": "a.pdf"})
    assert isinstance(err, RAGError)
    assert err.to_dict() == {
        "error_code": "INGESTION_ERROR",
        "message": "bad file",
        "details": {"file": "a.pdf"},
    }

    gen_err = GenerationError("timeout")
    assert gen_err.code == "GENERATION_ERROR"


def test_request_tracer_records_stages_and_errors():
    tracer = RequestTracer()
    assert len(tracer.request_id) == 12
    assert len(tracer.trace_id) == 32

    with tracer.stage("step_one") as meta:
        meta["count"] = 3

    assert len(tracer.stages) == 1
    assert tracer.stages[0].status == "ok"
    assert tracer.stages[0].metadata == {"count": 3}

    with pytest.raises(RuntimeError), tracer.stage("step_fail"):
        raise RuntimeError("boom")

    assert tracer.stages[1].status == "error"
    assert tracer.stages[1].error == "boom"


def test_json_formatter_redacts_sensitive_keys():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="rag.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello",
        args=(),
        exc_info=None,
    )
    record.trace_id = "abc123"
    record.extra_data = {"prompt": "secret prompt", "top_k": 3}

    parsed = json.loads(formatter.format(record))
    assert parsed["trace_id"] == "abc123"
    assert parsed["data"]["prompt"] == "[REDACTED]"
    assert parsed["data"]["top_k"] == 3
