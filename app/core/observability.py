"""Structured JSON logging and request-level stage tracing."""

import json
import logging
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from .config import get_settings
from .models import StageTrace

_REDACTED_KEYS = frozenset({"prompt", "raw_text", "api_key", "token", "password"})


def _redact(data: dict[str, Any]) -> dict[str, Any]:
    return {
        k: ("[REDACTED]" if k.lower() in _REDACTED_KEYS else v)
        for k, v in data.items()
    }


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with optional trace context."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        trace_id = getattr(record, "trace_id", None)
        if trace_id:
            payload["trace_id"] = trace_id
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload["data"] = _redact(extra_data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str) -> logging.Logger:
    """Return a configured JSON logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        settings = get_settings()
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, settings.log_level, logging.INFO))
        logger.propagate = False
    return logger


class RequestTracer:
    """Tracks request correlation IDs and per-stage execution timings."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.request_id: str = uuid.uuid4().hex[:12]
        self.trace_id: str = uuid.uuid4().hex
        self.start_time: float = time.perf_counter()
        self.stages: list[StageTrace] = []
        self._logger = logger or get_logger("rag.tracer")

    @contextmanager
    def stage(self, name: str, metadata: dict[str, Any] | None = None):
        """Time a pipeline stage and record its status and metadata."""
        t0 = time.perf_counter()
        stage_meta = dict(metadata or {})
        try:
            yield stage_meta
            duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            trace = StageTrace(
                stage=name,
                duration_ms=duration_ms,
                status="ok",
                metadata=stage_meta,
            )
            self.stages.append(trace)
            self._logger.info(
                f"stage={name} status=ok duration_ms={duration_ms}",
                extra={"trace_id": self.trace_id, "extra_data": stage_meta},
            )
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            trace = StageTrace(
                stage=name,
                duration_ms=duration_ms,
                status="error",
                metadata=stage_meta,
                error=str(exc),
            )
            self.stages.append(trace)
            self._logger.error(
                f"stage={name} status=error duration_ms={duration_ms} error={exc}",
                extra={"trace_id": self.trace_id, "extra_data": stage_meta},
            )
            raise

    @property
    def total_latency_ms(self) -> float:
        return round((time.perf_counter() - self.start_time) * 1000, 2)
