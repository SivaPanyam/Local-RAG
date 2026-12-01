"""Typed domain models for the RAG pipeline."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    """Normalized document page or section produced by ingestion."""

    doc_id: str
    source_key: str
    source: str
    filename: str
    extension: str
    content_hash: str
    version: int = 1
    file_size_bytes: int = 0
    page: int | None = None
    page_content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestionFileReport(BaseModel):
    """Per-file status from an ingestion scan."""

    source_key: str
    status: Literal["new", "changed", "unchanged", "duplicate", "failed", "deleted"]
    doc_id: str | None = None
    content_hash: str | None = None
    version: int | None = None
    pages_loaded: int = 0
    error: str | None = None


class RetrievedChunk(BaseModel):
    """A single retrieved chunk with its metadata and similarity distance."""

    chunk_id: str = ""
    chunk: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    distance: float
    score: float | None = None


class StageTrace(BaseModel):
    """Execution telemetry for a single pipeline stage."""

    stage: str
    duration_ms: float
    status: Literal["ok", "error", "skipped"] = "ok"
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class QueryResponse(BaseModel):
    """Structured response returned by the RAG pipeline."""

    request_id: str
    trace_id: str
    route: Literal["CHAT", "DOCUMENT"]
    answer: str
    sources: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float
    model: str
    stages: list[StageTrace] = Field(default_factory=list)


class IndexingResult(BaseModel):
    """Summary of an indexing run."""

    documents: int
    chunks: int
    vectors: int
    added_files: int = 0
    updated_files: int = 0
    skipped_files: int = 0
    deleted_files: int = 0
    failed_files: int = 0
    duration_ms: float = 0.0
    errors: list[str] = Field(default_factory=list)
