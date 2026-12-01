"""SQLite-backed document registry for incremental ingestion and version tracking."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .core.config import get_settings


class DocumentRegistry:
    """Tracks ingested documents, content hashes, versions, and statuses."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else settings.registry_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    source_key TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    error TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def get_by_source(self, source_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE source_key = ?",
                (source_key,),
            ).fetchone()
            return dict(row) if row else None

    def find_active_by_hash(self, content_hash: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_hash = ? AND status = 'active' LIMIT 1",
                (content_hash,),
            ).fetchone()
            return dict(row) if row else None

    def list_active_sources(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE status = 'active' ORDER BY source_key"
            ).fetchall()
            return [dict(r) for r in rows]

    def list_all(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY source_key").fetchall()
            return [dict(r) for r in rows]

    def upsert_record(
        self,
        *,
        source_key: str,
        doc_id: str,
        content_hash: str,
        version: int,
        file_size_bytes: int,
        chunk_count: int,
        status: str = "active",
        error: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    source_key, doc_id, content_hash, version,
                    file_size_bytes, chunk_count, status, error, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_key) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    content_hash = excluded.content_hash,
                    version = excluded.version,
                    file_size_bytes = excluded.file_size_bytes,
                    chunk_count = excluded.chunk_count,
                    status = excluded.status,
                    error = excluded.error,
                    updated_at = excluded.updated_at
                """,
                (
                    source_key,
                    doc_id,
                    content_hash,
                    version,
                    file_size_bytes,
                    chunk_count,
                    status,
                    error,
                    now,
                ),
            )

    def mark_deleted(self, source_key: str) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET status = 'deleted', updated_at = ? WHERE source_key = ?",
                (now, source_key),
            )

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM documents")
