"""Persistent SQLite FTS5 BM25 sparse index for 1,000+ document scalability."""

import re
import sqlite3
from pathlib import Path
from typing import Any

from .core.config import get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _build_fts_query(question: str) -> str:
    tokens = _TOKEN_RE.findall(question.lower())
    # Deduplicate preserving order, join with OR for broad recall + BM25 ranking
    unique = list(dict.fromkeys(tokens))
    return " OR ".join(f'"{t}"' for t in unique[:24])


class FTS5SparseIndex:
    """Disk-backed SQLite FTS5 inverted index with native C-level BM25 scoring."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else settings.fts_db_path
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
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    vector_id UNINDEXED,
                    source_key UNINDEXED,
                    doc_id UNINDEXED,
                    chunk_id UNINDEXED,
                    page UNINDEXED,
                    source UNINDEXED,
                    content
                )
                """
            )

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks_fts").fetchone()
            return int(row["cnt"]) if row else 0

    def upsert_chunks(self, chunks: list[Any], vector_ids: list[str]) -> None:
        if not chunks:
            return
        rows = []
        for chunk, vid in zip(chunks, vector_ids, strict=True):
            meta = getattr(chunk, "metadata", {}) or {}
            rows.append(
                (
                    vid,
                    str(meta.get("source_key", "")),
                    str(meta.get("doc_id", "")),
                    str(meta.get("chunk_id", "")),
                    str(meta.get("page")) if meta.get("page") is not None else "",
                    str(meta.get("source", "unknown")),
                    getattr(chunk, "page_content", ""),
                )
            )
        with self._connect() as conn:
            # Remove any existing rows with same vector_id for idempotency
            conn.executemany("DELETE FROM chunks_fts WHERE vector_id = ?", [(vid,) for vid in vector_ids])
            conn.executemany(
                """
                INSERT INTO chunks_fts (vector_id, source_key, doc_id, chunk_id, page, source, content)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def delete_by_source(self, source_key: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks_fts WHERE source_key = ?", (source_key,))

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks_fts")

    def search(
        self,
        question: str,
        top_k: int = 5,
        *,
        source_key: str | None = None,
    ) -> list[dict[str, Any]]:
        fts_query = _build_fts_query(question)
        if not fts_query or top_k <= 0:
            return []

        sql = """
            SELECT vector_id, source_key, doc_id, chunk_id, page, source, content,
                   bm25(chunks_fts) AS rank_score
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
        """
        params: list[Any] = [fts_query]
        if source_key:
            sql += " AND source_key = ?"
            params.append(source_key)
        sql += " ORDER BY rank_score LIMIT ?"
        params.append(top_k)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            # SQLite FTS5 bm25() returns negative values (more negative = better match)
            pos_score = max(0.0, -float(row["rank_score"]))
            meta: dict[str, Any] = {
                "source": row["source"],
                "source_key": row["source_key"],
                "doc_id": row["doc_id"],
                "chunk_id": row["chunk_id"],
            }
            if row["page"]:
                meta["page"] = int(row["page"])
            results.append(
                {
                    "chunk": row["content"],
                    "metadata": meta,
                    "distance": round(1.0 / (1.0 + pos_score), 6),
                    "bm25_score": round(pos_score, 6),
                }
            )
        return results
