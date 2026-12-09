"""SQLite-backed Enterprise Knowledge Graph store with 1-2 hop traversal."""

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings

from .schema import DEFAULT_ONTOLOGY, OntologySchema, OntologyTriple


def _entity_id(canonical_name: str) -> str:
    return hashlib.sha256(canonical_name.lower().encode("utf-8")).hexdigest()[:16]


class OntologyGraphStore:
    """Persistent knowledge graph storing canonical entities, typed relations, and chunk provenance."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        schema: OntologySchema | None = None,
    ) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else settings.ontology_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.schema = schema or DEFAULT_ONTOLOGY
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entities (
                    entity_id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    aliases_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS triples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject_id TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object_id TEXT NOT NULL,
                    source_key TEXT NOT NULL DEFAULT '',
                    doc_id TEXT NOT NULL DEFAULT '',
                    chunk_id TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.85,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_triples_subj ON triples(subject_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_triples_obj ON triples(object_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_triples_src ON triples(source_key)")

    def upsert_triples(self, triples: list[OntologyTriple]) -> int:
        if not triples:
            return 0
        now = datetime.now(UTC).isoformat()
        count = 0
        with self._connect() as conn:
            for raw in triples:
                t = self.schema.validate_triple(raw)
                if not t.subject or not t.object or t.subject.lower() == t.object.lower():
                    continue
                sid = _entity_id(t.subject)
                oid = _entity_id(t.object)

                for eid, cname, etype in ((sid, t.subject, t.subject_type), (oid, t.object, t.object_type)):
                    conn.execute(
                        """
                        INSERT INTO entities (entity_id, canonical_name, entity_type, aliases_json)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(entity_id) DO UPDATE SET entity_type = excluded.entity_type
                        """,
                        (eid, cname, etype, json.dumps([cname])),
                    )

                conn.execute(
                    """
                    INSERT INTO triples (
                        subject_id, predicate, object_id, source_key, doc_id, chunk_id, confidence, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sid, t.predicate, oid, t.source_key, t.doc_id, t.chunk_id, t.confidence, now),
                )
                count += 1
        return count

    def delete_by_source(self, source_key: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM triples WHERE source_key = ?", (source_key,))

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM triples")
            conn.execute("DELETE FROM entities")

    def find_matching_entities(self, query: str) -> list[dict[str, Any]]:
        """Find ontology entities whose canonical name or known alias appears in query."""
        q_lower = query.lower()
        matched_ids: set[str] = set()

        for alias, canonical in self.schema.aliases.items():
            if alias in q_lower or canonical.lower() in q_lower:
                matched_ids.add(_entity_id(canonical))

        with self._connect() as conn:
            rows = conn.execute("SELECT entity_id, canonical_name, entity_type FROM entities").fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            if row["entity_id"] in matched_ids or row["canonical_name"].lower() in q_lower:
                results.append(dict(row))
        return results

    def neighbors(self, entity_name: str, *, max_hops: int = 2) -> list[dict[str, Any]]:
        """Traverse up to max_hops outgoing/incoming edges from canonicalized entity_name."""
        canonical = self.schema.canonicalize(entity_name)
        frontier = {_entity_id(canonical)}
        visited_entities = set(frontier)
        collected: list[dict[str, Any]] = []

        with self._connect() as conn:
            for _ in range(max_hops):
                if not frontier:
                    break
                placeholders = ",".join("?" for _ in frontier)
                id_list = list(frontier)
                rows = conn.execute(
                    f"""
                    SELECT t.predicate, t.source_key, t.doc_id, t.chunk_id, t.confidence,
                           s.entity_id AS s_id, s.canonical_name AS subject, s.entity_type AS subject_type,
                           o.entity_id AS o_id, o.canonical_name AS object, o.entity_type AS object_type
                    FROM triples t
                    JOIN entities s ON t.subject_id = s.entity_id
                    JOIN entities o ON t.object_id = o.entity_id
                    WHERE t.subject_id IN ({placeholders}) OR t.object_id IN ({placeholders})
                    """,
                    id_list + id_list,
                ).fetchall()

                next_frontier: set[str] = set()
                for r in rows:
                    collected.append(
                        {
                            "subject": r["subject"],
                            "subject_type": r["subject_type"],
                            "predicate": r["predicate"],
                            "object": r["object"],
                            "object_type": r["object_type"],
                            "source_key": r["source_key"],
                            "doc_id": r["doc_id"],
                            "chunk_id": r["chunk_id"],
                            "confidence": r["confidence"],
                        }
                    )
                    for nid in (r["s_id"], r["o_id"]):
                        if nid not in visited_entities:
                            visited_entities.add(nid)
                            next_frontier.add(nid)
                frontier = next_frontier

        return collected

    def list_triples(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.canonical_name AS subject, s.entity_type AS subject_type,
                       t.predicate, o.canonical_name AS object, o.entity_type AS object_type,
                       t.source_key, t.chunk_id, t.confidence
                FROM triples t
                JOIN entities s ON t.subject_id = s.entity_id
                JOIN entities o ON t.object_id = o.entity_id
                ORDER BY t.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            e_cnt = conn.execute("SELECT COUNT(*) AS c FROM entities").fetchone()["c"]
            t_cnt = conn.execute("SELECT COUNT(*) AS c FROM triples").fetchone()["c"]
        return {
            "ontology_version": self.schema.version,
            "entities": int(e_cnt),
            "triples": int(t_cnt),
        }
