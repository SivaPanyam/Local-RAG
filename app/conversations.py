"""Conversational RAG session management and history-aware query reformulation."""

import sqlite3
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .core.config import get_settings
from .generation import generate_answer
from .rag_pipeline import ask_question


class ConversationStore:
    """SQLite-backed session-isolated conversation history store."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else settings.conversations_db_path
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
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    trace_id TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                )
                """
            )

    def create_session(self, session_id: str | None = None) -> str:
        sid = session_id or uuid.uuid4().hex[:12]
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, created_at) VALUES (?, ?)",
                (sid, now),
            )
        return sid

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        trace_id: str | None = None,
    ) -> None:
        self.create_session(session_id)
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, trace_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, trace_id, now),
            )

    def get_history(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        settings = get_settings()
        max_msgs = (limit if limit is not None else settings.max_history_turns) * 2
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, trace_id, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, max_msgs),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.created_at, COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON s.session_id = m.session_id
                GROUP BY s.session_id
                ORDER BY s.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))


def reformulate_query(
    question: str,
    history: list[dict[str, Any]],
    llm_fn: Callable[[str], str] | None = None,
) -> str:
    """Rewrite a follow-up question into a standalone query using prior turns."""
    if not history:
        return question

    history_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    prompt = f"""Rewrite the FOLLOW-UP QUESTION into a standalone search query using the CONVERSATION HISTORY only to resolve pronouns or references.
Do NOT answer the question. Return ONLY the rewritten standalone question.

CONVERSATION HISTORY:
{history_text}

FOLLOW-UP QUESTION:
{question}

STANDALONE QUESTION:"""

    fn = llm_fn or (lambda p: generate_answer(p, temperature=0.0))
    rewritten = fn(prompt).strip()
    return rewritten if rewritten else question


def chat_with_rag(
    question: str,
    *,
    session_id: str | None = None,
    top_k: int | None = None,
    store: ConversationStore | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    retrieval_strategy: str | None = None,
) -> dict[str, Any]:
    """Execute a session-isolated conversational RAG turn."""
    conv_store = store or ConversationStore()
    sid = conv_store.create_session(session_id)
    history = conv_store.get_history(sid)

    standalone_query = reformulate_query(question, history) if history else question
    result = ask_question(
        standalone_query,
        top_k=top_k,
        model_name=model_name,
        temperature=temperature,
        retrieval_strategy=retrieval_strategy,
    )

    conv_store.append_message(sid, "user", question, trace_id=result.get("trace_id"))
    conv_store.append_message(sid, "assistant", result["answer"], trace_id=result.get("trace_id"))

    result["session_id"] = sid
    result["standalone_query"] = standalone_query
    return result
