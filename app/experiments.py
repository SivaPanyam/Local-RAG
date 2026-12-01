"""Local reproducible experiment tracking and benchmarking registry."""

import json
import sqlite3
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .core.config import get_settings
from .evaluation import evaluate_retrieval
from .reranking import rerank_documents
from .retrieval import RetrievalStrategy, retrieve_documents
from .vector_store import create_vector_store


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip()
    except Exception:
        return "unknown"


class ExperimentTracker:
    """SQLite-backed registry for reproducible RAG retrieval experiments."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else settings.experiments_db_path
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
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    model_versions_json TEXT NOT NULL,
                    git_commit TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )

    def log_experiment(
        self,
        *,
        name: str,
        dataset_id: str,
        dataset_version: str,
        config: dict[str, Any],
        metrics: dict[str, Any],
        model_versions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        settings = get_settings()
        exp_id = uuid.uuid4().hex[:12]
        now = datetime.now(UTC).isoformat()
        commit = _current_git_commit()
        models = model_versions or {
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model,
        }

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, name, dataset_id, dataset_version,
                    config_json, metrics_json, model_versions_json, git_commit, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    name,
                    dataset_id,
                    dataset_version,
                    json.dumps(config),
                    json.dumps(metrics),
                    json.dumps(models),
                    commit,
                    now,
                ),
            )

        return {
            "experiment_id": exp_id,
            "name": name,
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "config": config,
            "metrics": metrics,
            "model_versions": models,
            "git_commit": commit,
            "timestamp": now,
        }

    def run_retrieval_experiment(
        self,
        *,
        name: str,
        dataset_path: str | Path,
        retrieval_strategy: RetrievalStrategy = "hybrid",
        top_k: int = 3,
        rerank: bool = True,
        rerank_pool: int = 10,
    ) -> dict[str, Any]:
        """Execute a retrieval evaluation and persist its configuration and metrics."""
        collection = create_vector_store()

        def _retriever(q: str, k: int) -> list[dict[str, Any]]:
            if rerank:
                cands = retrieve_documents(
                    q,
                    collection,
                    top_k=max(k, rerank_pool),
                    strategy=retrieval_strategy,
                )
                return rerank_documents(q, cands, top_k=k)
            return retrieve_documents(q, collection, top_k=k, strategy=retrieval_strategy)

        summary = evaluate_retrieval(dataset_path, retriever_fn=_retriever, top_k=top_k)
        metrics = {
            "precision_at_k": summary.precision_at_k,
            "recall_at_k": summary.recall_at_k,
            "hit_rate_at_k": summary.hit_rate_at_k,
            "mrr": summary.mrr,
            "ndcg_at_k": summary.ndcg_at_k,
            "evidence_hit_rate": summary.evidence_hit_rate,
            "mean_latency_ms": summary.mean_latency_ms,
            "p50_latency_ms": summary.p50_latency_ms,
            "p95_latency_ms": summary.p95_latency_ms,
        }
        config = {
            "retrieval_strategy": retrieval_strategy,
            "top_k": top_k,
            "rerank": rerank,
            "rerank_pool": rerank_pool,
        }
        return self.log_experiment(
            name=name,
            dataset_id=summary.dataset_id,
            dataset_version=summary.dataset_version,
            config=config,
            metrics=metrics,
        )

    def list_experiments(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM experiments ORDER BY timestamp DESC").fetchall()
        return [
            {
                "experiment_id": r["experiment_id"],
                "name": r["name"],
                "dataset_id": r["dataset_id"],
                "dataset_version": r["dataset_version"],
                "config": json.loads(r["config_json"]),
                "metrics": json.loads(r["metrics_json"]),
                "model_versions": json.loads(r["model_versions_json"]),
                "git_commit": r["git_commit"],
                "timestamp": r["timestamp"],
            }
            for r in rows
        ]
