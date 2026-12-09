"""Vector store abstraction and persistent ChromaDB implementation."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import chromadb

from .core.config import get_settings
from .core.exceptions import VectorStoreError
from .core.observability import get_logger

logger = get_logger("rag.vector_store")


class VectorStore(Protocol):
    """Abstract interface for vector database backends."""

    def count(self) -> int: ...

    def upsert_chunks(self, chunks: list[Any], embeddings: list[Any]) -> None: ...

    def delete_by_source(self, source_key: str) -> None: ...

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def health_check(self) -> dict[str, Any]: ...


@lru_cache(maxsize=4)
def _get_client(db_path: str) -> chromadb.PersistentClient:
    Path(db_path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=db_path)


def build_vector_id(chunk: Any, index: int) -> str:
    meta = getattr(chunk, "metadata", {}) or {}
    doc_id = meta.get("doc_id")
    version = meta.get("version", 1)
    chunk_id = meta.get("chunk_id", index)
    if doc_id:
        return f"{doc_id}_v{version}_chunk_{chunk_id}"
    return f"{meta.get('source', 'unknown')}_chunk_{chunk_id}"


def build_vector_ids(chunks: list[Any]) -> list[str]:
    return [build_vector_id(chunk, i) for i, chunk in enumerate(chunks)]


def _build_metadata(chunk: Any, index: int) -> dict[str, Any]:
    meta = getattr(chunk, "metadata", {}) or {}
    payload: dict[str, Any] = {
        "source": str(meta.get("source", "unknown")),
        "chunk_id": str(meta.get("chunk_id", index)),
    }
    for key in ("source_key", "doc_id", "filename", "extension", "content_hash", "modality", "image_path"):
        if key in meta and meta[key] is not None:
            payload[key] = str(meta[key])
    for int_key in ("page", "version"):
        if int_key in meta and meta[int_key] is not None:
            payload[int_key] = int(meta[int_key])
    return payload


class ChromaVectorStore:
    """ChromaDB-backed VectorStore with incremental upsert, deletion, and health checks."""

    def __init__(
        self,
        db_path: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self.db_path = db_path or str(settings.db_path)
        self.collection_name = collection_name or settings.collection_name
        self.embedding_model = settings.embedding_model
        self.embedding_dim = settings.embedding_dim
        self.collection = create_vector_store(
            db_path=self.db_path,
            collection_name=self.collection_name,
        )

    def count(self) -> int:
        return self.collection.count()

    def upsert_chunks(self, chunks: list[Any], embeddings: list[Any]) -> None:
        store_vectors(chunks, embeddings, self.collection)

    def delete_by_source(self, source_key: str) -> None:
        try:
            self.collection.delete(where={"source_key": source_key})
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete vectors for '{source_key}': {exc}",
                details={"source_key": source_key},
            ) from exc

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where
        return self.collection.query(**kwargs)

    def health_check(self) -> dict[str, Any]:
        try:
            cnt = self.collection.count()
            meta = self.collection.metadata or {}
            stored_model = meta.get("embedding_model")
            compatible = stored_model in (None, self.embedding_model)
            return {
                "status": "ok" if compatible else "model_mismatch",
                "collection": self.collection_name,
                "vector_count": cnt,
                "embedding_model": self.embedding_model,
                "stored_embedding_model": stored_model,
                "compatible": compatible,
            }
        except Exception as exc:
            return {
                "status": "error",
                "collection": self.collection_name,
                "error": str(exc),
            }


def create_vector_store(
    db_path: str | None = None,
    collection_name: str | None = None,
):
    """Get or create the persistent ChromaDB collection."""
    settings = get_settings()
    resolved_path = db_path or str(settings.db_path)
    resolved_collection = collection_name or settings.collection_name

    try:
        client = _get_client(resolved_path)
        return client.get_or_create_collection(
            name=resolved_collection,
            metadata={
                "embedding_model": settings.embedding_model,
                "embedding_dim": settings.embedding_dim,
            },
        )
    except Exception as exc:
        raise VectorStoreError(
            f"Failed to open vector store collection '{resolved_collection}': {exc}",
            details={"db_path": resolved_path, "collection_name": resolved_collection},
        ) from exc


def reset_vector_store(
    db_path: str | None = None,
    collection_name: str | None = None,
):
    """Delete and recreate the ChromaDB collection."""
    settings = get_settings()
    resolved_path = db_path or str(settings.db_path)
    resolved_collection = collection_name or settings.collection_name

    try:
        client = _get_client(resolved_path)
        try:
            client.delete_collection(resolved_collection)
        except Exception:
            logger.debug(
                "Collection did not exist prior to reset",
                extra={"extra_data": {"collection_name": resolved_collection}},
            )
        return client.get_or_create_collection(
            name=resolved_collection,
            metadata={
                "embedding_model": settings.embedding_model,
                "embedding_dim": settings.embedding_dim,
            },
        )
    except Exception as exc:
        raise VectorStoreError(
            f"Failed to reset vector store collection '{resolved_collection}': {exc}",
            details={"db_path": resolved_path, "collection_name": resolved_collection},
        ) from exc


def store_vectors(
    chunks: list[Any],
    embeddings: list[Any],
    collection: Any,
    *,
    batch_size: int = 500,
) -> None:
    """Upsert document chunks and their embeddings into the collection in batches."""
    if not chunks:
        return

    ids = build_vector_ids(chunks)
    documents = [chunk.page_content for chunk in chunks]
    metadatas = [_build_metadata(chunk, i) for i, chunk in enumerate(chunks)]

    try:
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )
    except Exception as exc:
        raise VectorStoreError(
            f"Failed to store vectors in ChromaDB: {exc}",
            details={"vector_count": len(ids)},
        ) from exc


def get_collection(
    db_path: str | None = None,
    collection_name: str | None = None,
):
    """Return the configured ChromaDB collection."""
    return create_vector_store(db_path=db_path, collection_name=collection_name)
