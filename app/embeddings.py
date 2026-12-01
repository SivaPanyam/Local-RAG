"""Embedding model loading and batch embedding generation with instance caching."""

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import onnxruntime
from fastembed import TextEmbedding

from .core.config import get_settings
from .core.exceptions import EmbeddingError
from .core.observability import get_logger

logger = get_logger("rag.embeddings")


def get_execution_provider() -> str:
    """Select CUDA if available in ONNX Runtime, otherwise CPU."""
    providers = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" in providers:
        return "CUDAExecutionProvider"
    return "CPUExecutionProvider"


@lru_cache(maxsize=2)
def get_cached_embedding_model(model_name: str | None = None) -> TextEmbedding:
    """Return a cached TextEmbedding instance to avoid per-query ONNX reloads."""
    settings = get_settings()
    resolved_name = model_name or settings.embedding_model
    provider = get_execution_provider()

    try:
        if provider == "CUDAExecutionProvider":
            onnxruntime.preload_dlls(directory="")

        logger.info(
            "Loading embedding model",
            extra={"extra_data": {"model": resolved_name, "provider": provider}},
        )
        return TextEmbedding(model_name=resolved_name, providers=[provider])
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to load embedding model '{resolved_name}': {exc}",
            details={"model": resolved_name, "provider": provider},
        ) from exc


def create_embedding_model(model_name: str | None = None) -> TextEmbedding:
    """Return the configured embedding model (cached)."""
    return get_cached_embedding_model(model_name)


def create_embeddings(
    texts: Sequence[str],
    model: TextEmbedding,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[Any]:
    """Generate embeddings for a sequence of texts."""
    if not texts:
        return []

    settings = get_settings()
    embeddings: list[Any] = []
    total = len(texts)

    try:
        for index, embedding in enumerate(model.embed(texts), start=1):
            if index == 1 and len(embedding) != settings.embedding_dim:
                logger.warning(
                    "Embedding dimension differs from configured embedding_dim",
                    extra={
                        "extra_data": {
                            "actual_dim": len(embedding),
                            "configured_dim": settings.embedding_dim,
                        }
                    },
                )
            embeddings.append(embedding)
            if progress_callback:
                progress_callback(index, total)
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(
            f"Embedding generation failed: {exc}",
            details={"text_count": total},
        ) from exc

    return embeddings
