"""Structured exception hierarchy for the RAG platform."""

from typing import Any


class RAGError(Exception):
    """Base exception for all RAG platform errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "RAG_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "message": self.message,
            "details": self.details,
        }


class ConfigurationError(RAGError):
    """Raised when configuration is invalid or missing."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="CONFIGURATION_ERROR", details=details)


class ValidationError(RAGError):
    """Raised when input or file validation fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="VALIDATION_ERROR", details=details)


class IngestionError(RAGError):
    """Raised when document loading or parsing fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="INGESTION_ERROR", details=details)


class ChunkingError(RAGError):
    """Raised when document chunking fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="CHUNKING_ERROR", details=details)


class EmbeddingError(RAGError):
    """Raised when embedding generation or model loading fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="EMBEDDING_ERROR", details=details)


class VectorStoreError(RAGError):
    """Raised when vector database operations fail."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="VECTOR_STORE_ERROR", details=details)


class RetrievalError(RAGError):
    """Raised when document retrieval fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="RETRIEVAL_ERROR", details=details)


class GenerationError(RAGError):
    """Raised when LLM generation or routing fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="GENERATION_ERROR", details=details)
