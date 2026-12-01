"""Document chunking utilities."""

from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .core.config import get_settings
from .core.exceptions import ChunkingError


@dataclass
class TextChunk:
    """Lightweight chunk container compatible with vector store upsert."""

    page_content: str
    metadata: dict[str, Any]


def split_documents(
    documents: list[Any],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split documents into overlapping chunks with per-document chunk IDs."""
    settings = get_settings()
    resolved_size = chunk_size if chunk_size is not None else settings.chunk_size
    resolved_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    if resolved_overlap >= resolved_size:
        raise ChunkingError(
            f"chunk_overlap ({resolved_overlap}) must be smaller than chunk_size ({resolved_size})",
            details={"chunk_size": resolved_size, "chunk_overlap": resolved_overlap},
        )

    if not documents:
        return []

    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=resolved_size,
            chunk_overlap=resolved_overlap,
        )
        chunks: list[TextChunk] = []
        document_chunk_counts: dict[str, int] = {}

        for doc in documents:
            content = getattr(doc, "page_content", "")
            base_meta = dict(getattr(doc, "metadata", {}) or {})
            if not content:
                continue

            doc_key = str(base_meta.get("doc_id") or base_meta.get("source", "unknown"))
            for piece in splitter.split_text(content):
                chunk_index = document_chunk_counts.get(doc_key, 0)
                chunk_meta = dict(base_meta)
                chunk_meta["chunk_id"] = chunk_index
                chunks.append(TextChunk(page_content=piece, metadata=chunk_meta))
                document_chunk_counts[doc_key] = chunk_index + 1

        return chunks
    except ChunkingError:
        raise
    except Exception as exc:
        raise ChunkingError(
            f"Failed to split documents: {exc}",
            details={"document_count": len(documents)},
        ) from exc
