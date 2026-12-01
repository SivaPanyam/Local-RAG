"""Configurable multi-strategy document chunking engine."""

import re
from dataclasses import dataclass
from typing import Any, Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .core.config import get_settings
from .core.exceptions import ChunkingError

ChunkingStrategy = Literal["fixed", "recursive", "sentence", "token", "structure_aware"]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_HEADING_RE = re.compile(r"^(#{1,6}\s+.+|(?:MODULE|CHAPTER|\d+(?:\.\d+)*)\s+[A-Z].*)$", re.MULTILINE)


@dataclass
class TextChunk:
    """Lightweight chunk container compatible with vector store upsert."""

    page_content: str
    metadata: dict[str, Any]


def _split_fixed(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    step = chunk_size - chunk_overlap
    pieces: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if piece:
            pieces.append(piece)
        if start + chunk_size >= len(text):
            break
    return pieces


def _split_sentence(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not sentences:
        return []
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        if len(sent) > chunk_size:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_len = 0
            pieces.extend(_split_fixed(sent, chunk_size, chunk_overlap))
            continue

        added_len = len(sent) + (1 if current else 0)
        if current and current_len + added_len > chunk_size:
            pieces.append(" ".join(current))
            # Retain trailing sentences up to chunk_overlap chars
            overlap_buf: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                if overlap_len + len(prev) + 1 <= chunk_overlap:
                    overlap_buf.insert(0, prev)
                    overlap_len += len(prev) + 1
                else:
                    break
            current = overlap_buf
            current_len = overlap_len

        current.append(sent)
        current_len += len(sent) + (1 if len(current) > 1 else 0)

    if current:
        pieces.append(" ".join(current))
    return pieces


def _split_token(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    # Approximate token-window splitting (~4 chars per token)
    approx_tokens = max(16, chunk_size // 4)
    approx_overlap = min(approx_tokens - 1, max(0, chunk_overlap // 4))
    words = text.split()
    if not words:
        return []
    step = max(1, approx_tokens - approx_overlap)
    pieces: list[str] = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + approx_tokens]).strip()
        if piece:
            pieces.append(piece)
        if start + approx_tokens >= len(words):
            break
    return pieces


def _split_structure_aware(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str | None, str]]:
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return [(None, p) for p in splitter.split_text(text)]

    sections: list[tuple[str | None, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append((None, preamble))

    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.start() : end].strip()
        if body:
            sections.append((heading, body))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    results: list[tuple[str | None, str]] = []
    for heading, body in sections:
        if len(body) <= chunk_size:
            results.append((heading, body))
        else:
            for piece in splitter.split_text(body):
                results.append((heading, piece))
    return results


def split_documents(
    documents: list[Any],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    strategy: ChunkingStrategy | None = None,
) -> list[TextChunk]:
    """Split documents into chunks using the selected chunking strategy."""
    settings = get_settings()
    resolved_size = chunk_size if chunk_size is not None else settings.chunk_size
    resolved_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    resolved_strategy = strategy or settings.chunking_strategy

    if resolved_overlap >= resolved_size:
        raise ChunkingError(
            f"chunk_overlap ({resolved_overlap}) must be smaller than chunk_size ({resolved_size})",
            details={"chunk_size": resolved_size, "chunk_overlap": resolved_overlap},
        )

    if not documents:
        return []

    try:
        recursive_splitter = RecursiveCharacterTextSplitter(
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

            if resolved_strategy == "structure_aware":
                tagged_pieces = _split_structure_aware(content, resolved_size, resolved_overlap)
            else:
                if resolved_strategy == "fixed":
                    raw_pieces = _split_fixed(content, resolved_size, resolved_overlap)
                elif resolved_strategy == "sentence":
                    raw_pieces = _split_sentence(content, resolved_size, resolved_overlap)
                elif resolved_strategy == "token":
                    raw_pieces = _split_token(content, resolved_size, resolved_overlap)
                else:
                    raw_pieces = recursive_splitter.split_text(content)
                tagged_pieces = [(None, p) for p in raw_pieces]

            for heading, piece in tagged_pieces:
                chunk_index = document_chunk_counts.get(doc_key, 0)
                chunk_meta = dict(base_meta)
                chunk_meta["chunk_id"] = chunk_index
                chunk_meta["chunking_strategy"] = resolved_strategy
                if heading:
                    chunk_meta["section"] = heading
                chunks.append(TextChunk(page_content=piece, metadata=chunk_meta))
                document_chunk_counts[doc_key] = chunk_index + 1

        return chunks
    except ChunkingError:
        raise
    except Exception as exc:
        raise ChunkingError(
            f"Failed to split documents: {exc}",
            details={"document_count": len(documents), "strategy": resolved_strategy},
        ) from exc


def analyze_chunks(chunks: list[Any]) -> dict[str, Any]:
    """Compute descriptive statistics over generated chunks."""
    if not chunks:
        return {
            "chunk_count": 0,
            "min_chars": 0,
            "max_chars": 0,
            "mean_chars": 0.0,
            "total_chars": 0,
        }
    lengths = [len(getattr(c, "page_content", "")) for c in chunks]
    total = sum(lengths)
    return {
        "chunk_count": len(lengths),
        "min_chars": min(lengths),
        "max_chars": max(lengths),
        "mean_chars": round(total / len(lengths), 1),
        "total_chars": total,
    }
