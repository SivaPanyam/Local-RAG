"""Citation extraction and verification against retrieved context evidence."""

import re
from typing import Any

_CITATION_RE = re.compile(r"\[(\d+)\]")
ABSTENTION_TEXT = "I don't have enough information in the provided documents."


def is_abstention(answer: str) -> bool:
    """Return True if the model explicitly abstained from answering."""
    cleaned = answer.strip().lower()
    return ABSTENTION_TEXT.lower() in cleaned or cleaned.startswith("i don't have enough information")


def extract_citation_ids(answer: str) -> list[str]:
    """Extract unique citation numbers in order of appearance (e.g. ['1', '2'])."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_RE.findall(answer):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def verify_citations(
    answer: str,
    context_sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify inline citation markers against the actual context_sources pool."""
    if is_abstention(answer):
        return {
            "abstained": True,
            "citations": [],
            "invalid_citations": [],
            "citation_coverage": 1.0,
        }

    source_by_id: dict[str, dict[str, Any]] = {}
    for idx, src in enumerate(context_sources, start=1):
        cid = str(src.get("citation_id") or idx)
        source_by_id[cid] = src

    referenced_ids = extract_citation_ids(answer)
    valid_citations: list[dict[str, Any]] = []
    invalid_citations: list[str] = []

    for cid in referenced_ids:
        if cid in source_by_id:
            src = source_by_id[cid]
            meta = src.get("metadata") or {}
            valid_citations.append(
                {
                    "citation_id": cid,
                    "document_id": meta.get("doc_id", ""),
                    "document_version": meta.get("version", 1),
                    "source": meta.get("source_key") or meta.get("source", "unknown"),
                    "page": meta.get("page"),
                    "chunk_id": str(meta.get("chunk_id", "")),
                    "modality": meta.get("modality", "text"),
                    "image_path": meta.get("image_path"),
                    "evidence": str(src.get("chunk", ""))[:300],
                }
            )
        else:
            invalid_citations.append(cid)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
    if not sentences:
        coverage = 0.0
    else:
        cited_sentences = sum(1 for s in sentences if _CITATION_RE.search(s))
        coverage = round(cited_sentences / len(sentences), 4)

    return {
        "abstained": False,
        "citations": valid_citations,
        "invalid_citations": invalid_citations,
        "citation_coverage": coverage,
    }
