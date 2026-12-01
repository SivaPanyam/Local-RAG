"""Context engineering: token budgeting, ordering, and citation provenance preservation."""

from typing import Any, Literal


def estimate_tokens(text: str) -> int:
    """Fast deterministic token count approximation (~4 chars per token)."""
    return max(1, (len(text) + 3) // 4) if text else 0


def _order_lost_in_middle(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Place highest-ranked items at the beginning and end of context to mitigate lost-in-middle."""
    if len(items) <= 2:
        return list(items)
    front: list[dict[str, Any]] = []
    back: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if idx % 2 == 0:
            front.append(item)
        else:
            back.insert(0, item)
    return front + back


def build_context(
    retrieved_documents: list[dict[str, Any]],
    *,
    max_tokens: int = 1500,
    ordering: Literal["relevance", "lost_in_middle"] = "lost_in_middle",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select and order chunks within token budget while preserving citation provenance."""
    if not retrieved_documents or max_tokens <= 0:
        return [], {"selected_count": 0, "dropped_count": len(retrieved_documents), "tokens_used": 0}

    selected: list[dict[str, Any]] = []
    tokens_used = 0
    seen_chunks: set[str] = set()

    for doc in retrieved_documents:
        text = str(doc.get("chunk", "")).strip()
        if not text:
            continue
        fingerprint = text[:120]
        if fingerprint in seen_chunks:
            continue

        cost = estimate_tokens(text)
        if selected and tokens_used + cost > max_tokens:
            continue

        seen_chunks.add(fingerprint)
        selected.append(dict(doc))
        tokens_used += cost

    ordered = _order_lost_in_middle(selected) if ordering == "lost_in_middle" else selected

    # Assign stable 1-based citation_id matching the prompt order
    for idx, item in enumerate(ordered, start=1):
        item["citation_id"] = str(idx)

    stats = {
        "selected_count": len(ordered),
        "dropped_count": max(0, len(retrieved_documents) - len(ordered)),
        "tokens_used": tokens_used,
        "max_tokens": max_tokens,
        "ordering": ordering,
    }
    return ordered, stats
