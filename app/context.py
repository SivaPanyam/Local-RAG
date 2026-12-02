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


def expand_neighbor_chunks(
    retrieved_documents: list[dict[str, Any]],
    collection: Any,
    *,
    max_neighbors: int = 4,
) -> list[dict[str, Any]]:
    """Fetch adjacent chunks (chunk_id +/- 1) from the same document for richer context."""
    if not retrieved_documents or not hasattr(collection, "get") or max_neighbors <= 0:
        return retrieved_documents

    expanded = list(retrieved_documents)
    seen = {
        (str((d.get("metadata") or {}).get("doc_id", "")), str((d.get("metadata") or {}).get("chunk_id", "")))
        for d in expanded
    }
    added = 0

    for doc in retrieved_documents[:2]:
        if added >= max_neighbors:
            break
        meta = doc.get("metadata") or {}
        doc_id = meta.get("doc_id")
        raw_cid = meta.get("chunk_id")
        if not doc_id or raw_cid is None:
            continue
        try:
            cid = int(raw_cid)
        except (TypeError, ValueError):
            continue

        neighbor_ids = [str(n) for n in (cid - 1, cid + 1) if n >= 0 and (str(doc_id), str(n)) not in seen]
        if not neighbor_ids:
            continue
        try:
            res = collection.get(
                where={"$and": [{"doc_id": str(doc_id)}, {"chunk_id": {"$in": neighbor_ids}}]},
                include=["documents", "metadatas"],
            )
            for txt, nmeta in zip(res.get("documents") or [], res.get("metadatas") or [], strict=False):
                key = (str(nmeta.get("doc_id", "")), str(nmeta.get("chunk_id", "")))
                if key in seen:
                    continue
                seen.add(key)
                expanded.append({"chunk": txt, "metadata": nmeta, "distance": doc.get("distance", 0.5)})
                added += 1
                if added >= max_neighbors:
                    break
        except Exception:
            continue

    return expanded
