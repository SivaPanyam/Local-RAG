"""Local reranking and duplicate suppression for retrieved candidates."""

import re
from typing import Any

from .retrieval import tokenize


def _jaccard_similarity(a_tokens: set[str], b_tokens: set[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def rerank_documents(
    question: str,
    candidates: list[dict[str, Any]],
    *,
    top_k: int = 3,
    dedup_threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Rerank retrieved candidates using lexical term-coverage, phrase match, and prior rank."""
    if not candidates or top_k <= 0:
        return []

    q_tokens = set(tokenize(question))
    q_clean = re.sub(r"\s+", " ", question.lower()).strip()

    scored: list[dict[str, Any]] = []
    seen_token_sets: list[set[str]] = []

    for idx, item in enumerate(candidates):
        text = str(item.get("chunk", ""))
        c_tokens = set(tokenize(text))

        # Duplicate suppression against already-selected higher-scoring items
        if any(_jaccard_similarity(c_tokens, prev) >= dedup_threshold for prev in seen_token_sets):
            continue

        overlap = len(q_tokens & c_tokens) / len(q_tokens) if q_tokens else 0.0
        phrase_bonus = 0.25 if (len(q_clean) >= 6 and q_clean in text.lower()) else 0.0
        prior_signal = float(item.get("rrf_score", 0.0)) * 10.0 + (1.0 / (1.0 + idx)) * 0.2
        rerank_score = round(0.55 * overlap + phrase_bonus + 0.45 * prior_signal, 6)

        enriched = dict(item)
        enriched["rerank_score"] = rerank_score
        enriched["initial_rank"] = idx + 1
        scored.append(enriched)
        seen_token_sets.append(c_tokens)

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]
