"""Query normalization and multi-query expansion for improved retrieval recall."""

import re
from collections.abc import Callable

from .generation import generate_answer


def normalize_query(question: str) -> str:
    """Collapse extra whitespace and strip control characters."""
    return re.sub(r"\s+", " ", question).strip()


def expand_query(
    question: str,
    *,
    n_variants: int = 2,
    llm_fn: Callable[[str], str] | None = None,
) -> list[str]:
    """Generate alternative search phrasings while preserving the original query first."""
    base = normalize_query(question)
    if not base or n_variants <= 0:
        return [base] if base else []

    prompt = f"""Generate {n_variants} alternative search queries that preserve the exact intent of the user's question using different keywords or phrasing.
Return one query per line, with no numbering or bullet points.

Question: {base}

Alternative queries:"""

    fn = llm_fn or (lambda p: generate_answer(p, temperature=0.2))
    raw = fn(prompt)

    variants: list[str] = [base]
    seen = {base.lower()}
    for line in raw.splitlines():
        cleaned = re.sub(r"^[\d\.\-\*\)\s]+", "", line).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            variants.append(cleaned)
        if len(variants) >= n_variants + 1:
            break
    return variants
