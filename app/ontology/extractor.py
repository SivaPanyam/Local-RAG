"""Ontology-constrained entity and relation triple extraction."""

import json
import re
from collections.abc import Callable

from app.core.config import get_settings
from app.generation import generate_answer

from .schema import DEFAULT_ONTOLOGY, OntologySchema, OntologyTriple

_USES_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9\-]{1,30}(?:\s+[A-Z][A-Za-z0-9\-]{1,20}){0,2})\s+"
    r"(uses|implements|depends on|measures|produces)\s+"
    r"([A-Za-z0-9\-]{2,30}(?:\s+[A-Za-z0-9\-]{2,20}){0,2})\b",
    re.IGNORECASE,
)

_IS_A_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9\-]{1,30}(?:\s+[A-Z][A-Za-z0-9\-]{1,20}){0,2})\s+"
    r"(?:is an?|are)\s+"
    r"([a-zA-Z][a-zA-Z0-9\s\-]{3,35})(?:[.,;]|$)",
)

_PRED_MAP = {
    "uses": "USES",
    "implements": "IMPLEMENTS",
    "depends on": "DEPENDS_ON",
    "measures": "MEASURES",
    "produces": "PRODUCES",
}


def extract_triples_deterministic(
    text: str,
    *,
    source_key: str = "",
    doc_id: str = "",
    chunk_id: str = "",
    schema: OntologySchema | None = None,
) -> list[OntologyTriple]:
    """Fast, zero-LLM rule-based triple extraction constrained to OntologySchema."""
    ont = schema or DEFAULT_ONTOLOGY
    triples: list[OntologyTriple] = []
    seen: set[tuple[str, str, str]] = set()

    for match in _USES_RE.finditer(text):
        subj = ont.canonicalize(match.group(1))
        pred = _PRED_MAP.get(match.group(2).lower(), "RELATES_TO")
        obj = ont.canonicalize(match.group(3))
        key = (subj.lower(), pred, obj.lower())
        if subj and obj and subj.lower() != obj.lower() and key not in seen:
            seen.add(key)
            triples.append(
                OntologyTriple(
                    subject=subj,
                    subject_type="Methodology" if subj in {"Extreme Programming", "Scrum", "Agile Development"} else "Concept",
                    predicate=pred,  # type: ignore[arg-type]
                    object=obj,
                    object_type="Concept",
                    source_key=source_key,
                    doc_id=doc_id,
                    chunk_id=str(chunk_id),
                    confidence=0.8,
                )
            )

    for match in _IS_A_RE.finditer(text):
        subj = ont.canonicalize(match.group(1))
        obj = ont.canonicalize(match.group(2))
        key = (subj.lower(), "RELATES_TO", obj.lower())
        if subj and obj and subj.lower() != obj.lower() and key not in seen:
            seen.add(key)
            triples.append(
                OntologyTriple(
                    subject=subj,
                    subject_type="Concept",
                    predicate="RELATES_TO",
                    object=obj,
                    object_type="Concept",
                    source_key=source_key,
                    doc_id=doc_id,
                    chunk_id=str(chunk_id),
                    confidence=0.75,
                )
            )

    # Also link co-occurring known canonical ontology terms within the same chunk
    text_lower = text.lower()
    found_known: list[str] = []
    for alias, canonical in ont.aliases.items():
        if re.search(rf"\b{re.escape(alias)}\b", text_lower) and canonical not in found_known:
            found_known.append(canonical)
    for i in range(len(found_known) - 1):
        s, o = found_known[i], found_known[i + 1]
        key = (s.lower(), "RELATES_TO", o.lower())
        if key not in seen:
            seen.add(key)
            triples.append(
                OntologyTriple(
                    subject=s,
                    subject_type="Methodology" if s in {"Extreme Programming", "Scrum", "Agile Development"} else "Concept",
                    predicate="RELATES_TO",
                    object=o,
                    object_type="Concept",
                    source_key=source_key,
                    doc_id=doc_id,
                    chunk_id=str(chunk_id),
                    confidence=0.7,
                )
            )

    return triples


def extract_triples_llm(
    text: str,
    *,
    source_key: str = "",
    doc_id: str = "",
    chunk_id: str = "",
    schema: OntologySchema | None = None,
    llm_fn: Callable[[str], str] | None = None,
) -> list[OntologyTriple]:
    """Extract schema-constrained triples using qwen2.5:3b JSON mode with deterministic fallback."""
    ont = schema or DEFAULT_ONTOLOGY
    settings = get_settings()
    prompt = f"""Extract up to 5 factual knowledge triples from TEXT strictly using:
entity_types: {list(ont.entity_types)}
relation_types: {list(ont.relation_types)}

Return ONLY a JSON array of objects with keys:
"subject", "subject_type", "predicate", "object", "object_type"

TEXT:
{text[:1500]}

JSON:"""

    fn = llm_fn or (lambda p: generate_answer(p, model_name=settings.extractor_model, temperature=0.0))
    try:
        raw = fn(prompt)
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        items = json.loads(match.group(0) if match else raw)
        parsed: list[OntologyTriple] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            triple = ont.validate_triple(
                OntologyTriple(
                    subject=str(item.get("subject", "")),
                    subject_type=item.get("subject_type", "Concept"),
                    predicate=item.get("predicate", "RELATES_TO"),
                    object=str(item.get("object", "")),
                    object_type=item.get("object_type", "Concept"),
                    source_key=source_key,
                    doc_id=doc_id,
                    chunk_id=str(chunk_id),
                    confidence=0.9,
                )
            )
            parsed.append(triple)
        if parsed:
            return parsed
    except Exception:
        pass

    return extract_triples_deterministic(
        text,
        source_key=source_key,
        doc_id=doc_id,
        chunk_id=chunk_id,
        schema=ont,
    )
