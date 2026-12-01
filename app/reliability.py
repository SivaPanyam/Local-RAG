"""Transparent heuristic reliability assessment for RAG answers."""

from typing import Any

from .citations import is_abstention


def assess_reliability(
    answer: str,
    context_sources: list[dict[str, Any]],
    citation_report: dict[str, Any],
) -> dict[str, Any]:
    """Compute an explicitly labeled heuristic reliability assessment.

    Note: This is a heuristic indicator, NOT a calibrated probability.
    """
    if is_abstention(answer) or not context_sources:
        return {
            "assessment": "insufficient",
            "score_type": "heuristic",
            "score": 0.0,
            "signals": {
                "evidence_sufficiency": 0.0,
                "retrieval_signal": 0.0,
                "citation_support": 0.0,
                "invalid_citations": len(citation_report.get("invalid_citations", [])),
            },
            "explanation": "Insufficient supporting evidence in retrieved documents; abstained.",
        }

    # Retrieval signal from best candidate (distance lower is better; rerank/rrf higher is better)
    top = context_sources[0]
    distance = float(top.get("distance", 1.0))
    retrieval_signal = max(0.0, min(1.0, 1.0 - (distance / 1.5)))
    if "rerank_score" in top:
        retrieval_signal = max(retrieval_signal, min(1.0, float(top["rerank_score"])))

    valid_count = len(citation_report.get("citations", []))
    invalid_count = len(citation_report.get("invalid_citations", []))
    coverage = float(citation_report.get("citation_coverage", 0.0))

    citation_support = 1.0 if (valid_count > 0 and invalid_count == 0) else (0.4 if valid_count > 0 else 0.2)
    if invalid_count > 0:
        citation_support = max(0.0, citation_support - 0.3 * invalid_count)

    score = round(0.45 * retrieval_signal + 0.35 * citation_support + 0.20 * coverage, 3)

    if invalid_count > 0 or score < 0.4:
        level = "low"
        explanation = "Low heuristic reliability: weak retrieval match or unverified/invalid citations."
    elif score >= 0.72 and valid_count > 0:
        level = "high"
        explanation = "High heuristic reliability: strong retrieval match with verified inline citations."
    else:
        level = "medium"
        explanation = "Moderate heuristic reliability: relevant context retrieved, partial citation coverage."

    return {
        "assessment": level,
        "score_type": "heuristic",
        "score": score,
        "signals": {
            "retrieval_signal": round(retrieval_signal, 3),
            "citation_support": round(citation_support, 3),
            "citation_coverage": round(coverage, 3),
            "invalid_citations": invalid_count,
        },
        "explanation": explanation,
    }
