"""Deterministic retrieval and operational evaluation framework."""

import json
import math
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """A single versioned evaluation test case."""

    case_id: str
    question: str
    answerable: bool = True
    category: Literal[
        "single_doc",
        "multi_doc",
        "exact_keyword",
        "semantic",
        "unanswerable",
        "adversarial",
    ] = "single_doc"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    relevant_sources: list[str] = Field(default_factory=list)
    expected_evidence: list[str] = Field(default_factory=list)
    reference_answer: str = ""


class EvalDataset(BaseModel):
    """Versioned evaluation dataset."""

    dataset_id: str
    version: str
    description: str = ""
    cases: list[EvalCase]


class RetrievalCaseResult(BaseModel):
    """Per-case retrieval evaluation output."""

    case_id: str
    category: str
    answerable: bool
    precision_at_k: float
    recall_at_k: float
    hit_rate_at_k: float
    mrr: float
    ndcg_at_k: float
    evidence_hit: bool
    latency_ms: float
    retrieved_sources: list[str] = Field(default_factory=list)


class EvalSummary(BaseModel):
    """Aggregate evaluation metrics for a retrieval run."""

    dataset_id: str
    dataset_version: str
    top_k: int
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    precision_at_k: float
    recall_at_k: float
    hit_rate_at_k: float
    mrr: float
    ndcg_at_k: float
    evidence_hit_rate: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    timestamp: str
    case_results: list[RetrievalCaseResult] = Field(default_factory=list)


def _normalize_source(source: str) -> str:
    return Path(source).name.lower()


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if k <= 0 or not retrieved:
        return 0.0
    rel_set = {_normalize_source(r) for r in relevant}
    top = [_normalize_source(s) for s in retrieved[:k]]
    hits = sum(1 for s in top if s in rel_set)
    return hits / k


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel_set = {_normalize_source(r) for r in relevant}
    if not rel_set or k <= 0:
        return 0.0
    top_unique = {_normalize_source(s) for s in retrieved[:k]}
    return len(top_unique & rel_set) / len(rel_set)


def hit_rate_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel_set = {_normalize_source(r) for r in relevant}
    top = {_normalize_source(s) for s in retrieved[:k]}
    return 1.0 if (top & rel_set) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    rel_set = {_normalize_source(r) for r in relevant}
    for idx, src in enumerate(retrieved, start=1):
        if _normalize_source(src) in rel_set:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel_set = {_normalize_source(r) for r in relevant}
    if not rel_set or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, src in enumerate(retrieved[:k], start=1):
        if _normalize_source(src) in rel_set:
            dcg += 1.0 / math.log2(idx + 1)
    # Any chunk from a relevant source can occupy each of the k slots
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, min(len(retrieved), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def check_evidence_hit(chunks: Sequence[str], expected_substrings: Sequence[str]) -> bool:
    if not expected_substrings:
        return False
    combined = "\n".join(chunks).lower()
    return any(sub.lower() in combined for sub in expected_substrings)


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def load_eval_dataset(dataset_path: str | Path) -> EvalDataset:
    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    return EvalDataset.model_validate(raw)


def evaluate_retrieval(
    dataset_path: str | Path,
    retriever_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
    top_k: int = 3,
    output_path: str | Path | None = None,
) -> EvalSummary:
    """Run deterministic retrieval evaluation over a versioned dataset."""
    dataset = load_eval_dataset(dataset_path)

    if retriever_fn is None:
        from .retrieval import retrieve_documents
        from .vector_store import create_vector_store

        collection = create_vector_store()

        def _default_retriever(q: str, k: int) -> list[dict[str, Any]]:
            return retrieve_documents(q, collection, top_k=k)

        retriever_fn = _default_retriever

    case_results: list[RetrievalCaseResult] = []
    latencies: list[float] = []

    for case in dataset.cases:
        t0 = time.perf_counter()
        results = retriever_fn(case.question, top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        latencies.append(latency_ms)

        retrieved_sources = [str(r.get("metadata", {}).get("source", "")) for r in results]
        retrieved_chunks = [str(r.get("chunk", "")) for r in results]

        if case.answerable:
            p_k = precision_at_k(retrieved_sources, case.relevant_sources, top_k)
            r_k = recall_at_k(retrieved_sources, case.relevant_sources, top_k)
            h_k = hit_rate_at_k(retrieved_sources, case.relevant_sources, top_k)
            mrr_val = reciprocal_rank(retrieved_sources, case.relevant_sources)
            ndcg_val = ndcg_at_k(retrieved_sources, case.relevant_sources, top_k)
            ev_hit = check_evidence_hit(retrieved_chunks, case.expected_evidence)
        else:
            p_k = r_k = h_k = mrr_val = ndcg_val = 0.0
            ev_hit = False

        case_results.append(
            RetrievalCaseResult(
                case_id=case.case_id,
                category=case.category,
                answerable=case.answerable,
                precision_at_k=round(p_k, 4),
                recall_at_k=round(r_k, 4),
                hit_rate_at_k=round(h_k, 4),
                mrr=round(mrr_val, 4),
                ndcg_at_k=round(ndcg_val, 4),
                evidence_hit=ev_hit,
                latency_ms=latency_ms,
                retrieved_sources=[_normalize_source(s) for s in retrieved_sources],
            )
        )

    ans = [c for c in case_results if c.answerable]
    n_ans = len(ans) or 1

    summary = EvalSummary(
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        top_k=top_k,
        total_cases=len(case_results),
        answerable_cases=len(ans),
        unanswerable_cases=len(case_results) - len(ans),
        precision_at_k=round(sum(c.precision_at_k for c in ans) / n_ans, 4),
        recall_at_k=round(sum(c.recall_at_k for c in ans) / n_ans, 4),
        hit_rate_at_k=round(sum(c.hit_rate_at_k for c in ans) / n_ans, 4),
        mrr=round(sum(c.mrr for c in ans) / n_ans, 4),
        ndcg_at_k=round(sum(c.ndcg_at_k for c in ans) / n_ans, 4),
        evidence_hit_rate=round(sum(1 for c in ans if c.evidence_hit) / n_ans, 4),
        mean_latency_ms=round(sum(latencies) / (len(latencies) or 1), 2),
        p50_latency_ms=round(percentile(latencies, 50), 2),
        p95_latency_ms=round(percentile(latencies, 95), 2),
        timestamp=datetime.now(UTC).isoformat(),
        case_results=case_results,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    return summary


class EndToEndCaseResult(BaseModel):
    """Per-case end-to-end RAG generation, citation, and abstention result."""

    case_id: str
    category: str
    answerable: bool
    abstained: bool
    abstention_correct: bool
    valid_citations: int
    invalid_citations: int
    citation_coverage: float
    reliability_assessment: str
    reliability_score: float
    latency_ms: float
    answer_preview: str = ""


class EndToEndEvalSummary(BaseModel):
    """Aggregate end-to-end RAG evaluation metrics."""

    dataset_id: str
    dataset_version: str
    top_k: int
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    answerable_answered_rate: float
    abstention_accuracy: float
    valid_citation_rate: float
    invalid_citation_rate: float
    mean_citation_coverage: float
    p50_latency_ms: float
    p95_latency_ms: float
    timestamp: str
    case_results: list[EndToEndCaseResult] = Field(default_factory=list)


def evaluate_end_to_end(
    dataset_path: str | Path,
    pipeline_fn: Callable[[str, int], dict[str, Any]] | None = None,
    top_k: int = 3,
    output_path: str | Path | None = None,
) -> EndToEndEvalSummary:
    """Evaluate full RAG pipeline (answerability, abstention, citations, latency)."""
    from .citations import is_abstention

    dataset = load_eval_dataset(dataset_path)
    if pipeline_fn is None:
        from .rag_pipeline import ask_question

        def _default_pipeline(q: str, k: int) -> dict[str, Any]:
            return ask_question(q, top_k=k)

        pipeline_fn = _default_pipeline

    case_results: list[EndToEndCaseResult] = []
    latencies: list[float] = []

    for case in dataset.cases:
        t0 = time.perf_counter()
        res = pipeline_fn(case.question, top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        latencies.append(latency_ms)

        answer = str(res.get("answer", ""))
        abstained = is_abstention(answer)
        abstention_correct = abstained if not case.answerable else (not abstained)
        valid_cites = len(res.get("citations", []))
        invalid_cites = len(res.get("invalid_citations", []))
        coverage = float(res.get("citation_coverage", 0.0))
        rel = res.get("reliability") or {}

        case_results.append(
            EndToEndCaseResult(
                case_id=case.case_id,
                category=case.category,
                answerable=case.answerable,
                abstained=abstained,
                abstention_correct=abstention_correct,
                valid_citations=valid_cites,
                invalid_citations=invalid_cites,
                citation_coverage=round(coverage, 4),
                reliability_assessment=str(rel.get("assessment", "unknown")),
                reliability_score=float(rel.get("score", 0.0)),
                latency_ms=latency_ms,
                answer_preview=answer[:180],
            )
        )

    ans = [c for c in case_results if c.answerable]
    unans = [c for c in case_results if not c.answerable]
    n_ans = len(ans) or 1
    n_unans = len(unans) or 1

    summary = EndToEndEvalSummary(
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        top_k=top_k,
        total_cases=len(case_results),
        answerable_cases=len(ans),
        unanswerable_cases=len(unans),
        answerable_answered_rate=round(sum(1 for c in ans if not c.abstained) / n_ans, 4),
        abstention_accuracy=round(sum(1 for c in unans if c.abstained) / n_unans, 4),
        valid_citation_rate=round(sum(1 for c in ans if c.valid_citations > 0) / n_ans, 4),
        invalid_citation_rate=round(sum(1 for c in case_results if c.invalid_citations > 0) / (len(case_results) or 1), 4),
        mean_citation_coverage=round(sum(c.citation_coverage for c in ans) / n_ans, 4),
        p50_latency_ms=round(percentile(latencies, 50), 2),
        p95_latency_ms=round(percentile(latencies, 95), 2),
        timestamp=datetime.now(UTC).isoformat(),
        case_results=case_results,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    return summary
