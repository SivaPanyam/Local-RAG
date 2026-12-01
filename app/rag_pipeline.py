"""End-to-end RAG query pipeline with reranking, context engineering, citations, and reliability."""

from typing import Any

from .citations import verify_citations
from .context import build_context
from .core.config import get_settings
from .core.observability import RequestTracer, get_logger
from .generation import classify_question, generate_answer
from .prompt import build_prompt
from .reliability import assess_reliability
from .reranking import rerank_documents
from .retrieval import retrieve_documents
from .vector_store import create_vector_store

logger = get_logger("rag.pipeline")


def ask_question(
    question: str,
    top_k: int | None = None,
    *,
    model_name: str | None = None,
    temperature: float | None = None,
    retrieval_strategy: str | None = None,
) -> dict[str, Any]:
    """Route a question through normal conversation or the full RAG pipeline."""
    settings = get_settings()
    resolved_top_k = top_k if top_k is not None else settings.top_k
    resolved_model = model_name or settings.llm_model
    resolved_strategy = retrieval_strategy or settings.retrieval_strategy
    tracer = RequestTracer(logger=logger)

    with tracer.stage("classification") as meta:
        route = classify_question(question, model_name=resolved_model)
        meta["route"] = route

    if route == "CHAT":
        chat_prompt = f"""You are a helpful local AI assistant.

Respond naturally and briefly to the user's message.

Do not pretend that the message is a document question.

User:
{question}

Answer:"""
        with tracer.stage("generation", {"route": "CHAT"}):
            answer = generate_answer(chat_prompt)

        return {
            "request_id": tracer.request_id,
            "trace_id": tracer.trace_id,
            "answer": answer,
            "sources": [],
            "citations": [],
            "invalid_citations": [],
            "citation_coverage": 1.0,
            "reliability": {
                "assessment": "n/a",
                "score_type": "heuristic",
                "score": 1.0,
                "signals": {},
                "explanation": "Conversational response; no document retrieval required.",
            },
            "route": "CHAT",
            "model": settings.llm_model,
            "latency_ms": tracer.total_latency_ms,
            "stages": [s.model_dump() for s in tracer.stages],
        }

    with tracer.stage("vector_store"):
        collection = create_vector_store()

    candidate_k = (
        max(resolved_top_k, settings.rerank_candidate_pool)
        if settings.rerank_enabled
        else resolved_top_k
    )
    with tracer.stage("retrieval", {"top_k": candidate_k, "strategy": resolved_strategy}) as meta:
        candidates = retrieve_documents(question, collection, top_k=candidate_k, strategy=resolved_strategy)
        meta["retrieved_count"] = len(candidates)

    if settings.rerank_enabled:
        with tracer.stage("reranking", {"top_k": resolved_top_k}) as meta:
            reranked = rerank_documents(question, candidates, top_k=resolved_top_k)
            meta["reranked_count"] = len(reranked)
    else:
        reranked = candidates[:resolved_top_k]

    with tracer.stage("context_engineering") as meta:
        context_sources, ctx_stats = build_context(
            reranked,
            max_tokens=settings.context_max_tokens,
            ordering=settings.context_ordering,
        )
        meta.update(ctx_stats)

    with tracer.stage("prompt_construction") as meta:
        prompt = build_prompt(question, context_sources)
        meta["prompt_chars"] = len(prompt)

    with tracer.stage("generation", {"route": "DOCUMENT"}):
        answer = generate_answer(prompt, model_name=resolved_model, temperature=temperature)

    with tracer.stage("citation_verification") as meta:
        citation_report = verify_citations(answer, context_sources)
        meta["valid_citations"] = len(citation_report["citations"])
        meta["invalid_citations"] = len(citation_report["invalid_citations"])

    with tracer.stage("reliability_assessment") as meta:
        reliability = assess_reliability(answer, context_sources, citation_report)
        meta["assessment"] = reliability["assessment"]

    return {
        "request_id": tracer.request_id,
        "trace_id": tracer.trace_id,
        "answer": answer,
        "sources": context_sources,
        "retrieved_candidates": candidates,
        "citations": citation_report["citations"],
        "invalid_citations": citation_report["invalid_citations"],
        "citation_coverage": citation_report["citation_coverage"],
        "reliability": reliability,
        "route": "DOCUMENT",
        "model": settings.llm_model,
        "latency_ms": tracer.total_latency_ms,
        "stages": [s.model_dump() for s in tracer.stages],
    }
