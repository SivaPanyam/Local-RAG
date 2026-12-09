"""End-to-end RAG query pipeline with streaming, multi-query expansion, reranking, citations, and reliability."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .citations import verify_citations
from .context import build_context, expand_neighbor_chunks
from .core.config import get_settings
from .core.observability import RequestTracer, get_logger
from .generation import classify_question, generate_answer, generate_answer_stream
from .prompt import build_prompt
from .query_intelligence import expand_query
from .reliability import assess_reliability
from .reranking import rerank_documents
from .retrieval import reciprocal_rank_fusion, retrieve_documents
from .vector_store import create_vector_store
from .vision import generate_multimodal_answer

logger = get_logger("rag.pipeline")


def _retrieve_candidates(
    question: str,
    collection: Any,
    candidate_k: int,
    strategy: str,
    use_expansion: bool,
    model_name: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not use_expansion:
        return retrieve_documents(question, collection, top_k=candidate_k, strategy=strategy), [question]

    queries = expand_query(
        question,
        n_variants=2,
        llm_fn=lambda p: generate_answer(p, model_name=model_name, temperature=0.2),
    )
    if len(queries) == 1:
        return retrieve_documents(queries[0], collection, top_k=candidate_k, strategy=strategy), queries

    fused: list[dict[str, Any]] = []
    for q in queries:
        hits = retrieve_documents(q, collection, top_k=candidate_k, strategy=strategy)
        fused = reciprocal_rank_fusion(fused, hits, top_k=candidate_k) if fused else hits
    return fused, queries


def ask_question(
    question: str,
    top_k: int | None = None,
    *,
    model_name: str | None = None,
    temperature: float | None = None,
    retrieval_strategy: str | None = None,
    query_expansion: bool | None = None,
) -> dict[str, Any]:
    """Route a question through normal conversation or the full RAG pipeline."""
    settings = get_settings()
    resolved_top_k = top_k if top_k is not None else settings.top_k
    resolved_model = model_name or settings.llm_model
    resolved_strategy = retrieval_strategy or settings.retrieval_strategy
    use_expansion = query_expansion if query_expansion is not None else settings.query_expansion_enabled
    tracer = RequestTracer(logger=logger)

    with tracer.stage("classification") as meta:
        router = model_name or settings.router_model
        route = classify_question(question, model_name=router)
        meta["route"] = route
        meta["router_model"] = router

    if route == "CHAT":
        chat_prompt = f"""You are a helpful local AI assistant.

Respond naturally and briefly to the user's message.

Do not pretend that the message is a document question.

User:
{question}

Answer:"""
        with tracer.stage("generation", {"route": "CHAT"}):
            answer = generate_answer(chat_prompt, model_name=resolved_model, temperature=temperature)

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
            "model": resolved_model,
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
    with tracer.stage("retrieval", {"top_k": candidate_k, "strategy": resolved_strategy, "query_expansion": use_expansion}) as meta:
        candidates, expanded_queries = _retrieve_candidates(
            question, collection, candidate_k, resolved_strategy, use_expansion, resolved_model
        )
        meta["retrieved_count"] = len(candidates)
        meta["queries_used"] = len(expanded_queries)

    if settings.rerank_enabled:
        with tracer.stage("reranking", {"top_k": resolved_top_k}) as meta:
            reranked = rerank_documents(question, candidates, top_k=resolved_top_k)
            meta["reranked_count"] = len(reranked)
    else:
        reranked = candidates[:resolved_top_k]

    with tracer.stage("context_engineering") as meta:
        enriched = (
            expand_neighbor_chunks(reranked, collection)
            if settings.neighbor_expansion_enabled
            else reranked
        )
        context_sources, ctx_stats = build_context(
            enriched,
            max_tokens=settings.context_max_tokens,
            ordering=settings.context_ordering,
        )
        meta.update(ctx_stats)

    with tracer.stage("prompt_construction") as meta:
        prompt = build_prompt(question, context_sources)
        meta["prompt_chars"] = len(prompt)

    image_paths = [
        Path(str(src["metadata"]["image_path"]))
        for src in context_sources
        if (src.get("metadata") or {}).get("modality") == "image"
        and (src.get("metadata") or {}).get("image_path")
        and Path(str(src["metadata"]["image_path"])).is_file()
    ]
    used_model = settings.vision_model if (image_paths and settings.multimodal_enabled) else resolved_model

    with tracer.stage("generation", {"route": "DOCUMENT", "model": used_model, "images": len(image_paths)}):
        if image_paths and settings.multimodal_enabled:
            answer = generate_multimodal_answer(prompt, image_paths, model_name=used_model, temperature=temperature)
        else:
            answer = generate_answer(prompt, model_name=used_model, temperature=temperature)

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
        "expanded_queries": expanded_queries,
        "citations": citation_report["citations"],
        "invalid_citations": citation_report["invalid_citations"],
        "citation_coverage": citation_report["citation_coverage"],
        "reliability": reliability,
        "route": "DOCUMENT",
        "model": used_model,
        "latency_ms": tracer.total_latency_ms,
        "stages": [s.model_dump() for s in tracer.stages],
    }


def stream_ask_question(
    question: str,
    top_k: int | None = None,
    *,
    model_name: str | None = None,
    temperature: float | None = None,
    retrieval_strategy: str | None = None,
    query_expansion: bool | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream stage events, generated tokens, and final verified result."""
    settings = get_settings()
    resolved_top_k = top_k if top_k is not None else settings.top_k
    resolved_model = model_name or settings.llm_model
    resolved_strategy = retrieval_strategy or settings.retrieval_strategy
    use_expansion = query_expansion if query_expansion is not None else settings.query_expansion_enabled
    tracer = RequestTracer(logger=logger)

    yield {"type": "stage", "stage": "classification"}
    with tracer.stage("classification") as meta:
        router = model_name or settings.router_model
        route = classify_question(question, model_name=router)
        meta["route"] = route
        meta["router_model"] = router

    if route == "CHAT":
        chat_prompt = (
            "You are a helpful local AI assistant.\n\n"
            f"User:\n{question}\n\nAnswer:"
        )
        yield {"type": "stage", "stage": "generation"}
        parts: list[str] = []
        with tracer.stage("generation", {"route": "CHAT"}):
            for tok in generate_answer_stream(chat_prompt, model_name=resolved_model, temperature=temperature):
                parts.append(tok)
                yield {"type": "token", "token": tok}
        answer = "".join(parts).strip()
        yield {
            "type": "done",
            "result": {
                "request_id": tracer.request_id,
                "trace_id": tracer.trace_id,
                "answer": answer,
                "sources": [],
                "citations": [],
                "invalid_citations": [],
                "citation_coverage": 1.0,
                "reliability": {"assessment": "n/a", "score_type": "heuristic", "score": 1.0, "signals": {}, "explanation": "Conversational response."},
                "route": "CHAT",
                "model": resolved_model,
                "latency_ms": tracer.total_latency_ms,
                "stages": [s.model_dump() for s in tracer.stages],
            },
        }
        return

    with tracer.stage("vector_store"):
        collection = create_vector_store()

    yield {"type": "stage", "stage": "retrieval"}
    candidate_k = max(resolved_top_k, settings.rerank_candidate_pool) if settings.rerank_enabled else resolved_top_k
    with tracer.stage("retrieval", {"top_k": candidate_k, "strategy": resolved_strategy}) as meta:
        candidates, expanded_queries = _retrieve_candidates(
            question, collection, candidate_k, resolved_strategy, use_expansion, resolved_model
        )
        meta["retrieved_count"] = len(candidates)

    if settings.rerank_enabled:
        yield {"type": "stage", "stage": "reranking"}
        with tracer.stage("reranking", {"top_k": resolved_top_k}) as meta:
            reranked = rerank_documents(question, candidates, top_k=resolved_top_k)
            meta["reranked_count"] = len(reranked)
    else:
        reranked = candidates[:resolved_top_k]

    with tracer.stage("context_engineering") as meta:
        enriched = (
            expand_neighbor_chunks(reranked, collection)
            if settings.neighbor_expansion_enabled
            else reranked
        )
        context_sources, ctx_stats = build_context(enriched, max_tokens=settings.context_max_tokens, ordering=settings.context_ordering)
        meta.update(ctx_stats)

    with tracer.stage("prompt_construction") as meta:
        prompt = build_prompt(question, context_sources)
        meta["prompt_chars"] = len(prompt)

    yield {"type": "stage", "stage": "generation"}
    parts = []
    with tracer.stage("generation", {"route": "DOCUMENT"}):
        for tok in generate_answer_stream(prompt, model_name=resolved_model, temperature=temperature):
            parts.append(tok)
            yield {"type": "token", "token": tok}
    answer = "".join(parts).strip()

    with tracer.stage("citation_verification") as meta:
        citation_report = verify_citations(answer, context_sources)
        meta["valid_citations"] = len(citation_report["citations"])
        meta["invalid_citations"] = len(citation_report["invalid_citations"])

    with tracer.stage("reliability_assessment") as meta:
        reliability = assess_reliability(answer, context_sources, citation_report)
        meta["assessment"] = reliability["assessment"]

    yield {
        "type": "done",
        "result": {
            "request_id": tracer.request_id,
            "trace_id": tracer.trace_id,
            "answer": answer,
            "sources": context_sources,
            "retrieved_candidates": candidates,
            "expanded_queries": expanded_queries,
            "citations": citation_report["citations"],
            "invalid_citations": citation_report["invalid_citations"],
            "citation_coverage": citation_report["citation_coverage"],
            "reliability": reliability,
            "route": "DOCUMENT",
            "model": resolved_model,
            "latency_ms": tracer.total_latency_ms,
            "stages": [s.model_dump() for s in tracer.stages],
        },
    }
