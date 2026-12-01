"""End-to-end RAG query pipeline with request-level tracing."""

from typing import Any

from .core.config import get_settings
from .core.observability import RequestTracer, get_logger
from .generation import classify_question, generate_answer
from .prompt import build_prompt
from .retrieval import retrieve_documents
from .vector_store import create_vector_store

logger = get_logger("rag.pipeline")


def ask_question(question: str, top_k: int | None = None) -> dict[str, Any]:
    """Route a question through normal conversation or the RAG pipeline."""
    settings = get_settings()
    resolved_top_k = top_k if top_k is not None else settings.top_k
    tracer = RequestTracer(logger=logger)

    with tracer.stage("classification") as meta:
        route = classify_question(question)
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
            "route": "CHAT",
            "model": settings.llm_model,
            "latency_ms": tracer.total_latency_ms,
            "stages": [s.model_dump() for s in tracer.stages],
        }

    with tracer.stage("vector_store"):
        collection = create_vector_store()

    with tracer.stage("retrieval", {"top_k": resolved_top_k}) as meta:
        retrieved_documents = retrieve_documents(question, collection, top_k=resolved_top_k)
        meta["retrieved_count"] = len(retrieved_documents)

    with tracer.stage("prompt_construction") as meta:
        prompt = build_prompt(question, retrieved_documents)
        meta["prompt_chars"] = len(prompt)

    with tracer.stage("generation", {"route": "DOCUMENT"}):
        answer = generate_answer(prompt)

    return {
        "request_id": tracer.request_id,
        "trace_id": tracer.trace_id,
        "answer": answer,
        "sources": retrieved_documents,
        "route": "DOCUMENT",
        "model": settings.llm_model,
        "latency_ms": tracer.total_latency_ms,
        "stages": [s.model_dump() for s in tracer.stages],
    }
