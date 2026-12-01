"""Production FastAPI backend for RAG Learning Lab."""

import json
from collections import deque
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .citations import verify_citations
from .context import build_context
from .conversations import ConversationStore, chat_with_rag
from .core.config import get_settings
from .core.exceptions import RAGError, ValidationError
from .core.observability import RequestTracer
from .evaluation import evaluate_retrieval
from .experiments import ExperimentTracker
from .generation import generate_answer_stream
from .indexing import process_documents
from .prompt import build_prompt
from .rag_pipeline import ask_question
from .registry import DocumentRegistry
from .reliability import assess_reliability
from .reranking import rerank_documents
from .retrieval import RetrievalStrategy, retrieve_documents
from .vector_store import ChromaVectorStore

app = FastAPI(
    title="RAG Learning Lab API",
    version="0.2.0",
    description="Local-first, observable RAG engineering and learning platform API.",
)

_RECENT_TRACES: deque[dict[str, Any]] = deque(maxlen=100)
_METRICS = {"total_requests": 0, "total_errors": 0}


@app.exception_handler(RAGError)
async def rag_error_handler(_request, exc: RAGError):
    _METRICS["total_errors"] += 1
    status_code = 422 if isinstance(exc, ValidationError) else 500
    return JSONResponse(status_code=status_code, content=exc.to_dict())


class IndexRequest(BaseModel):
    incremental: bool = True
    force_rebuild: bool = False


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=50)
    strategy: RetrievalStrategy = "hybrid"
    rerank: bool = True


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=50)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    top_k: int = Field(default=3, ge=1, le=50)


class EvalRunRequest(BaseModel):
    dataset_path: str = "eval/datasets/bcs506_v1.json"
    top_k: int = Field(default=3, ge=1, le=20)
    strategy: RetrievalStrategy = "hybrid"


class ExperimentRunRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    dataset_path: str = "eval/datasets/bcs506_v1.json"
    retrieval_strategy: RetrievalStrategy = "hybrid"
    top_k: int = Field(default=3, ge=1, le=20)
    rerank: bool = True
    rerank_pool: int = Field(default=10, ge=1, le=50)


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def health_ready() -> dict[str, Any]:
    settings = get_settings()
    vs_health = ChromaVectorStore().health_check()
    ollama_ok = False
    try:
        resp = requests.get(settings.ollama_tags_url, timeout=3)
        ollama_ok = resp.status_code == 200
    except Exception:
        ollama_ok = False

    ready = vs_health.get("status") == "ok" and ollama_ok
    return {
        "status": "ready" if ready else "degraded",
        "vector_store": vs_health,
        "ollama_reachable": ollama_ok,
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    vs = ChromaVectorStore()
    reg = DocumentRegistry()
    exp = ExperimentTracker()
    return {
        "total_requests": _METRICS["total_requests"],
        "total_errors": _METRICS["total_errors"],
        "vector_count": vs.count(),
        "active_documents": len(reg.list_active_sources()),
        "experiments_count": len(exp.list_experiments()),
    }


@app.get("/api/v1/documents")
def list_documents(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    rows = DocumentRegistry().list_all()
    return {"total": len(rows), "items": rows[offset : offset + limit]}


@app.post("/api/v1/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
    settings = get_settings()
    if not file.filename:
        raise ValidationError("Filename is required")

    safe_name = Path(file.filename).name
    if safe_name != file.filename or safe_name.startswith("."):
        raise ValidationError("Invalid filename")

    ext = Path(safe_name).suffix.lower()
    if ext not in settings.supported_extensions:
        raise ValidationError(f"Unsupported extension '{ext}'")

    content = await file.read()
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if not content or len(content) > max_bytes:
        raise ValidationError("File is empty or exceeds max_file_size_mb")

    settings.watch_folder.mkdir(parents=True, exist_ok=True)
    dest = (settings.watch_folder / safe_name).resolve()
    dest.relative_to(settings.watch_folder.resolve())
    dest.write_bytes(content)

    index_result = process_documents(incremental=True)
    return {"filename": safe_name, "size_bytes": len(content), "indexing": index_result}


@app.delete("/api/v1/documents/{source_key:path}")
def delete_document(source_key: str) -> dict[str, Any]:
    reg = DocumentRegistry()
    existing = reg.get_by_source(source_key)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Document '{source_key}' not found")
    ChromaVectorStore().delete_by_source(source_key)
    reg.mark_deleted(source_key)
    return {"deleted": source_key}


@app.post("/api/v1/index")
def trigger_index(req: IndexRequest) -> dict[str, Any]:
    return process_documents(incremental=req.incremental, force_rebuild=req.force_rebuild)


@app.post("/api/v1/search")
def search_documents(req: SearchRequest) -> dict[str, Any]:
    _METRICS["total_requests"] += 1
    vs = ChromaVectorStore()
    pool = max(req.top_k, 10) if req.rerank else req.top_k
    candidates = retrieve_documents(req.question, vs.collection, top_k=pool, strategy=req.strategy)
    results = rerank_documents(req.question, candidates, top_k=req.top_k) if req.rerank else candidates
    return {"query": req.question, "strategy": req.strategy, "results": results}


@app.post("/api/v1/query")
def query_rag(req: QueryRequest) -> dict[str, Any]:
    _METRICS["total_requests"] += 1
    result = ask_question(req.question, top_k=req.top_k)
    _RECENT_TRACES.appendleft(
        {
            "request_id": result["request_id"],
            "trace_id": result["trace_id"],
            "route": result["route"],
            "latency_ms": result["latency_ms"],
            "stages": result["stages"],
            "reliability": result.get("reliability"),
        }
    )
    return result


@app.post("/api/v1/query/stream")
def query_rag_stream(req: QueryRequest) -> StreamingResponse:
    """Stream grounded RAG tokens followed by a final verified metadata SSE event."""
    _METRICS["total_requests"] += 1
    settings = get_settings()
    tracer = RequestTracer()
    vs = ChromaVectorStore()
    pool = max(req.top_k, settings.rerank_candidate_pool) if settings.rerank_enabled else req.top_k
    candidates = retrieve_documents(req.question, vs.collection, top_k=pool)
    reranked = rerank_documents(req.question, candidates, top_k=req.top_k) if settings.rerank_enabled else candidates[:req.top_k]
    context_sources, _ = build_context(reranked, max_tokens=settings.context_max_tokens, ordering=settings.context_ordering)
    prompt = build_prompt(req.question, context_sources)

    def _event_stream():
        parts: list[str] = []
        for token in generate_answer_stream(prompt):
            parts.append(token)
            yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
        full_answer = "".join(parts).strip()
        citation_report = verify_citations(full_answer, context_sources)
        reliability = assess_reliability(full_answer, context_sources, citation_report)
        final_payload = {
            "request_id": tracer.request_id,
            "trace_id": tracer.trace_id,
            "answer": full_answer,
            "citations": citation_report["citations"],
            "invalid_citations": citation_report["invalid_citations"],
            "reliability": reliability,
            "latency_ms": tracer.total_latency_ms,
        }
        yield f"event: done\ndata: {json.dumps(final_payload)}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


@app.post("/api/v1/chat")
def chat_rag(req: ChatRequest) -> dict[str, Any]:
    _METRICS["total_requests"] += 1
    result = chat_with_rag(req.question, session_id=req.session_id, top_k=req.top_k)
    _RECENT_TRACES.appendleft(
        {
            "request_id": result["request_id"],
            "trace_id": result["trace_id"],
            "session_id": result["session_id"],
            "route": result["route"],
            "latency_ms": result["latency_ms"],
            "stages": result["stages"],
        }
    )
    return result


@app.delete("/api/v1/chat/{session_id}")
def delete_chat_session(session_id: str) -> dict[str, str]:
    ConversationStore().delete_session(session_id)
    return {"deleted_session": session_id}


@app.get("/api/v1/evaluations")
def list_evaluations() -> dict[str, Any]:
    reports_dir = Path("eval/reports")
    if not reports_dir.exists():
        return {"reports": []}
    items = []
    for path in sorted(reports_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.pop("case_results", None)
        data["file"] = path.name
        items.append(data)
    return {"reports": items}


@app.post("/api/v1/evaluations")
def run_evaluation(req: EvalRunRequest) -> dict[str, Any]:
    vs = ChromaVectorStore()
    summary = evaluate_retrieval(
        req.dataset_path,
        retriever_fn=lambda q, k: retrieve_documents(q, vs.collection, top_k=k, strategy=req.strategy),
        top_k=req.top_k,
    )
    return summary.model_dump()


@app.get("/api/v1/experiments")
def list_experiments() -> dict[str, Any]:
    return {"experiments": ExperimentTracker().list_experiments()}


@app.post("/api/v1/experiments")
def run_experiment(req: ExperimentRunRequest) -> dict[str, Any]:
    return ExperimentTracker().run_retrieval_experiment(
        name=req.name,
        dataset_path=req.dataset_path,
        retrieval_strategy=req.retrieval_strategy,
        top_k=req.top_k,
        rerank=req.rerank,
        rerank_pool=req.rerank_pool,
    )


@app.get("/api/v1/traces")
def get_traces() -> dict[str, Any]:
    return {"traces": list(_RECENT_TRACES)}


@app.get("/api/v1/models")
def list_models() -> dict[str, Any]:
    settings = get_settings()
    ollama_models: list[str] = []
    try:
        resp = requests.get(settings.ollama_tags_url, timeout=3)
        if resp.status_code == 200:
            ollama_models = [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        ollama_models = []

    return {
        "configured_llm": settings.llm_model,
        "configured_embedding_model": settings.embedding_model,
        "ollama_models": ollama_models,
    }
