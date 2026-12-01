# API Reference — RAG Learning Lab (`app/api.py`)

Base URL (local): `http://127.0.0.1:8000` (Swagger UI at `/docs`).

## Health & Telemetry
- `GET /health/live` → `{"status": "ok"}`
- `GET /health/ready` → Checks `ChromaVectorStore.health_check()` and Ollama `/api/tags` reachability.
- `GET /metrics` → Returns `total_requests`, `total_errors`, `vector_count`, `active_documents`, `experiments_count`.
- `GET /api/v1/traces` → Returns last 100 in-memory request traces with per-stage durations.
- `GET /api/v1/models` → Returns configured LLM/embedding models and locally installed Ollama models.

## Documents & Indexing
- `GET /api/v1/documents?offset=0&limit=50` → Paginated list from `DocumentRegistry`.
- `POST /api/v1/documents/upload` → Multipart upload with filename sanitization, extension/size validation, and automatic incremental indexing.
- `DELETE /api/v1/documents/{source_key}` → Removes vectors from ChromaDB and marks document deleted in `DocumentRegistry`.
- `POST /api/v1/index` → Body `{"incremental": true, "force_rebuild": false}`.

## Search, Query & Chat
- `POST /api/v1/search` → Body `{"question": "...", "top_k": 3, "strategy": "hybrid", "rerank": true}`.
- `POST /api/v1/query` → Body `{"question": "...", "top_k": 3}`. Returns `request_id`, `trace_id`, `route`, `answer`, `citations`, `invalid_citations`, `citation_coverage`, `reliability`, `latency_ms`, `stages`.
- `POST /api/v1/query/stream` → Server-Sent Events (`text/event-stream`) emitting `event: token` chunks followed by `event: done` with verified `citations` and `reliability`.
- `POST /api/v1/chat` → Body `{"question": "...", "session_id": null, "top_k": 3}`. Persists turns in `ConversationStore` and reformulates follow-up queries.
- `DELETE /api/v1/chat/{session_id}` → Deletes session history.

## Evaluation & Experiments
- `GET /api/v1/evaluations` → Lists saved JSON reports in `eval/reports/`.
- `POST /api/v1/evaluations` → Runs `evaluate_retrieval()` on `eval/datasets/bcs506_v1.json`.
- `GET /api/v1/experiments` → Lists logged `ExperimentTracker` runs.
- `POST /api/v1/experiments` → Executes and persists a retrieval experiment.
