# Operational Runbook — RAG Learning Lab

## 1. Local Startup
```powershell
.venv\Scripts\Activate.ps1
# Start FastAPI backend
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
# Start Streamlit UI (in a second terminal)
python -m streamlit run app/streamlit_app.py
```

## 2. Docker Startup
```powershell
docker compose up --build -d
# Verify health
curl http://localhost:8000/health/live
curl http://localhost:8000/health/ready
```

## 3. Backup & Restore
- **Vector Store & Registries:** All persistent state lives in `./chroma_db/` (ChromaDB + `document_registry.sqlite`, `fts_index.sqlite`, `conversations.sqlite`, `experiments.sqlite`).
- **Backup:** Stop writers, then archive `./chroma_db/` and `./watch_folder/`.
- **Restore / Rebuild:** Restore `./chroma_db/` or run `POST /api/v1/index` with `{"force_rebuild": true}` to rebuild from `./watch_folder/`.

## 4. Verification & Benchmarks
```powershell
ruff check --no-cache app tests
pytest -p no:cacheprovider
pytest -p no:cacheprovider -m integration
```

## 5. Troubleshooting
- **Ollama unreachable (`500 GENERATION_ERROR`):** Ensure `ollama serve` is running on `http://localhost:11434` and `llama3.2:latest` is pulled (`ollama list`).
- **Embedding model mismatch:** Check `GET /health/ready`; if `stored_embedding_model` differs from `RAG_EMBEDDING_MODEL`, run a full re-index (`force_rebuild=True`).
