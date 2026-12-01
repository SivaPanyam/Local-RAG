# RAG Learning Lab

A local-first, privacy-preserving, production-oriented **Retrieval-Augmented Generation (RAG)** platform and interactive engineering laboratory built with Python 3.12, FastEmbed, ChromaDB, Okapi BM25, Ollama, FastAPI, and Streamlit.

No paid APIs or cloud subscriptions are required.

---

## Architecture

- **Core Foundation (`app/core/`):** `pydantic-settings` configuration (`RAG_*` env vars), typed Pydantic v2 models, structured `RAGError` hierarchy, and JSON logging + `RequestTracer` stage telemetry.
- **Ingestion & Registry (`app/ingestion.py`, `app/registry.py`):** Path-traversal & magic-byte validation, SHA-256 content hashing, SQLite `DocumentRegistry` version tracking, failure isolation, and loaders for `.pdf`, `.txt`, `.md`, `.csv`, `.html`, and `.docx`.
- **Chunking (`app/chunking.py`):** `fixed`, `recursive`, `sentence`, `token`, and `structure_aware` strategies with chunk distribution analytics.
- **Hybrid Retrieval & Reranking (`app/retrieval.py`, `app/reranking.py`):** Cached CUDA/CPU FastEmbed (`BAAI/bge-small-en-v1.5`), pure-Python Okapi BM25, weighted Reciprocal Rank Fusion (RRF), and local lexical+RRF reranking with duplicate suppression.
- **Context, Citations & Reliability (`app/context.py`, `app/prompt.py`, `app/citations.py`, `app/reliability.py`):** Token-budgeted `lost_in_middle` ordering, `<untrusted_context>` prompt hardening, `[1]` inline citation verification, and explicit `heuristic` reliability scoring + abstention.
- **Conversational RAG & Experiments (`app/conversations.py`, `app/experiments.py`):** SQLite session history + query reformulation and reproducible experiment tracking.
- **Backend API & UI (`app/api.py`, `app/streamlit_app.py`):** Versioned FastAPI `/api/v1/*` endpoints and an interactive Streamlit workspace + 17 RAG Learning Laboratories.

---

## Quick Start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2
python -m streamlit run app/streamlit_app.py
```

FastAPI server:
```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

---

## Measured Retrieval Benchmarks (`eval/datasets/bcs506_v1.json`, `top_k=3`)

| Strategy | Precision@3 | Recall@3 | HitRate@3 | MRR | NDCG@3 | EvidenceHit | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` (`bge-small-en-v1.5`) | 0.8519 | 0.9444 | 1.0 | 1.0 | 0.8889 | 0.8889 | 28.88 |
| `sparse` (Okapi BM25) | 0.9259 | 1.0 | 1.0 | 1.0 | 0.9410 | 1.0 | 94.38 |
| `hybrid` (RRF `k=60`) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8889 | 100.18 |
| `hybrid + rerank` (`pool=10`) | 0.9630 | 1.0 | 1.0 | 1.0 | 0.9739 | 1.0 | 102.52 |

---

## Testing & Linting

```powershell
ruff check --no-cache app tests
pytest -p no:cacheprovider
pytest -p no:cacheprovider -m integration
```

See [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md), [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md), and [docs/RUNBOOK.md](docs/RUNBOOK.md).
