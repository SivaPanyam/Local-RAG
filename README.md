# RAG Learning Lab

**Interactive GitHub Pages Showcase:** https://sivapanyam.github.io/Local-RAG/ *(auto-deployed from `site/` via `.github/workflows/pages.yml`)*

A local-first, privacy-preserving, enterprise-oriented **Multimodal & Ontology-Grounded RAG** platform, FastAPI service, and 17-module interactive engineering laboratory built with Python 3.12, FastEmbed, ChromaDB, SQLite FTS5, Ollama (`gemma3:1b`, `llama3.2`, `qwen2.5:3b`, `qwen2.5vl:3b`), FastAPI, Altair, and Streamlit.

No paid APIs or cloud subscriptions are required.

---

## Key Capabilities

- **Production Document Ingestion (`app/ingestion.py`, `app/registry.py`):** Path-traversal & magic-byte validation, SHA-256 content hashing, SQLite `DocumentRegistry` version tracking, incremental sync (new/changed/duplicate/deleted), per-file failure isolation, and table-aware loaders for `.pdf`, `.txt`, `.md`, `.csv`, `.html`, `.docx`, `.xlsx`, `.pptx`, and `.json`.
- **Multi-Strategy Chunking Engine (`app/chunking.py`):** `fixed`, `recursive`, `sentence`, `token`, and `structure_aware` (section-preserving) strategies with distribution analytics.
- **Multimodal & Multi-Model Routing (`app/vision.py`, `app/rag_pipeline.py`):** Supports `.png`, `.jpg`, `.jpeg`, and `.webp` images with VLM OCR/diagram captioning (`qwen2.5vl:3b`), routes query classification to `gemma3:1b`, structured extraction to `qwen2.5:3b`, visual QA to `qwen2.5vl:3b`, and text synthesis to `llama3.2:latest`.
- **Enterprise Ontology & Tri-Index GraphRAG (`app/ontology/`):** Versioned `OntologySchema` (canonical entity types, typed relations, acronym alias resolution), persistent SQLite `OntologyGraphStore` (1–2 hop neighborhood traversal), and Tri-Index RRF fusion (`ChromaDB + SQLite FTS5 + Knowledge Graph`) with an interactive **Enterprise Ontology & Graph** workspace tab.
- **Neighbor-Expanded Context, Grounded Generation & Security (`app/context.py`, `app/prompt.py`, `app/generation.py`):** Adjacent `chunk_id ± 1` neighbor expansion, `3000`-token budget with `lost_in_middle` ordering, `<untrusted_context>` prompt-injection framing, 1-shot inline citation prompting, bounded Ollama retries, and token streaming (`generate_answer_stream`).
- **Verifiable Citations & Heuristic Reliability (`app/citations.py`, `app/reliability.py`):** Sentence-level `[1]` citation verification, fabricated citation detection, explicit `score_type="heuristic"` reliability assessment, and abstention handling.
- **Conversational RAG & Experiment Tracking (`app/conversations.py`, `app/experiments.py`):** SQLite session-isolated history, follow-up query reformulation, and reproducible experiment logging (dataset version, config, model versions, git commit, metrics).
- **Observability & Evaluation (`app/core/observability.py`, `app/evaluation.py`):** Structured JSON logging with secret/prompt redaction, per-stage `RequestTracer` spans, deterministic retrieval metrics (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`, `EvidenceHit`), and end-to-end abstention/citation evaluation.
- **FastAPI Backend & Streaming SSE (`app/api.py`):** Versioned `/api/v1/*` REST + Server-Sent Events (`/api/v1/query/stream`), `/health/live`, `/health/ready`, and `/metrics`.
- **Streamlit Engineering Console & 17 Learning Labs (`app/streamlit_app.py`, `app/ui/learning_labs.py`, `app/ui/visualizations.py`):** Dark engineering theme, live `st.write_stream()` answers, Altair stage-latency waterfalls, 2D NumPy-SVD embedding scatter plots, XSS-safe highlighted evidence, and 17 interactive RAG stage laboratories.

---

## Project Structure

```text
rag/
├── .github/workflows/
│   ├── ci.yml
│   └── pages.yml
├── .streamlit/config.toml
├── app/
│   ├── core/
│   │   ├── config.py
│   │   ├── exceptions.py
│   │   ├── models.py
│   │   └── observability.py
│   ├── ontology/
│   │   ├── __init__.py
│   │   ├── extractor.py
│   │   ├── graph_store.py
│   │   └── schema.py
│   ├── ui/
│   │   ├── learning_labs.py
│   │   └── visualizations.py
│   ├── api.py
│   ├── chunking.py
│   ├── citations.py
│   ├── context.py
│   ├── conversations.py
│   ├── embeddings.py
│   ├── evaluation.py
│   ├── experiments.py
│   ├── generation.py
│   ├── indexing.py
│   ├── ingestion.py
│   ├── prompt.py
│   ├── query_intelligence.py
│   ├── rag_pipeline.py
│   ├── registry.py
│   ├── reliability.py
│   ├── reranking.py
│   ├── retrieval.py
│   ├── sparse_index.py
│   ├── streamlit_app.py
│   ├── vector_store.py
│   └── vision.py
├── docs/
│   ├── API.md
│   ├── ARCHITECTURE.md
│   ├── PROJECT_STATUS.md
│   ├── RUNBOOK.md
│   └── THREAT_MODEL.md
├── eval/
│   ├── datasets/bcs506_v1.json
│   └── reports/
├── site/
│   └── index.html
├── tests/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── run_app.py
```

---

## Quick Start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2
```

Run Streamlit UI (`http://localhost:8501`):
```powershell
python -m streamlit run app/streamlit_app.py
```

Run FastAPI Backend (`http://localhost:8000/docs`):
```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Run with Docker Compose:
```powershell
docker compose up --build -d
```

---

## Measured Benchmarks (`eval/datasets/bcs506_v1.json`, `top_k=3`)

### Retrieval Quality & Latency

| Strategy | Precision@3 | Recall@3 | HitRate@3 | MRR | NDCG@3 | EvidenceHit | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` (`bge-small-en-v1.5`) | 0.8519 | 0.9444 | 1.0 | 1.0 | 0.8889 | 0.8889 | 28.88 |
| `sparse` (Okapi BM25) | 0.9259 | 1.0 | 1.0 | 1.0 | 0.9410 | 1.0 | 94.38 |
| `hybrid` (RRF `k=60`) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8889 | 100.18 |
| `hybrid + rerank` (`pool=10`, in-mem BM25) | 0.9630 | 1.0 | 1.0 | 1.0 | 0.9739 | 1.0 | 102.52 |
| `hybrid + rerank` (`pool=20`, SQLite FTS5) | 0.9259 | 1.0 | 1.0 | 1.0 | 0.9479 | 1.0 | 48.83 |

### End-to-End Pipeline (`llama3.2:latest`)

| Prompt Version | Answered Rate | Abstention Acc | Valid Citation Rate | Invalid Citation Rate | Citation Coverage | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `v1` (zero-shot) | 0.8889 | 1.0 | 0.2222 | 0.0 | 0.3333 | 3301.24 |
| `v2` (1-shot citation) | 1.0 | 1.0 | 1.0 | 0.0 | 0.9296 | 2670.24 |

---

## Testing & Linting

```powershell
ruff check --no-cache app tests
pytest -p no:cacheprovider                # 64 deterministic unit & API contract tests
pytest -p no:cacheprovider -m integration # 4 live ChromaDB + FastEmbed + Ollama tests
```

---

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [API Reference](docs/API.md)
- [Threat Model](docs/THREAT_MODEL.md)
- [Operational Runbook](docs/RUNBOOK.md)
- [Project Status & Audit](docs/PROJECT_STATUS.md)
