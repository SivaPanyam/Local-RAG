# RAG Learning Lab — Project Status & Repository Audit

**Last Updated:** 2026-12-02  
**Current Phase:** Complete Production Platform (Phases 0–25 + FTS5 1,000+ Doc Scalability, Neighbor Expansion & XLSX/PPTX/JSON/Table Support) — **COMPLETED**  
**Status:** Verified with 58 deterministic unit/contract tests, 4 live integration tests, Ruff clean, live FastAPI + Streamlit checks, and end-to-end benchmarks.

### Retrieval Benchmark Comparison (`eval/datasets/bcs506_v1.json`, `top_k=3`, 2026-12-01)
| Strategy | Precision@3 | Recall@3 | HitRate@3 | MRR | NDCG@3 | EvidenceHit | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` (`bge-small-en-v1.5`) | 0.8519 | 0.9444 | 1.0 | 1.0 | 0.8889 | 0.8889 | 28.88 |
| `sparse` (Okapi BM25) | 0.9259 | 1.0 | 1.0 | 1.0 | 0.9410 | 1.0 | 94.38 |
| `hybrid` (RRF `k=60`) | **1.0** | **1.0** | **1.0** | **1.0** | **1.0** | 0.8889 | 100.18 |
| `hybrid + rerank` (`pool=10`) | 0.9630 | **1.0** | **1.0** | **1.0** | 0.9739 | **1.0** | 102.52 |

### End-to-End Pipeline Evaluation (`llama3.2:latest`, `bcs506_v1.json`, 2026-12-01)
| Prompt Version | Answered Rate | Abstention Acc | Valid Citation Rate | Invalid Citation Rate | Citation Coverage | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `v1` (`e2e_v1.json`, zero-shot) | 0.8889 | 1.0 | 0.2222 | 0.0 | 0.3333 | 3301.24 |
| `v2` (`e2e_v2.json`, 1-shot citation) | **1.0** | **1.0** | **1.0** | **0.0** | **0.9296** | **2670.24** |

- `p50_latency_ms`: `2670.24` ms | `p95_latency_ms`: `24572.52` ms
- **FastAPI Live Smoke Test:** `/health/live` (200), `/health/ready` (200, `vector_count=533`, `ollama_reachable=True`), `/metrics` (200, `active_documents=5`), `/api/v1/models` (200), `/api/v1/query/stream` (SSE verified)

---

## 1. Baseline Verification Measurements (2026-12-01)

| Metric | Measured Value | Notes |
|---|---:|---|
| Python Version | 3.12.10 | `.venv\Scripts\python.exe` |
| Loaded Documents (`watch_folder/`) | 166 | 5 PDFs (`BCS506-module-1-pdf.pdf` to `5-pdf.pdf`, ~8.8 MB total) |
| Ingestion Latency (`load_documents`) | 53.06 s | `PyPDFLoader` sequential page-by-page extraction |
| Generated Chunks (`split_documents`) | 533 | `chunk_size=800`, `chunk_overlap=150` |
| Chunking Latency | 0.03 s | `RecursiveCharacterTextSplitter` |
| Stored Vectors (`chroma_db/`) | 533 | Collection `rag_documents`, `BAAI/bge-small-en-v1.5` (384-d) |
| Embedding Provider | `CUDAExecutionProvider` | `fastembed-gpu==0.8.0`, `onnxruntime-gpu==1.29.0` |
| Ollama Local Models | 6 models available | `llama3.2:latest`, `qwen2.5:3b`, `qwen2.5vl:3b`, `gemma3:1b`, `lukaspetrik/gemma3-tools:1b`, `nomic-embed-text:latest` |
| End-to-End Query Latency (`ask_question`) | 53.16 s | Query: `"What is Extreme Programming (XP)?"`, `route=DOCUMENT`, includes cold ONNX model load + Ollama routing + generation |

---

## 2. Repository Audit Report

| Feature | Implementation Location | Current Status | Verification Evidence | Known Limitations | Required Improvements | Priority | Dependencies |
|---|---|---|---|---|---|---|---|
| Git & Repo Hygiene | `.gitignore`, `.git/` | **BROKEN** | `git status` shows active unfinished rebase (`git rebase --continue` pending) | Rebase state left open; `README.md` is raw HTML instead of Markdown | Resolve pending rebase state cleanly; convert `README.md` to standard Markdown | P0 | None |
| Application Configuration & Contracts | None (`app/` uses module globals) | **NOT IMPLEMENTED** | Inspected all 11 files in `app/`; hardcoded `DB_PATH`, `MODEL_NAME`, `OLLAMA_URL`, `chunk_size` | No centralized settings, no env var overrides, no typed schemas or structured exceptions | Introduce `pydantic-settings` config, typed Pydantic domain models, structured exceptions, JSON logging | P0 | `pydantic-settings` (installed) |
| Document Ingestion | `app/ingestion.py` | **PARTIALLY IMPLEMENTED** | Verified `load_documents()` loads 166 pages from 5 PDFs in 53.06 s | Sequential only; no file/MIME/size validation; no content hashing; no duplicate/changed/deleted detection; crashes entire batch if 1 file fails; no DOCX/CSV/HTML | Add validation, SHA-256 hashing, stable doc IDs, manifest/state tracking, failure isolation, incremental sync, DOCX/CSV/HTML loaders | P1 | Phase 1 |
| Text Chunking | `app/chunking.py` | **VERIFIED** (basic) | `split_documents()` produced 533 chunks in 0.03 s | Only `RecursiveCharacterTextSplitter` (800/150); `chunk_id` collides if multiple docs have same source or page | Support multiple strategies (fixed, recursive, sentence, token, semantic, structure-aware, parent-child) + chunking lab | P2 | Phase 1, Phase 2 |
| Embedding Service | `app/embeddings.py` | **VERIFIED** (with perf bug) | `CUDAExecutionProvider` + `BAAI/bge-small-en-v1.5` works | **Re-instantiates ONNX model on every query** in `retrieve_documents()`; no caching; no dimension check; downloads to `%TEMP%\fastembed_cache` | Singleton/cached model provider, batching, embedding cache, model version/dimension validation | P1 | Phase 1 |
| Vector Storage & Index Mgmt | `app/vector_store.py`, `app/indexing.py` | **VERIFIED** (prototype) | `chroma_db/` has 533 vectors; `upsert` works | `process_documents()` calls `reset_vector_store()` (wipes entire DB on every index); no incremental upsert/delete; no abstraction | VectorStore interface, idempotent upserts, doc-level deletion, incremental indexing, health/compatibility checks | P1 | Phase 1, Phase 2 |
| Dense Retrieval | `app/retrieval.py` | **VERIFIED** | `tests.test_retrieval` returned chunks with distances | Re-loads embedding model per call; no metadata filtering, no similarity threshold, no empty-collection guard, no latency metrics | Cached embedder, metadata filters, score normalization, threshold filtering, empty-result handling | P1 | Phase 1, Phase 4, Phase 5 |
| Hybrid Retrieval & Reranking | None | **NOT IMPLEMENTED** | Not present in `app/` | Dense-only retrieval struggles on exact acronyms/keywords | Add BM25 sparse retrieval, RRF/weighted fusion, local cross-encoder reranker | P2 | Phase 6 |
| Query Intelligence & Context Eng. | `app/generation.py` (`classify_question`), `app/prompt.py` | **PARTIALLY IMPLEMENTED** | `classify_question` routes `CHAT` vs `DOCUMENT`; `build_prompt` formats `[Source i: ...]` | Router fails closed to `CHAT` if LLM output lacks `"DOCUMENT"`; no token budgeting; no lost-in-the-middle ordering; no query rewriting | Configurable query normalization/rewriting, context token budgeting, deduplication, provenance preservation | P2 | Phase 1, Phase 6 |
| LLM Generation | `app/generation.py` | **VERIFIED** | `tests.test_generation` & `ask_question` succeeded against `llama3.2:latest` | Hardcoded `OLLAMA_URL` and `MODEL_NAME`; no streaming, no retries, no token usage capture, no health check | Provider abstraction, Ollama streaming/retries/timeouts, token telemetry, model selection | P1 | Phase 1 |
| Citation & Reliability System | `app/prompt.py`, `app/streamlit_app.py` | **PARTIALLY IMPLEMENTED** | Abstention string check in `streamlit_app.py`; raw distance shown | No inline claim-level citations; no citation verification; treats abstention via exact string match only; no reliability heuristic | Claim/sentence-level citations, evidence verification, explicit heuristic reliability indicators | P2 | Phase 10, Phase 11 |
| Conversational RAG | None | **NOT IMPLEMENTED** | `ask_question()` is stateless single-turn | No session state, history, or follow-up resolution | Session management, conversation persistence, history-aware query reformulation | P3 | Phase 8, Phase 11 |
| Security & Guardrails | None | **NOT IMPLEMENTED** | No input/file validation; retrieved text injected raw into prompt | Vulnerable to prompt injection in docs, path traversal if upload added, unbounded file sizes | File/MIME/size validation, path sanitization, untrusted-data prompt framing, citation verification | P1 | Phase 1, Phase 2 |
| Evaluation & Experiments | None | **NOT IMPLEMENTED** | `tests/` are manual scripts, not evaluation suites | Zero retrieval/generation/citation metrics; `tests/test_retrieval.py` asks about RAG on SE lecture PDFs | Versioned eval dataset for indexed corpus, deterministic retrieval/citation metrics, experiment registry | P1 | Phase 1, Phase 6 |
| Observability & Tracing | None (`print()` statements only) | **NOT IMPLEMENTED** | Only `print()` calls in `embeddings.py` and `indexing.py` | No trace IDs, no stage latencies, no structured JSON logs, no metrics | Request correlation IDs, per-stage timing spans, structured JSON logging, redaction | P1 | Phase 1 |
| Backend API Layer | None | **NOT IMPLEMENTED** | No FastAPI app (`fastapi` not in `requirements.txt`) | Business logic coupled to Streamlit/direct Python imports | Versioned FastAPI `/api/v1/*` endpoints, Pydantic schemas, health/metrics endpoints | P2 | Phase 1 |
| Automated Testing & CI | `tests/*.py` | **BROKEN / INSUFFICIENT** | `tests/` contains 5 top-level script files (no `pytest`, no assertions, `test_indexing.py` wipes `chroma_db` on import!) | `pytest` not installed; running `pytest` would execute top-level scripts as side effects; no unit/mocked tests; no ruff/CI | Install `pytest` & `ruff`, convert to proper deterministic unit + integration tests, separate live-Ollama tests | P0 | Phase 1 |
| Streamlit UI & Learning Lab | `app/streamlit_app.py`, `run_app.py` | **VERIFIED** (prototype) | 499-line single-page app with pipeline progress UI | Single page only; no document management, no retrieval debugger, no eval/observability views, no interactive learning labs | Multi-page/tabbed Streamlit UI consuming backend services + 17 interactive RAG learning labs | P2 | Phase 1–19 |
| Deployment & Operations | None | **NOT IMPLEMENTED** | No `Dockerfile`, `docker-compose.yml`, or runbooks | Manual `.venv` + Ollama setup only | Dockerfile, Docker Compose, volumes, backup/restore, runbooks | P3 | Phase 19, Phase 20 |

---

## 3. Prioritized Implementation Plan

1. **Immediate (Phase 1 — Application Foundation + Minimal Observability & Test Harness):**
   - Resolve `.git` rebase state (confirm with user before running `git rebase --continue` or leave git history untouched if preferred).
   - Add `pyproject.toml` (ruff, pytest config), `pydantic-settings` centralized configuration (`app/core/config.py`), typed domain models (`app/core/models.py`), structured exceptions (`app/core/exceptions.py`), and structured JSON logging + request trace/stage timing (`app/core/observability.py`).
   - Fix the per-query embedding model reload bug via a cached/singleton `EmbeddingService`.
   - Establish a proper `pytest` unit test suite (deterministic, mocked Ollama/Chroma where needed) alongside live integration tests.
2. **Next (Phase 2 — Production Document Ingestion & Phase 5 Incremental Indexing):**
   - File/MIME/size validation, path traversal protection, SHA-256 content hashing, stable `doc_id`s, SQLite/JSON document registry for incremental ingestion (new/changed/deleted detection), parsing failure isolation, and DOCX/CSV/HTML loaders.
   - Idempotent upserts and document-level deletion in `VectorStore`.
3. **Early Evaluation Baseline (Phase 16 subset):**
   - Create a versioned evaluation dataset grounded in the actual `watch_folder/` corpus (`BCS506` modules) + unanswerable/adversarial cases.
   - Compute deterministic Retrieval (`Precision@K`, `Recall@K`, `MRR`, `HitRate@K`) and Operational (`p50`/`p95` latency) baselines before adding Hybrid Search / Reranking.
4. **Core Retrieval & Generation Upgrades (Phases 3, 6, 7, 9, 10, 11, 12, 13):**
   - Multiple chunking strategies -> Hybrid BM25 + Dense (RRF) -> Cross-encoder reranking -> Context token budgeting -> Streaming/retried Ollama generation -> Claim-level citation verification -> Heuristic reliability & abstention.
5. **API, Conversational RAG, Security, Full Eval/Experiments, Docker, & Interactive Learning Lab (Phases 14–25):**
   - FastAPI `/api/v1/*` service layer -> Conversational sessions -> Security hardening -> Full experiment tracking -> Docker Compose -> Multi-page Streamlit App + 17 Interactive RAG Learning Laboratories.
