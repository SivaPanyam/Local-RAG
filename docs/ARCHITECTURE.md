# Architecture — RAG Learning Lab

## 1. Document Indexing Pipeline
1. **Scan & Validate (`app/ingestion.py`, `app/vision.py`):** `scan_and_load_documents()` walks `watch_folder/`, blocks path traversal, enforces extension/size/magic-byte rules across 14 formats (text, tables, Office, and `.png`/`.jpg`/`.jpeg`/`.webp` images captioned via `qwen2.5vl:3b`), computes SHA-256 hashes, and isolates per-file errors.
2. **Incremental Registry (`app/registry.py`):** `DocumentRegistry` (SQLite) classifies files as `new`, `changed`, `unchanged`, `duplicate`, `deleted`, or `failed`.
3. **Chunking (`app/chunking.py`):** `split_documents()` supports `fixed`, `recursive`, `sentence`, `token`, and `structure_aware` strategies with per-document `chunk_id` assignment.
4. **Batched Embedding & Tri-Index Storage (`app/embeddings.py`, `app/vector_store.py`, `app/sparse_index.py`, `app/ontology/`):** `get_cached_embedding_model()` caches `BAAI/bge-small-en-v1.5` (384-d) on CUDA/CPU; `process_documents()` streams batches (`index_batch_size=256`) into `ChromaVectorStore`, `FTS5SparseIndex` (`chroma_db/fts_index.sqlite`), and `OntologyGraphStore` (`chroma_db/ontology.sqlite`).

## 2. Query & Generation Pipeline
1. **Multi-Model Query Routing (`app/generation.py`, `app/rag_pipeline.py`):** `classify_question()` uses `gemma3:1b` (`router_model`) to route `CHAT` vs `DOCUMENT`.
2. **Query Intelligence (`app/query_intelligence.py`):** Optional `expand_query()` generates search paraphrases fused via RRF.
3. **Tri-Index Hybrid Retrieval (`app/retrieval.py`, `app/sparse_index.py`, `app/ontology/graph_store.py`):** Combines ChromaDB dense search, persistent SQLite FTS5 `bm25()`, and 1–2 hop `OntologyGraphStore` traversal via weighted RRF (`rrf_k=60`).
4. **Reranking (`app/reranking.py`):** `rerank_documents()` scores candidate pools (`pool=20`) using query-term overlap, exact phrase bonus, prior RRF score, and Jaccard duplicate suppression.
5. **Context Engineering (`app/context.py`):** `expand_neighbor_chunks()` fetches adjacent `chunk_id ± 1` chunks from ChromaDB, then `build_context()` enforces `context_max_tokens=3000`, applies `lost_in_middle` ordering, and assigns 1-based `citation_id`s.
6. **Prompt & Multi-Model Inference (`app/prompt.py`, `app/generation.py`, `app/vision.py`):** Wraps chunks in `<untrusted_context>` delimiters with 1-shot `[1]` citation rules; routes visual citations (`modality="image"`) to `qwen2.5vl:3b` and text synthesis to `llama3.2:latest`.
7. **Citation & Reliability (`app/citations.py`, `app/reliability.py`):** `verify_citations()` maps `[i]` markers to actual evidence and flags invalid IDs; `assess_reliability()` emits an explicitly labeled `heuristic` score.

## 3. Cross-Cutting Infrastructure
- **Configuration (`app/core/config.py`):** `pydantic-settings` (`RAG_*` env vars, `.env`).
- **Observability (`app/core/observability.py`):** `RequestTracer` (`request_id`, `trace_id`, per-stage `duration_ms`) + `JsonFormatter` with sensitive-key redaction.
- **Evaluation & Experiments (`app/evaluation.py`, `app/experiments.py`):** Deterministic retrieval & end-to-end abstention/citation evaluators + SQLite `ExperimentTracker`.
