# Architecture — RAG Learning Lab

## 1. Document Indexing Pipeline
1. **Scan & Validate (`app/ingestion.py`):** `scan_and_load_documents()` walks `watch_folder/`, blocks path traversal, enforces extension/size/magic-byte rules, computes SHA-256 hashes, preserves Markdown tables across `.csv`/`.xlsx`/`.docx`/`.html`/`.json`, extracts `.pptx` slides, and isolates per-file parsing errors.
2. **Incremental Registry (`app/registry.py`):** `DocumentRegistry` (SQLite) classifies files as `new`, `changed`, `unchanged`, `duplicate`, `deleted`, or `failed`.
3. **Chunking (`app/chunking.py`):** `split_documents()` supports `fixed`, `recursive`, `sentence`, `token`, and `structure_aware` strategies with per-document `chunk_id` assignment.
4. **Batched Embedding & Dual-Index Storage (`app/embeddings.py`, `app/vector_store.py`, `app/sparse_index.py`):** `get_cached_embedding_model()` caches `BAAI/bge-small-en-v1.5` (384-d) on CUDA/CPU; `process_documents()` streams batches (`index_batch_size=256`) into `ChromaVectorStore` (`{doc_id}_v{version}_chunk_{chunk_id}`) and `FTS5SparseIndex` (`chroma_db/fts_index.sqlite`) for 1,000+ document scalability.

## 2. Query & Generation Pipeline
1. **Query Routing (`app/generation.py`):** `classify_question()` routes between `CHAT` and `DOCUMENT` (failing safe to `DOCUMENT` on ambiguous output).
2. **Query Intelligence (`app/query_intelligence.py`):** Optional `expand_query()` generates search paraphrases fused via RRF.
3. **Hybrid Retrieval (`app/retrieval.py`, `app/sparse_index.py`):** Combines ChromaDB dense cosine search and persistent SQLite FTS5 `bm25()` search via weighted Reciprocal Rank Fusion (`rrf_k=60`).
4. **Reranking (`app/reranking.py`):** `rerank_documents()` scores candidate pools (`pool=20`) using query-term overlap, exact phrase bonus, prior RRF score, and Jaccard duplicate suppression.
5. **Context Engineering (`app/context.py`):** `expand_neighbor_chunks()` fetches adjacent `chunk_id ± 1` chunks from ChromaDB, then `build_context()` enforces `context_max_tokens=3000`, applies `lost_in_middle` ordering, and assigns 1-based `citation_id`s.
6. **Prompt & Inference (`app/prompt.py`, `app/generation.py`):** Wraps chunks in `<untrusted_context>` delimiters with 1-shot `[1]` citation and abstention rules; supports synchronous and streaming Ollama inference.
7. **Citation & Reliability (`app/citations.py`, `app/reliability.py`):** `verify_citations()` maps `[i]` markers to actual evidence and flags invalid IDs; `assess_reliability()` emits an explicitly labeled `heuristic` score.

## 3. Cross-Cutting Infrastructure
- **Configuration (`app/core/config.py`):** `pydantic-settings` (`RAG_*` env vars, `.env`).
- **Observability (`app/core/observability.py`):** `RequestTracer` (`request_id`, `trace_id`, per-stage `duration_ms`) + `JsonFormatter` with sensitive-key redaction.
- **Evaluation & Experiments (`app/evaluation.py`, `app/experiments.py`):** Deterministic retrieval & end-to-end abstention/citation evaluators + SQLite `ExperimentTracker`.
