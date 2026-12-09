"""Scalable batched incremental document indexing into ChromaDB and FTS5."""

from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .chunking import split_documents
from .core.config import get_settings
from .core.observability import RequestTracer, get_logger
from .embeddings import create_embedding_model, create_embeddings
from .ingestion import scan_and_load_documents
from .ontology.extractor import extract_triples_deterministic
from .ontology.graph_store import OntologyGraphStore
from .registry import DocumentRegistry
from .sparse_index import FTS5SparseIndex
from .vector_store import ChromaVectorStore, build_vector_ids, reset_vector_store

logger = get_logger("rag.indexing")


def process_documents(
    folder_path: str | Path | None = None,
    progress_callback: Callable[[str, int, int, str], None] | None = None,
    *,
    incremental: bool = True,
    force_rebuild: bool = False,
    registry: DocumentRegistry | None = None,
    vector_store: ChromaVectorStore | None = None,
    sparse_index: FTS5SparseIndex | None = None,
    graph_store: OntologyGraphStore | None = None,
) -> dict[str, Any]:
    """Scan, validate, chunk, embed, and batch-index documents incrementally."""
    settings = get_settings()
    tracer = RequestTracer(logger=logger)
    doc_registry = registry or DocumentRegistry()
    fts = sparse_index or FTS5SparseIndex()
    kg = graph_store or OntologyGraphStore()

    if force_rebuild:
        reset_vector_store()
        doc_registry.clear()
        fts.clear()
        kg.clear()

    store = vector_store or ChromaVectorStore()

    def update(stage: str, current: int, total: int, message: str) -> None:
        if progress_callback:
            progress_callback(stage, current, total, message)

    with tracer.stage("loading") as meta:
        update("loading", 0, 1, "Scanning and loading documents...")
        documents, reports = scan_and_load_documents(
            folder_path=folder_path,
            registry=doc_registry,
            incremental=incremental and not force_rebuild,
        )
        meta["documents"] = len(documents)
        meta["files_scanned"] = len(reports)
        update("loading", 1, 1, f"Loaded {len(documents)} document sections")

    added_files = sum(1 for r in reports if r.status == "new")
    updated_files = sum(1 for r in reports if r.status == "changed")
    skipped_files = sum(1 for r in reports if r.status in {"unchanged", "duplicate"})
    deleted_reports = [r for r in reports if r.status == "deleted"]
    failed_reports = [r for r in reports if r.status == "failed"]
    errors = [f"{r.source_key}: {r.error}" for r in failed_reports]

    for report in reports:
        if report.status in {"changed", "deleted"}:
            store.delete_by_source(report.source_key)
            fts.delete_by_source(report.source_key)
            kg.delete_by_source(report.source_key)
        if report.status == "deleted":
            doc_registry.mark_deleted(report.source_key)

    total_chunks = 0
    total_embeddings = 0

    if documents:
        with tracer.stage("chunking") as meta:
            update("chunking", 0, 1, "Creating chunks...")
            chunks = split_documents(documents)
            total_chunks = len(chunks)
            meta["chunks"] = total_chunks
            update("chunking", 1, 1, f"Created {total_chunks} chunks")

        model = create_embedding_model()
        batch_size = settings.index_batch_size

        with tracer.stage("embedding") as meta:
            for start in range(0, total_chunks, batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_embs = create_embeddings(
                    [c.page_content for c in batch_chunks],
                    model,
                )
                store.upsert_chunks(batch_chunks, batch_embs)
                fts.upsert_chunks(batch_chunks, build_vector_ids(batch_chunks))
                if settings.ontology_enabled:
                    batch_triples = []
                    for c in batch_chunks:
                        cmeta = getattr(c, "metadata", {}) or {}
                        batch_triples.extend(
                            extract_triples_deterministic(
                                c.page_content,
                                source_key=str(cmeta.get("source_key", "")),
                                doc_id=str(cmeta.get("doc_id", "")),
                                chunk_id=str(cmeta.get("chunk_id", "")),
                            )
                        )
                    kg.upsert_triples(batch_triples)
                total_embeddings += len(batch_embs)
                update(
                    "embedding",
                    total_embeddings,
                    total_chunks,
                    f"Embedded & stored {total_embeddings}/{total_chunks} chunks",
                )
            meta["embeddings"] = total_embeddings

        update("storing", 1, 1, f"Stored {store.count()} vectors")

        chunks_per_source: dict[str, int] = defaultdict(int)
        for chunk in chunks:
            sk = chunk.metadata.get("source_key")
            if sk:
                chunks_per_source[sk] += 1

        doc_size_map = {d.source_key: d.file_size_bytes for d in documents}
        for report in reports:
            if report.status in {"new", "changed"} and report.doc_id and report.content_hash:
                doc_registry.upsert_record(
                    source_key=report.source_key,
                    doc_id=report.doc_id,
                    content_hash=report.content_hash,
                    version=report.version or 1,
                    file_size_bytes=doc_size_map.get(report.source_key, 0),
                    chunk_count=chunks_per_source.get(report.source_key, 0),
                    status="active",
                )
    else:
        update("storing", 1, 1, "No new or changed documents to index")

    return {
        "documents": len(documents),
        "chunks": total_chunks,
        "vectors": total_embeddings,
        "total_vectors": store.count(),
        "fts_vectors": fts.count(),
        "ontology_stats": kg.get_stats(),
        "added_files": added_files,
        "updated_files": updated_files,
        "skipped_files": skipped_files,
        "deleted_files": len(deleted_reports),
        "failed_files": len(failed_reports),
        "errors": errors,
        "duration_ms": tracer.total_latency_ms,
    }
