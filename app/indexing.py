"""Incremental document indexing pipeline orchestration."""

from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .chunking import split_documents
from .core.observability import RequestTracer, get_logger
from .embeddings import create_embedding_model, create_embeddings
from .ingestion import scan_and_load_documents
from .registry import DocumentRegistry
from .vector_store import ChromaVectorStore, reset_vector_store

logger = get_logger("rag.indexing")


def process_documents(
    folder_path: str | Path | None = None,
    progress_callback: Callable[[str, int, int, str], None] | None = None,
    *,
    incremental: bool = True,
    force_rebuild: bool = False,
    registry: DocumentRegistry | None = None,
    vector_store: ChromaVectorStore | None = None,
) -> dict[str, Any]:
    """Scan, validate, chunk, embed, and incrementally index documents."""
    tracer = RequestTracer(logger=logger)
    doc_registry = registry or DocumentRegistry()

    if force_rebuild:
        reset_vector_store()
        doc_registry.clear()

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

    # Remove stale vectors for changed or deleted files
    for report in reports:
        if report.status in {"changed", "deleted"}:
            store.delete_by_source(report.source_key)
        if report.status == "deleted":
            doc_registry.mark_deleted(report.source_key)

    chunks = []
    embeddings: list[Any] = []

    if documents:
        with tracer.stage("chunking") as meta:
            update("chunking", 0, 1, "Creating chunks...")
            chunks = split_documents(documents)
            meta["chunks"] = len(chunks)
            update("chunking", 1, 1, f"Created {len(chunks)} chunks")

        with tracer.stage("embedding") as meta:
            model = create_embedding_model()

            def embedding_progress(current: int, total: int) -> None:
                update("embedding", current, total, f"Generating embeddings... {current}/{total}")

            embeddings = create_embeddings(
                [chunk.page_content for chunk in chunks],
                model,
                progress_callback=embedding_progress,
            )
            meta["embeddings"] = len(embeddings)

        with tracer.stage("storing") as meta:
            update("storing", 0, 1, "Storing vectors in ChromaDB...")
            store.upsert_chunks(chunks, embeddings)
            meta["vectors"] = store.count()
            update("storing", 1, 1, f"Stored {meta['vectors']} vectors")

        # Update registry for newly indexed / updated files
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
        "chunks": len(chunks),
        "vectors": len(embeddings),
        "total_vectors": store.count(),
        "added_files": added_files,
        "updated_files": updated_files,
        "skipped_files": skipped_files,
        "deleted_files": len(deleted_reports),
        "failed_files": len(failed_reports),
        "errors": errors,
        "duration_ms": tracer.total_latency_ms,
    }
