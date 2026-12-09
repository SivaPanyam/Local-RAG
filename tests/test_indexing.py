"""Unit tests for the incremental indexing pipeline (isolated from production chroma_db)."""

from app.indexing import process_documents
from app.ontology.graph_store import OntologyGraphStore
from app.registry import DocumentRegistry
from app.sparse_index import FTS5SparseIndex


class _InMemoryVectorStore:
    def __init__(self) -> None:
        self.items: dict[str, dict] = {}

    def count(self) -> int:
        return len(self.items)

    def upsert_chunks(self, chunks, embeddings) -> None:
        for chunk, emb in zip(chunks, embeddings, strict=True):
            vid = f"{chunk.metadata['doc_id']}_v{chunk.metadata['version']}_chunk_{chunk.metadata['chunk_id']}"
            self.items[vid] = {"chunk": chunk, "embedding": emb, "source_key": chunk.metadata.get("source_key")}

    def delete_by_source(self, source_key: str) -> None:
        to_delete = [k for k, v in self.items.items() if v["source_key"] == source_key]
        for k in to_delete:
            del self.items[k]


def test_process_documents_empty_folder(tmp_path):
    reg = DocumentRegistry(tmp_path / "reg.sqlite")
    store = _InMemoryVectorStore()
    fts = FTS5SparseIndex(tmp_path / "fts.sqlite")
    kg = OntologyGraphStore(tmp_path / "kg.sqlite")
    result = process_documents(folder_path=tmp_path, registry=reg, vector_store=store, sparse_index=fts, graph_store=kg)
    assert result["documents"] == 0
    assert result["chunks"] == 0
    assert result["vectors"] == 0


def test_process_documents_incremental_lifecycle(monkeypatch, tmp_path):
    watch = tmp_path / "watch"
    watch.mkdir()
    reg = DocumentRegistry(tmp_path / "reg.sqlite")
    store = _InMemoryVectorStore()
    fts = FTS5SparseIndex(tmp_path / "fts.sqlite")
    kg = OntologyGraphStore(tmp_path / "kg.sqlite")

    monkeypatch.setattr("app.indexing.create_embedding_model", lambda: object())
    monkeypatch.setattr(
        "app.indexing.create_embeddings",
        lambda texts, model, progress_callback=None: [[0.1] * 384 for _ in texts],
    )

    (watch / "alpha.txt").write_text("Extreme Programming is an agile methodology.", encoding="utf-8")
    res1 = process_documents(folder_path=watch, registry=reg, vector_store=store, sparse_index=fts, graph_store=kg)
    assert res1["added_files"] == 1
    assert res1["total_vectors"] == 1
    assert res1["fts_vectors"] == 1

    # Re-running with no changes skips alpha.txt
    res2 = process_documents(folder_path=watch, registry=reg, vector_store=store, sparse_index=fts, graph_store=kg)
    assert res2["added_files"] == 0
    assert res2["skipped_files"] == 1
    assert res2["vectors"] == 0
    assert res2["total_vectors"] == 1

    # Updating alpha.txt replaces its vector
    (watch / "alpha.txt").write_text("Extreme Programming updated content.", encoding="utf-8")
    res3 = process_documents(folder_path=watch, registry=reg, vector_store=store, sparse_index=fts, graph_store=kg)
    assert res3["updated_files"] == 1
    assert res3["total_vectors"] == 1

    # Deleting alpha.txt removes its vector
    (watch / "alpha.txt").unlink()
    res4 = process_documents(folder_path=watch, registry=reg, vector_store=store, sparse_index=fts, graph_store=kg)
    assert res4["deleted_files"] == 1
    assert res4["total_vectors"] == 0
    assert res4["fts_vectors"] == 0
