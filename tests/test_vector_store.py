"""Unit tests for ChromaVectorStore incremental operations and health checks."""

from app.chunking import TextChunk
from app.vector_store import ChromaVectorStore


def test_chroma_vector_store_upsert_delete_and_health(tmp_path):
    store = ChromaVectorStore(db_path=str(tmp_path / "chroma"), collection_name="test_col")

    chunks = [
        TextChunk(
            page_content="XP uses pair programming.",
            metadata={"source": "a.txt", "source_key": "a.txt", "doc_id": "doc_a", "version": 1, "chunk_id": 0},
        ),
        TextChunk(
            page_content="Scrum uses sprints.",
            metadata={"source": "b.txt", "source_key": "b.txt", "doc_id": "doc_b", "version": 1, "chunk_id": 0},
        ),
    ]
    embeddings = [[0.1] * 384, [0.2] * 384]

    store.upsert_chunks(chunks, embeddings)
    assert store.count() == 2

    health = store.health_check()
    assert health["status"] == "ok"
    assert health["vector_count"] == 2
    assert health["compatible"] is True

    store.delete_by_source("a.txt")
    assert store.count() == 1
