"""Unit tests for document chunking."""

from types import SimpleNamespace

import pytest

from app.chunking import split_documents
from app.core.exceptions import ChunkingError


def test_split_documents_assigns_chunk_ids():
    docs = [
        SimpleNamespace(page_content="A" * 1000, metadata={"source": "doc1.txt"}),
        SimpleNamespace(page_content="B" * 500, metadata={"source": "doc2.txt"}),
    ]
    chunks = split_documents(docs, chunk_size=400, chunk_overlap=50)
    assert len(chunks) >= 4

    doc1_ids = [c.metadata["chunk_id"] for c in chunks if c.metadata["source"] == "doc1.txt"]
    doc2_ids = [c.metadata["chunk_id"] for c in chunks if c.metadata["source"] == "doc2.txt"]
    assert doc1_ids == list(range(len(doc1_ids)))
    assert doc2_ids == list(range(len(doc2_ids)))


def test_split_documents_invalid_overlap_raises():
    with pytest.raises(ChunkingError):
        split_documents([], chunk_size=100, chunk_overlap=100)
