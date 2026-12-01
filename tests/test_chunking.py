"""Unit tests for multi-strategy document chunking engine."""

from types import SimpleNamespace

import pytest

from app.chunking import analyze_chunks, split_documents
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


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence", "token", "structure_aware"])
def test_all_chunking_strategies_produce_valid_chunks(strategy):
    text = (
        "# Section One\n"
        "Extreme Programming emphasizes continual testing. Pair programming improves code quality. "
        "Small releases deliver value quickly.\n\n"
        "## Section Two\n"
        "Scrum masters facilitate daily standups. Sprints last two to four weeks. "
        "Retrospectives help teams improve continuously."
    )
    docs = [SimpleNamespace(page_content=text, metadata={"source": "notes.md", "doc_id": "d1"})]
    chunks = split_documents(docs, chunk_size=120, chunk_overlap=20, strategy=strategy)

    assert len(chunks) >= 2
    assert all(c.metadata["chunking_strategy"] == strategy for c in chunks)
    stats = analyze_chunks(chunks)
    assert stats["chunk_count"] == len(chunks)
    assert stats["total_chars"] > 0


def test_structure_aware_preserves_section_heading():
    text = "# Introduction\nSoftware engineering is systematic.\n\n## Agile\nXP is agile."
    docs = [SimpleNamespace(page_content=text, metadata={"source": "mod.md", "doc_id": "d2"})]
    chunks = split_documents(docs, chunk_size=500, chunk_overlap=50, strategy="structure_aware")
    sections = [c.metadata.get("section") for c in chunks]
    assert "# Introduction" in sections
    assert "## Agile" in sections


def test_split_documents_invalid_overlap_raises():
    with pytest.raises(ChunkingError):
        split_documents([], chunk_size=100, chunk_overlap=100)
