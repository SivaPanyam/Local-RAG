"""Unit tests for Enterprise Ontology schema, Knowledge Graph store, and Tri-Index GraphRAG."""

import pytest

from app.ontology.extractor import extract_triples_deterministic, extract_triples_llm
from app.ontology.graph_store import OntologyGraphStore
from app.ontology.schema import DEFAULT_ONTOLOGY, OntologyTriple
from app.retrieval import retrieve_graph


def test_ontology_canonicalizes_aliases_and_validates_types():
    triple = OntologyTriple(
        subject="xp",
        subject_type="Methodology",
        predicate="USES",
        object="cots",
        object_type="Component",
    )
    validated = DEFAULT_ONTOLOGY.validate_triple(triple)
    assert validated.subject == "Extreme Programming"
    assert validated.object == "Commercial Off-The-Shelf"

    with pytest.raises(ValueError):
        DEFAULT_ONTOLOGY.validate_triple(
            OntologyTriple(subject="A", subject_type="InvalidType", predicate="USES", object="B")  # type: ignore[arg-type]
        )


def test_extract_triples_deterministic_and_llm():
    text = "Extreme Programming uses Pair Programming. XP is an agile methodology."
    triples = extract_triples_deterministic(text, source_key="m3.pdf", doc_id="d3", chunk_id="1")
    assert len(triples) >= 1
    assert any(t.subject == "Extreme Programming" and t.predicate == "USES" for t in triples)

    llm_triples = extract_triples_llm(
        text,
        source_key="m3.pdf",
        doc_id="d3",
        chunk_id="1",
        llm_fn=lambda p: '[{"subject": "XP", "subject_type": "Methodology", "predicate": "IMPLEMENTS", "object": "Agile", "object_type": "Methodology"}]',
    )
    assert len(llm_triples) == 1
    assert llm_triples[0].subject == "Extreme Programming"
    assert llm_triples[0].predicate == "IMPLEMENTS"


def test_ontology_graph_store_multihop_and_retrieve_graph(tmp_path):
    kg = OntologyGraphStore(tmp_path / "kg.sqlite")
    kg.upsert_triples(
        [
            OntologyTriple(
                subject="xp",
                subject_type="Methodology",
                predicate="USES",
                object="Continual Testing",
                object_type="Concept",
                source_key="m3.pdf",
                doc_id="d3",
                chunk_id="4",
            ),
            OntologyTriple(
                subject="Continual Testing",
                subject_type="Concept",
                predicate="MEASURES",
                object="Software Quality",
                object_type="Metric",
                source_key="m5.pdf",
                doc_id="d5",
                chunk_id="9",
            ),
        ]
    )

    stats = kg.get_stats()
    assert stats["entities"] == 3
    assert stats["triples"] == 2

    # 2-hop traversal from "Extreme Programming" reaches "Software Quality"
    edges = kg.neighbors("XP", max_hops=2)
    assert any(e["object"] == "Software Quality" for e in edges)

    class _FakeCol:
        def get(self, where=None, include=None):
            return {
                "documents": ["Extreme Programming uses continual testing to ensure software quality."],
                "metadatas": [{"doc_id": "d3", "chunk_id": "4", "source": "m3.pdf"}],
            }

    hits = retrieve_graph("How does XP work?", _FakeCol(), top_k=3, graph_store=kg)
    assert len(hits) >= 1
    assert hits[0]["graph_matched"] is True

    kg.delete_by_source("m3.pdf")
    assert kg.get_stats()["triples"] == 1
