"""Formal Enterprise Ontology Schema with entity types, relations, and alias resolution."""

from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal[
    "Concept",
    "Methodology",
    "System",
    "Component",
    "Metric",
    "Role",
    "Policy",
    "Document",
    "Artifact",
]

RelationType = Literal[
    "IMPLEMENTS",
    "DEPENDS_ON",
    "MEASURES",
    "GOVERNED_BY",
    "PART_OF",
    "PRODUCES",
    "USES",
    "RELATES_TO",
]


class OntologyTriple(BaseModel):
    """A schema-validated knowledge graph triple with chunk provenance."""

    subject: str
    subject_type: EntityType = "Concept"
    predicate: RelationType = "RELATES_TO"
    object: str
    object_type: EntityType = "Concept"
    source_key: str = ""
    doc_id: str = ""
    chunk_id: str = ""
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class OntologySchema(BaseModel):
    """Versioned domain ontology governing entity canonicalization and allowed relations."""

    version: str = "1.0.0"
    entity_types: tuple[str, ...] = (
        "Concept",
        "Methodology",
        "System",
        "Component",
        "Metric",
        "Role",
        "Policy",
        "Document",
        "Artifact",
    )
    relation_types: tuple[str, ...] = (
        "IMPLEMENTS",
        "DEPENDS_ON",
        "MEASURES",
        "GOVERNED_BY",
        "PART_OF",
        "PRODUCES",
        "USES",
        "RELATES_TO",
    )
    aliases: dict[str, str] = Field(
        default_factory=lambda: {
            "xp": "Extreme Programming",
            "extreme programming": "Extreme Programming",
            "fdd": "Feature Driven Development",
            "cots": "Commercial Off-The-Shelf",
            "loc": "Lines of Code",
            "rag": "Retrieval-Augmented Generation",
            "bm25": "Okapi BM25",
            "rrf": "Reciprocal Rank Fusion",
            "scrum": "Scrum",
            "agile": "Agile Development",
            "acs-dcv": "ACS-DCV",
            "safehome": "SafeHome",
        }
    )

    def canonicalize(self, name: str) -> str:
        """Resolve known aliases/acronyms to their canonical ontology entity name."""
        cleaned = " ".join(name.strip().split())
        if not cleaned:
            return ""
        return self.aliases.get(cleaned.lower(), cleaned)

    def validate_triple(self, triple: OntologyTriple) -> OntologyTriple:
        """Normalize subject/object names and verify types against the ontology schema."""
        if triple.subject_type not in self.entity_types:
            raise ValueError(f"Invalid subject_type: {triple.subject_type}")
        if triple.object_type not in self.entity_types:
            raise ValueError(f"Invalid object_type: {triple.object_type}")
        if triple.predicate not in self.relation_types:
            raise ValueError(f"Invalid predicate: {triple.predicate}")

        return triple.model_copy(
            update={
                "subject": self.canonicalize(triple.subject),
                "object": self.canonicalize(triple.object),
            }
        )


DEFAULT_ONTOLOGY = OntologySchema()
