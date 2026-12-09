"""Centralized application configuration using pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Storage & paths
    watch_folder: Path = Path("./watch_folder")
    db_path: Path = Path("./chroma_db")
    registry_path: Path = Path("./chroma_db/document_registry.sqlite")
    fts_db_path: Path = Path("./chroma_db/fts_index.sqlite")
    ontology_db_path: Path = Path("./chroma_db/ontology.sqlite")
    media_dir: Path = Path("./chroma_db/media")
    conversations_db_path: Path = Path("./chroma_db/conversations.sqlite")
    experiments_db_path: Path = Path("./chroma_db/experiments.sqlite")
    collection_name: str = "rag_documents"
    max_history_turns: int = Field(default=6, ge=1, le=50)

    # Ingestion & scaling limits
    max_file_size_mb: int = Field(default=100, ge=1, le=1000)
    index_batch_size: int = Field(default=256, ge=16, le=2048)
    multimodal_enabled: bool = True
    ontology_enabled: bool = True
    supported_extensions: tuple[str, ...] = (
        ".pdf",
        ".txt",
        ".md",
        ".csv",
        ".html",
        ".htm",
        ".docx",
        ".xlsx",
        ".pptx",
        ".json",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    )

    # Chunking
    chunk_size: int = Field(default=800, ge=50, le=10000)
    chunk_overlap: int = Field(default=150, ge=0, le=5000)
    chunking_strategy: Literal["fixed", "recursive", "sentence", "token", "structure_aware"] = "recursive"

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, ge=1)

    # Retrieval & Reranking & Context
    top_k: int = Field(default=5, ge=1, le=50)
    retrieval_strategy: Literal["dense", "sparse", "hybrid"] = "hybrid"
    rrf_k: int = Field(default=60, ge=1, le=500)
    hybrid_dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    hybrid_sparse_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    hybrid_graph_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    rerank_enabled: bool = True
    rerank_candidate_pool: int = Field(default=20, ge=1, le=100)
    query_expansion_enabled: bool = False
    neighbor_expansion_enabled: bool = True
    context_max_tokens: int = Field(default=3000, ge=100, le=16000)
    context_ordering: Literal["relevance", "lost_in_middle"] = "lost_in_middle"

    # Multi-Model Ollama Routing
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2:latest"
    router_model: str = "gemma3:1b"
    vision_model: str = "qwen2.5vl:3b"
    extractor_model: str = "qwen2.5:3b"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=120, ge=5, le=600)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 800)
        if v >= chunk_size:
            raise ValueError(f"chunk_overlap ({v}) must be smaller than chunk_size ({chunk_size})")
        return v

    @property
    def ollama_generate_url(self) -> str:
        return f"{self.ollama_base_url.rstrip('/')}/api/generate"

    @property
    def ollama_tags_url(self) -> str:
        return f"{self.ollama_base_url.rstrip('/')}/api/tags"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
