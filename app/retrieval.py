"""Dense semantic retrieval from the vector store."""

from typing import Any

from .core.config import get_settings
from .core.exceptions import RetrievalError
from .embeddings import create_embedding_model, create_embeddings


def retrieve_documents(
    question: str,
    collection: Any,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-K semantically similar chunks from ChromaDB."""
    if not question or not question.strip():
        return []

    settings = get_settings()
    resolved_top_k = top_k if top_k is not None else settings.top_k

    try:
        total_vectors = collection.count()
        if total_vectors == 0:
            return []

        effective_k = min(resolved_top_k, total_vectors)
        model = create_embedding_model()
        query_embedding = create_embeddings([question], model)[0]

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=effective_k,
        )
    except Exception as exc:
        raise RetrievalError(
            f"Retrieval failed: {exc}",
            details={"top_k": resolved_top_k},
        ) from exc

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    return [
        {
            "chunk": docs[i],
            "metadata": metas[i],
            "distance": dists[i],
        }
        for i in range(len(docs))
    ]
