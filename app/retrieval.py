"""Dense, sparse (BM25), and hybrid (RRF) retrieval engine."""

import math
import re
from collections import Counter
from typing import Any, Literal

from .core.config import get_settings
from .core.exceptions import RetrievalError
from .embeddings import create_embedding_model, create_embeddings
from .ontology.graph_store import OntologyGraphStore
from .sparse_index import FTS5SparseIndex

RetrievalStrategy = Literal["dense", "sparse", "hybrid"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Okapi BM25 sparse keyword index over document chunks."""

    def __init__(
        self,
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = documents
        self.metadatas = metadatas or [{} for _ in documents]
        self.k1 = k1
        self.b = b
        self.n_docs = len(documents)

        self._doc_tokens: list[list[str]] = [tokenize(doc) for doc in documents]
        self._doc_freqs: list[Counter[str]] = [Counter(tokens) for tokens in self._doc_tokens]
        self._doc_lens: list[int] = [len(tokens) for tokens in self._doc_tokens]
        self._avgdl: float = (sum(self._doc_lens) / self.n_docs) if self.n_docs else 0.0

        df: Counter[str] = Counter()
        for freqs in self._doc_freqs:
            for term in freqs:
                df[term] += 1

        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Score all documents against query and return top-K matches."""
        if self.n_docs == 0 or top_k <= 0:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scored: list[tuple[int, float]] = []
        avgdl = self._avgdl or 1.0

        for idx in range(self.n_docs):
            score = 0.0
            freqs = self._doc_freqs[idx]
            dl = self._doc_lens[idx]
            norm = 1.0 - self.b + self.b * (dl / avgdl)

            for term in q_tokens:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)

            if score > 0.0:
                scored.append((idx, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            {
                "chunk": self.documents[idx],
                "metadata": self.metadatas[idx],
                "distance": round(1.0 / (1.0 + score), 6),
                "bm25_score": round(score, 6),
            }
            for idx, score in scored[:top_k]
        ]


def _result_key(item: dict[str, Any]) -> str:
    meta = item.get("metadata") or {}
    source = meta.get("source_key") or meta.get("source", "unknown")
    chunk_id = meta.get("chunk_id", "")
    prefix = item.get("chunk", "")[:60]
    return f"{source}::{chunk_id}::{prefix}"


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    sparse_results: list[dict[str, Any]],
    *,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Fuse dense and sparse ranked lists using weighted Reciprocal Rank Fusion."""
    fused: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(dense_results, start=1):
        key = _result_key(item)
        entry = fused.setdefault(
            key,
            {
                "chunk": item["chunk"],
                "metadata": dict(item.get("metadata") or {}),
                "distance": item.get("distance", 1.0),
                "rrf_score": 0.0,
            },
        )
        entry["rrf_score"] += dense_weight / (rrf_k + rank)
        entry["dense_rank"] = rank
        entry["distance"] = item.get("distance", entry["distance"])

    for rank, item in enumerate(sparse_results, start=1):
        key = _result_key(item)
        entry = fused.setdefault(
            key,
            {
                "chunk": item["chunk"],
                "metadata": dict(item.get("metadata") or {}),
                "distance": item.get("distance", 1.0),
                "rrf_score": 0.0,
            },
        )
        entry["rrf_score"] += sparse_weight / (rrf_k + rank)
        entry["sparse_rank"] = rank
        if "bm25_score" in item:
            entry["bm25_score"] = item["bm25_score"]

    ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
    for item in ranked:
        item["rrf_score"] = round(item["rrf_score"], 6)
    return ranked[:top_k]


def retrieve_dense(
    question: str,
    collection: Any,
    *,
    top_k: int = 3,
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-K semantically similar chunks using dense vector search."""
    total_vectors = collection.count()
    if total_vectors == 0:
        return []

    effective_k = min(top_k, total_vectors)
    model = create_embedding_model()
    query_embedding = create_embeddings([question], model)[0]

    kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": effective_k,
    }
    if where:
        kwargs["where"] = where

    results = collection.query(**kwargs)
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


def retrieve_sparse(
    question: str,
    collection: Any,
    *,
    top_k: int = 5,
    where: dict[str, Any] | None = None,
    fts_index: FTS5SparseIndex | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-K keyword-matching chunks via persistent SQLite FTS5 or fallback BM25."""
    if where is None:
        fts = fts_index or FTS5SparseIndex()
        if fts.count() > 0:
            return fts.search(question, top_k=top_k)

    if not hasattr(collection, "get"):
        return []

    kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
    if where:
        kwargs["where"] = where
    payload = collection.get(**kwargs)
    docs = payload.get("documents") or []
    metas = payload.get("metadatas") or []
    if not docs:
        return []

    index = BM25Index(docs, metas)
    return index.search(question, top_k=top_k)


def retrieve_graph(
    question: str,
    collection: Any,
    *,
    top_k: int = 5,
    graph_store: OntologyGraphStore | None = None,
) -> list[dict[str, Any]]:
    """Retrieve chunks linked via 1-2 hop ontology graph traversal."""
    if not hasattr(collection, "get"):
        return []
    kg = graph_store or OntologyGraphStore()
    matched_entities = kg.find_matching_entities(question)
    if not matched_entities:
        return []

    seen_refs: set[tuple[str, str]] = set()
    chunk_refs: list[tuple[str, str]] = []
    for ent in matched_entities[:3]:
        for edge in kg.neighbors(ent["canonical_name"], max_hops=2):
            did = str(edge.get("doc_id", ""))
            cid = str(edge.get("chunk_id", ""))
            if did and cid and (did, cid) not in seen_refs:
                seen_refs.add((did, cid))
                chunk_refs.append((did, cid))
            if len(chunk_refs) >= top_k:
                break
        if len(chunk_refs) >= top_k:
            break

    results: list[dict[str, Any]] = []
    for did, cid in chunk_refs[:top_k]:
        try:
            res = collection.get(
                where={"$and": [{"doc_id": did}, {"chunk_id": cid}]},
                include=["documents", "metadatas"],
            )
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            if docs:
                results.append(
                    {
                        "chunk": docs[0],
                        "metadata": metas[0] if metas else {"doc_id": did, "chunk_id": cid},
                        "distance": 0.35,
                        "graph_matched": True,
                    }
                )
        except Exception:
            continue
    return results


def retrieve_documents(
    question: str,
    collection: Any,
    top_k: int | None = None,
    *,
    strategy: RetrievalStrategy | None = None,
    where: dict[str, Any] | None = None,
    graph_store: OntologyGraphStore | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-K chunks using dense, sparse (FTS5/BM25), or Tri-Index hybrid (RRF)."""
    if not question or not question.strip():
        return []

    settings = get_settings()
    resolved_top_k = top_k if top_k is not None else settings.top_k
    resolved_strategy = strategy or settings.retrieval_strategy

    try:
        if collection.count() == 0:
            return []

        if resolved_strategy == "dense":
            return retrieve_dense(question, collection, top_k=resolved_top_k, where=where)

        if resolved_strategy == "sparse":
            return retrieve_sparse(question, collection, top_k=resolved_top_k, where=where)

        # Tri-Index Hybrid: Dense + Sparse (FTS5/BM25) + Ontology Graph -> RRF
        candidate_k = max(resolved_top_k * 3, 10)
        dense_results = retrieve_dense(question, collection, top_k=candidate_k, where=where)
        sparse_results = retrieve_sparse(question, collection, top_k=candidate_k, where=where)
        graph_results = (
            retrieve_graph(question, collection, top_k=candidate_k, graph_store=graph_store)
            if (where is None and settings.ontology_enabled)
            else []
        )

        if not sparse_results and not graph_results:
            return dense_results[:resolved_top_k]

        fused = reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            rrf_k=settings.rrf_k,
            dense_weight=settings.hybrid_dense_weight,
            sparse_weight=settings.hybrid_sparse_weight,
            top_k=candidate_k if graph_results else resolved_top_k,
        )
        if graph_results:
            fused = reciprocal_rank_fusion(
                fused,
                graph_results,
                rrf_k=settings.rrf_k,
                dense_weight=1.0,
                sparse_weight=settings.hybrid_graph_weight,
                top_k=resolved_top_k,
            )
        return fused
    except RetrievalError:
        raise
    except Exception as exc:
        raise RetrievalError(
            f"Retrieval failed: {exc}",
            details={"top_k": resolved_top_k, "strategy": resolved_strategy},
        ) from exc
