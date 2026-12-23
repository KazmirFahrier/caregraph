"""Vector store abstraction.

`VectorStore` is the seam that lets CareGraph run offline (`InMemoryVectorStore`) or
against a managed service (`QdrantVectorStore`) without touching the pipeline. The
Qdrant adapter is import-guarded: it only requires `qdrant-client` when actually
instantiated, so the offline slice has zero heavy dependencies.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from caregraph.rag.embeddings import Embedder, cosine


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)
    # "trusted" = curated guideline / structured record; "untrusted" = ingested,
    # patient-authored, or retrieved prose. Untrusted text may be retrieved for
    # relevance but must never ground or be cited for a clinical claim (A3-H1).
    # Untrusted by default: a caller who forgets the label must not create a source.
    trust: str = "untrusted"


@dataclass
class ScoredDocument:
    document: Document
    score: float


@runtime_checkable
class VectorStore(Protocol):
    def add(self, documents: list[Document]) -> None: ...
    def search(self, query: str, top_k: int,
               trusted_only: bool = False) -> list[ScoredDocument]: ...


class InMemoryVectorStore:
    """Brute-force cosine search. Correct and dependency-free; not for scale."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._docs: list[Document] = []
        self._vectors: list[list[float]] = []

    def add(self, documents: list[Document]) -> None:
        for doc in documents:
            self._docs.append(doc)
            self._vectors.append(self._embedder.embed(doc.text))

    def search(self, query: str, top_k: int,
               trusted_only: bool = False) -> list[ScoredDocument]:
        q = self._embedder.embed(query)
        scored = [
            ScoredDocument(doc, cosine(q, vec))
            for doc, vec in zip(self._docs, self._vectors)
            if not trusted_only or doc.trust == "trusted"
        ]
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:top_k]


class QdrantVectorStore:
    """Managed-vector-DB adapter. Requires the `qdrant` extra (`qdrant-client`).

    Kept behind a lazy import so the offline path never pays for it. The public
    surface is identical to `InMemoryVectorStore`, so `ClinicalRAG` is agnostic.
    Selected via `make_vector_store` when CAREGRAPH_VECTOR_BACKEND=qdrant. CI runs it
    against the client's own in-memory mode (url=":memory:"), not a Qdrant server.
    """

    def __init__(self, embedder: Embedder, url: str, collection: str = "caregraph") -> None:
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:  # pragma: no cover - only without the qdrant extra
            raise RuntimeError(
                "QdrantVectorStore requires `pip install caregraph[qdrant]`") from exc
        self._embedder = embedder
        self._collection = collection
        self._models = models
        self._client = QdrantClient(location=url)  # a URL, or ":memory:"
        if not self._client.collection_exists(collection):
            self._client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=embedder.dim,
                                                   distance=models.Distance.COSINE),
            )

    def add(self, documents: list[Document]) -> None:
        points = [
            self._models.PointStruct(
                # The id comes from the document's name. A counter restarted at 0 with the
                # process and overwrote whatever was stored under the same numbers.
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, doc.doc_id)),
                vector=self._embedder.embed(doc.text),
                # Metadata first, so a metadata key called "trust" cannot replace the label.
                payload={**doc.metadata, "doc_id": doc.doc_id, "text": doc.text,
                         "trust": doc.trust},
            )
            for doc in documents
        ]
        self._client.upsert(self._collection, points=points)

    def search(self, query: str, top_k: int,
               trusted_only: bool = False) -> list[ScoredDocument]:
        only_trusted = self._models.Filter(must=[self._models.FieldCondition(
            key="trust", match=self._models.MatchValue(value="trusted"))])
        hits = self._client.query_points(
            self._collection, query=self._embedder.embed(query), limit=top_k,
            query_filter=only_trusted if trusted_only else None,
        ).points
        results: list[ScoredDocument] = []
        for h in hits:
            payload = h.payload or {}
            doc = Document(doc_id=payload.get("doc_id", ""), text=payload.get("text", ""),
                           metadata={k: v for k, v in payload.items()
                                     if k not in ("doc_id", "text", "trust")},
                           trust=payload.get("trust", "untrusted"))
            results.append(ScoredDocument(document=doc, score=float(h.score)))
        return results


def make_vector_store(embedder: Embedder, backend: str = "memory",
                      qdrant_url: str | None = None) -> VectorStore:
    """Factory honoring `Settings.vector_backend`. Defaults to the offline store."""
    if backend == "qdrant":
        if not qdrant_url:
            raise ValueError("qdrant backend selected but QDRANT_URL is unset")
        return QdrantVectorStore(embedder, url=qdrant_url)
    if backend == "memory":
        return InMemoryVectorStore(embedder)
    raise ValueError(f"unknown vector backend: {backend!r}")
