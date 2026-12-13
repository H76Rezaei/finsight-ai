"""Qdrant vector store for chunk embeddings (tracker task 6; decision D6 in docs/decisions.md).

One collection per (model, chunk variant), e.g. ``s400_o0__qwen3-0.6b``. Each point holds the chunk vector
and a payload with doc_id, page, section, chunk_id and text, so a hit can be cited and highlighted.

Runs in-process from a folder (``QdrantClient(path=...)``), no server needed. Later (Docker, task 22) the
same code can talk to a Qdrant server by passing ``url=`` instead of ``path=``.
Note: the in-process mode searches exactly (brute force); a Qdrant server uses approximate HNSW search.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from finsight.chunks import Chunk
from finsight.config import PROJECT_ROOT
from finsight.retrieval import Hit

DEFAULT_PATH = PROJECT_ROOT / "qdrant_db"


def collection_name(variant: str, model_key: str) -> str:
    return f"{variant}__{model_key}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))  # stable id: rebuilding overwrites, never duplicates


def open_client(path: Path | str = DEFAULT_PATH, url: str | None = None) -> QdrantClient:
    return QdrantClient(url=url) if url else QdrantClient(path=str(path))


def build_collection(client: QdrantClient, name: str, chunks: list[Chunk], vectors: np.ndarray,
                     batch: int = 256) -> None:
    """(Re)create a collection with one point per chunk."""
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=models.VectorParams(size=vectors.shape[1],
                                                                       distance=models.Distance.COSINE))
    client.create_payload_index(name, "doc_id", models.PayloadSchemaType.KEYWORD) if not _local(client) else None
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        client.upsert(name, points=[
            models.PointStruct(id=point_id(c.chunk_id), vector=vectors[i + j].tolist(),
                               payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "page": c.page,
                                        "section": c.section, "text": c.text})
            for j, c in enumerate(part)])


def search(client: QdrantClient, name: str, query_vector: np.ndarray, k: int = 10,
           doc_ids: list[str] | None = None) -> list[models.ScoredPoint]:
    """Top-k chunks by cosine similarity, optionally only from the given reports."""
    flt = None
    if doc_ids:
        flt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))])
    return client.query_points(name, query=query_vector.tolist(), limit=k, query_filter=flt,
                               with_payload=True).points


def _local(client: QdrantClient) -> bool:
    return client._client.__class__.__name__ == "QdrantLocal"  # payload indexes only matter on a server


def search_hits(client: QdrantClient, name: str, query_vector: np.ndarray, k: int = 10,
                doc_ids: list[str] | None = None) -> list[Hit]:
    """Same as ``search`` but returns the shared ``Hit`` type (as BM25 does). ``doc_ids=[]`` returns nothing."""
    if doc_ids is not None and not doc_ids:
        return []
    return [Hit(chunk_id=p.payload["chunk_id"], doc_id=p.payload["doc_id"], page=p.payload["page"],
                section=p.payload["section"], text=p.payload["text"], score=float(p.score), method="vector")
            for p in search(client, name, query_vector, k, doc_ids)]
