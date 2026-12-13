import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from finsight.chunks import Chunk
from finsight.embed import ModelSpec, VectorCache
from finsight.vector_store import build_collection, open_client, search


def _chunk(doc, page, text):
    return Chunk(f"{doc}:p{page}:c0", doc, page, None, "text", text)


def test_search_returns_nearest_chunk_with_payload_and_respects_filter(tmp_path):
    chunks = [_chunk("db_2024", 1, "a"), _chunk("db_2024", 2, "b"), _chunk("cbk_2024", 3, "c")]
    vecs = np.eye(3, dtype=np.float32)
    client = open_client(tmp_path / "q")
    build_collection(client, "t", chunks, vecs)
    query = np.array([0.1, 0.2, 0.9], dtype=np.float32)

    hits = search(client, "t", query, k=2)
    assert [h.payload["chunk_id"] for h in hits] == ["cbk_2024:p3:c0", "db_2024:p2:c0"]
    assert hits[0].payload["page"] == 3 and hits[0].payload["text"] == "c"

    only_db = search(client, "t", query, k=2, doc_ids=["db_2024"])
    assert {h.payload["doc_id"] for h in only_db} == {"db_2024"}


def test_rebuilding_a_collection_does_not_duplicate_points(tmp_path):
    chunks = [_chunk("db_2024", 1, "a")]
    client = open_client(tmp_path / "q")
    build_collection(client, "t", chunks, np.ones((1, 4), dtype=np.float32))
    build_collection(client, "t", chunks, np.ones((1, 4), dtype=np.float32))
    assert client.count("t").count == 1


def test_vector_cache_resumes_and_dedupes(tmp_path):
    spec = ModelSpec("dummy/model")
    cache = VectorCache(spec, root=tmp_path)
    assert cache.missing(["x", "y", "x"]) == ["x", "y"]
    cache.add(["x"], np.ones((1, 2), dtype=np.float32))
    reopened = VectorCache(spec, root=tmp_path)  # as after a crash
    assert reopened.missing(["x", "y"]) == ["y"]
    assert reopened.matrix(["x"]).shape == (1, 2)
