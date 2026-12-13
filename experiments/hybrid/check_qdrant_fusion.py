"""Check that Qdrant's built-in RRF (dense + sparse named vectors, prefetch + fusion) ranks the same chunks as our
own ``rrf_fuse`` (tracker task 8).

Qdrant's RRF formula is 1 / (rank + k - 1) with rank from 1, so Qdrant k = 61 equals our k = 60.
Builds a throw-away in-memory collection with both bge-m3 vectors for all chunks.

  python experiments/hybrid/check_qdrant_fusion.py [chunk variant, default s400_o0_tables_nolabel]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qdrant_client import QdrantClient, models  # noqa: E402

from finsight.benchmark import load_questions  # noqa: E402
from finsight.bge_m3 import BgeM3, SparseCache  # noqa: E402
from finsight.bm25 import BM25Index  # noqa: E402
from finsight.config import PROCESSED_DIR  # noqa: E402
from finsight.embed import MODELS, VectorCache  # noqa: E402
from finsight.hybrid import SparseIndex, rrf_fuse  # noqa: E402
from finsight.retrieval import Hit  # noqa: E402

DEPTH = 50


def main() -> None:
    meta = BM25Index.load(PROCESSED_DIR / "bm25" / (sys.argv[1] if len(sys.argv) > 1 else "s400_o0_tables_nolabel")).meta
    texts = [m["text"] for m in meta]
    dense = VectorCache(MODELS["bge-m3"]).matrix(texts)
    sparse_vecs = SparseCache().get(texts)
    sidx = SparseIndex.build(sparse_vecs, meta)

    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config={"dense": models.VectorParams(size=dense.shape[1],
                                                                               distance=models.Distance.COSINE)},
                             sparse_vectors_config={"sparse": models.SparseVectorParams()})
    for i in range(0, len(meta), 512):
        client.upsert("t", points=[models.PointStruct(
            id=j, payload={"chunk_id": meta[j]["chunk_id"]},
            vector={"dense": dense[j].tolist(),
                    "sparse": models.SparseVector(indices=list(sparse_vecs[j]), values=list(sparse_vecs[j].values()))})
            for j in range(i, min(i + 512, len(meta)))])

    model = BgeM3()
    same, n = 0, 0
    for lang in ("en", "de"):
        for q, text in load_questions(lang).items():
            d, s = model.encode([text])
            res = client.query_points("t", prefetch=[
                models.Prefetch(query=d[0].tolist(), using="dense", limit=DEPTH),
                models.Prefetch(query=models.SparseVector(indices=list(s[0]), values=list(s[0].values())),
                                using="sparse", limit=DEPTH)],
                query=models.RrfQuery(rrf=models.Rrf(k=61)), limit=10, with_payload=True).points
            qd = [p.payload["chunk_id"] for p in res]
            sims = dense @ d[0]
            dn = [Hit(**meta[i], score=float(sims[i]), method="vector") for i in (-sims).argsort(kind="stable")[:DEPTH]]
            ours = [h.chunk_id for h in rrf_fuse({"dense": dn, "sparse": sidx.search(s[0], DEPTH)}, top=10)]
            n += 1
            same += qd == ours
            if qd != ours:
                print(lang, q, "differs:", len(set(qd) & set(ours)), "of 10 shared")
    print(f"identical top 10 for {same} of {n} questions")


if __name__ == "__main__":
    main()
