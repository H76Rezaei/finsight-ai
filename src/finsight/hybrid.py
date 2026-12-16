"""Hybrid search: fuse several ranked lists with Reciprocal Rank Fusion (tracker task 8).

Each search method (BM25, bge-m3 dense, bge-m3 sparse) returns its own top-N list of ``Hit``. Their scores are on
different scales (BM25 ~0-40, cosine ~0.3-0.8, sparse ~0-0.3), so they cannot be added directly. RRF ignores the
scores and uses only the rank:

    rrf(chunk) = sum over lists L that contain the chunk of  weight_L / (k + rank_L(chunk))

with rank starting at 1 and k = 60 (the value from the original RRF paper, Cormack et al. 2009). A chunk found by
two methods collects two shares, so agreement between methods pushes it up. A chunk that appears in several lists
appears once in the result (deduplicated by chunk_id).

Example, k = 60: a chunk at rank 1 in BM25 and rank 3 in dense gets 1/61 + 1/63 = 0.0323; a chunk at rank 1 in
dense only gets 1/61 = 0.0164.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
from scipy import sparse

from finsight.bm25 import BM25Index
from finsight.retrieval import Hit

RRF_K = 60


def rrf_fuse(rankings: dict[str, list[Hit]], k: int = RRF_K, weights: dict[str, float] | None = None,
             top: int = 10) -> list[Hit]:
    """Fuse ranked lists (name -> hits, best first) into one list of ``top`` hits, best first.

    Ties (same fused score) are broken by the best single rank, then by list order, so the result is stable.
    The returned hits have method="hybrid" and score = fused RRF score.
    """
    fused: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    first: dict[str, Hit] = {}
    for name, hits in rankings.items():
        w = 1.0 if weights is None else weights.get(name, 1.0)
        if w == 0:
            continue
        seen = set()
        for rank, h in enumerate(hits, 1):
            if h.chunk_id in seen:  # a list should not repeat a chunk; count it once if it does
                continue
            seen.add(h.chunk_id)
            fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + w / (k + rank)
            best_rank[h.chunk_id] = min(best_rank.get(h.chunk_id, rank), rank)
            first.setdefault(h.chunk_id, h)
    order = sorted(fused, key=lambda c: (-fused[c], best_rank[c]))
    return [replace(first[c], score=fused[c], method="hybrid") for c in order[:top]]


@dataclass
class SparseIndex:
    """bge-m3 sparse ("lexical weight") search: chunk x token matrix, query score = dot product.

    Built from the sparse vectors in ``finsight.bge_m3.SparseCache``; ``meta`` holds the same fields as
    BM25's (chunk_id, doc_id, page, section, text), one per matrix row.
    """

    matrix: sparse.csr_matrix
    meta: list[dict]

    def __post_init__(self):
        self._doc_of = np.array([m["doc_id"] for m in self.meta])

    @classmethod
    def build(cls, vectors: list[dict[int, float]], meta: list[dict], vocab_size: int = 250_002) -> "SparseIndex":
        rows, cols, vals = [], [], []
        for i, v in enumerate(vectors):
            rows.extend([i] * len(v))
            cols.extend(v.keys())
            vals.extend(v.values())
        m = sparse.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(vectors), vocab_size))
        return cls(m, meta)

    def scores(self, query: dict[int, float]) -> np.ndarray:
        if not query:
            return np.zeros(self.matrix.shape[0], np.float32)
        ids = np.fromiter(query.keys(), dtype=np.int64)
        w = np.fromiter(query.values(), dtype=np.float32)
        return np.asarray(self.matrix[:, ids] @ w).ravel()

    def search(self, query: dict[int, float], k: int = 10, doc_ids: list[str] | None = None) -> list[Hit]:
        s = self.scores(query)
        mask = s > 0
        if doc_ids is not None:
            mask &= np.isin(self._doc_of, doc_ids)
        idx = np.flatnonzero(mask)
        top = idx[np.argsort(-s[idx], kind="stable")[:k]]
        return [Hit(**self.meta[i], score=float(s[i]), method="sparse") for i in top]


DenseSearch = Callable[[str, int, "list[str] | None"], list[Hit]]


class HybridSearcher:
    """BM25 + dense vector search fused with RRF: the retriever the RAG pipeline uses (task 8 decision, D11).

    ``bm25_query`` lets a caller give BM25 a different text than the vector search, e.g. the question rewritten
    into the reports' language (D9, task 15). ``use_bm25=False`` returns dense results only, for a question whose
    language differs from the reports' when no rewrite is available (German BM25 adds noise; see
    experiments/hybrid/RESULTS.md).
    """

    def __init__(self, bm25: BM25Index, dense: DenseSearch, depth: int = 50, k: int = RRF_K):
        self.bm25, self.dense, self.depth, self.k = bm25, dense, depth, k

    def search(self, question: str, k: int = 10, doc_ids: list[str] | None = None,
               bm25_query: str | None = None, use_bm25: bool = True) -> list[Hit]:
        if doc_ids is not None and not doc_ids:
            return []
        lists = {"dense": self.dense(question, self.depth, doc_ids)}
        if use_bm25:
            lists["bm25"] = self.bm25.search(bm25_query or question, self.depth, doc_ids)
        return rrf_fuse(lists, k=self.k, top=k)


def open_default(variant: str = "s400_o0_tables_nolabel", embed: str = "bge-m3") -> HybridSearcher:
    """Load the BM25 index, the Qdrant collection and the embedding model (default bge-m3, D8) as built by
    scripts/build_bm25.py and scripts/build_index.py <embed>."""
    from finsight.config import PROCESSED_DIR
    from finsight.embed import MODELS, encode_queries, load_model
    from finsight.vector_store import collection_name, open_client, search_hits

    spec = MODELS[embed]
    model, client, name = load_model(spec), open_client(), collection_name(variant, embed)

    def dense(question: str, depth: int, doc_ids: list[str] | None) -> list[Hit]:
        return search_hits(client, name, encode_queries(model, spec, [question])[0], depth, doc_ids)

    return HybridSearcher(BM25Index.load(PROCESSED_DIR / "bm25" / variant), dense)
