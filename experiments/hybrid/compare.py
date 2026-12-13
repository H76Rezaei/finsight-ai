"""Compare hybrid search options on the 10 benchmark questions, English and German (tracker task 8).

Single methods (top 50 each):
- BM25 (task 7, finsight.bm25)
- dense: bge-m3 dense vectors, exact cosine (same ranking as Qdrant in-process, task 6)
- sparse: bge-m3 sparse "lexical weights" (finsight.bge_m3)

Fused with RRF (finsight.hybrid.rrf_fuse, k = 60 unless stated), from the top 50 of each method:
- BM25 + dense
- sparse + dense
- BM25 + sparse + dense

German questions: BM25 gets the German question as asked (what the system would do today), and, as a stand-in
for the planned LLM rewrite (D9, task 15), the opus-mt-de-en translation from task 7 (experiments/bm25/out).
Dense and sparse always get the original question.

Scopes: corpus = all 8 reports; report = every method searches only the report(s) holding the evidence
(as a bank/year filter would), then fusion. Relevance: page-level, eval/evidence_pages.json.

  python experiments/hybrid/compare.py --variant s400_o0_tables_nolabel   (default; text + Docling table chunks, D10)
  python experiments/hybrid/compare.py --variant s400_o0                  (text chunks only, first run)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from finsight.benchmark import load_evidence, load_questions  # noqa: E402
from finsight.bge_m3 import BgeM3, SparseCache  # noqa: E402
from finsight.bm25 import BM25Index  # noqa: E402
from finsight.config import PROCESSED_DIR  # noqa: E402
from finsight.embed import MODELS, VectorCache  # noqa: E402
from finsight.hybrid import SparseIndex, rrf_fuse  # noqa: E402
from finsight.metrics import first_relevant_rank, hit_at_k, page_recall_at_k, precision_at_k  # noqa: E402
from finsight.retrieval import Hit  # noqa: E402

OUT = Path(__file__).parent / "out"
KS = (5, 10)
DEPTH = 50


def dense_search(qvec, matrix, meta, doc_of, k, doc_ids):
    s = matrix @ qvec
    idx = np.arange(len(meta)) if doc_ids is None else np.flatnonzero(np.isin(doc_of, doc_ids))
    top = idx[np.argsort(-s[idx], kind="stable")[:k]]
    return [Hit(**meta[i], score=float(s[i]), method="vector") for i in top]


def metrics(hits: list[Hit], ev: set) -> dict:
    pages = [h.ref for h in hits]
    return {**{f"hit@{k}": hit_at_k(pages, ev, k) for k in KS},
            **{f"recall@{k}": page_recall_at_k(pages, ev, k) for k in KS},
            **{f"precision@{k}": precision_at_k(pages, ev, k) for k in KS},
            "first_rank": first_relevant_rank(pages, ev),
            "top10": [h.chunk_id for h in hits[:10]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="s400_o0_tables_nolabel")
    variant = ap.parse_args().variant
    bm25 = BM25Index.load(PROCESSED_DIR / "bm25" / variant)
    meta = bm25.meta
    texts = [m["text"] for m in meta]
    doc_of = np.array([m["doc_id"] for m in meta])
    spec = MODELS["bge-m3"]
    dense_cache, sparse_cache = VectorCache(spec), SparseCache()
    matrix = dense_cache.matrix(texts)
    sparse_idx = SparseIndex.build(sparse_cache.get(texts), meta)
    model = BgeM3()

    evidence = load_evidence()
    en, de = load_questions("en"), load_questions("de")
    de_mt = json.loads((ROOT / "experiments/bm25/out/translations_opus-mt-de-en.json").read_text(encoding="utf-8"))
    qsets = {"en": (en, en), "de": (de, de), "de, BM25 on MT": (de, de_mt)}  # (dense/sparse text, BM25 text)

    timing = {"bm25": [], "encode": [], "dense": [], "sparse": [], "rrf": []}
    rows = []
    for qname, (orig, bm25_text) in qsets.items():
        dvecs, svecs = {}, {}
        for q, t in orig.items():
            t0 = time.perf_counter()
            d, s = model.encode([t])
            timing["encode"].append(time.perf_counter() - t0)
            dvecs[q], svecs[q] = d[0], s[0]
        for scope in ("corpus", "report"):
            per = {}
            for q in orig:
                docs = sorted({d for d, _ in evidence[q]}) if scope == "report" else None
                t0 = time.perf_counter()
                b = bm25.search(bm25_text[q], DEPTH, docs)
                t1 = time.perf_counter()
                dn = dense_search(dvecs[q], matrix, meta, doc_of, DEPTH, docs)
                t2 = time.perf_counter()
                sp = sparse_idx.search(svecs[q], DEPTH, docs)
                t3 = time.perf_counter()
                lists = {"bm25": b, "dense": dn, "sparse": sp}
                configs = {
                    "BM25": b, "dense": dn, "sparse": sp,
                    "RRF BM25+dense": rrf_fuse({"bm25": b, "dense": dn}, top=DEPTH),
                    "RRF sparse+dense": rrf_fuse({"sparse": sp, "dense": dn}, top=DEPTH),
                    "RRF BM25+sparse+dense": rrf_fuse(lists, top=DEPTH),
                    "RRF BM25+dense k=10": rrf_fuse({"bm25": b, "dense": dn}, k=10, top=DEPTH),
                }
                timing["rrf"].append(time.perf_counter() - t3)
                timing["bm25"].append(t1 - t0); timing["dense"].append(t2 - t1); timing["sparse"].append(t3 - t2)
                for name, hits in configs.items():
                    per.setdefault(name, {})[q] = metrics(hits, evidence[q])
            for name, qs in per.items():
                keys = [k for k in next(iter(qs.values())) if "@" in k]
                rows.append({"method": name, "questions": qname, "scope": scope,
                             "mean": {k: sum(r[k] for r in qs.values()) / len(qs) for k in keys},
                             "per_question": qs})

    OUT.mkdir(exist_ok=True)
    (OUT / f"results_{variant}.json").write_text(json.dumps({"rows": rows, "timing_ms": {
        k: round(1000 * float(np.median(v)), 2) for k, v in timing.items()}}, indent=1, ensure_ascii=False),
        encoding="utf-8")

    keys = list(rows[0]["mean"])
    print("median ms per query:", {k: round(1000 * float(np.median(v)), 2) for k, v in timing.items()})
    for qname in qsets:
        print(f"\n### Questions: {qname}\n")
        print("| Search in | Method | " + " | ".join(keys) + " |")
        print("|---" * (2 + len(keys)) + "|")
        for r in rows:
            if r["questions"] == qname:
                print(f"| {r['scope']} | {r['method']} | " + " | ".join(f"{r['mean'][k]:.2f}" for k in keys) + " |")
        for scope in ("corpus", "report"):
            cols = [r for r in rows if r["questions"] == qname and r["scope"] == scope]
            print(f"\nfirst relevant rank, {qname}, {scope} (— = not in top 50)\n")
            print("| Q | " + " | ".join(r["method"] for r in cols) + " |")
            print("|---" * (1 + len(cols)) + "|")
            for q in en:
                print(f"| {q} | " + " | ".join(str(r["per_question"][q]["first_rank"] or "—") for r in cols) + " |")


if __name__ == "__main__":
    main()
