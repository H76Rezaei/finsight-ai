"""Retrieval before/after adding Docling table chunks (D10), on the 10 benchmark questions.

Chunk sets (scripts/build_chunks.py):
  s400_o0                 text chunks only (D8, before)
  s400_o0_tables          text chunks + table chunks ("keep both", default)
  s400_o0_tables_replace  table chunks; PyMuPDF lines inside table boxes removed from text chunks
  s400_o0_tables_nolabel  keep both, without the report/page line in table chunk text

Methods: BM25 (finsight.bm25, task 7) on English, German, and German machine-translated questions
(translations from experiments/bm25/out); bge-m3 (D8) on English and German if all chunk vectors are cached.
Relevance, metrics and scopes as in experiments/bm25 (page-level, eval/evidence_pages.json).

  python experiments/tables_in_chunks/compare.py [--bge-m3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from finsight.benchmark import load_evidence, load_questions  # noqa: E402
from finsight.bm25 import BM25Index  # noqa: E402
from finsight.chunks import read_chunks  # noqa: E402
from finsight.config import PROCESSED_DIR  # noqa: E402
from finsight.metrics import first_relevant_rank, hit_at_k, page_recall_at_k, precision_at_k  # noqa: E402

OUT = Path(__file__).parent / "out"
VARIANTS = ("s400_o0", "s400_o0_tables", "s400_o0_tables_replace", "s400_o0_tables_nolabel")
KS = (5, 10)


def score(ranked, chunks, evidence, scoped: bool) -> dict:
    per_q = {}
    for q, order in ranked.items():
        docs = {d for d, _ in evidence[q]}
        top = [i for i in order if not scoped or chunks[i].doc_id in docs][:50]
        pages = [(chunks[i].doc_id, chunks[i].page) for i in top]
        ev = evidence[q]
        per_q[q] = {**{f"hit@{k}": hit_at_k(pages, ev, k) for k in KS},
                    **{f"recall@{k}": page_recall_at_k(pages, ev, k) for k in KS},
                    **{f"precision@{k}": precision_at_k(pages, ev, k) for k in KS},
                    "first_rank": first_relevant_rank(pages, ev),
                    "top10": [f"{chunks[i].chunk_id} ({chunks[i].kind})" for i in top[:10]]}
    keys = [k for k in next(iter(per_q.values())) if "@" in k]
    return {"mean": {k: sum(r[k] for r in per_q.values()) / len(per_q) for k in keys}, "questions": per_q}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bge-m3", action="store_true", help="also bge-m3 (embeds missing chunk vectors first)")
    args = ap.parse_args()
    evidence = load_evidence()
    qsets = {"en": load_questions("en"), "de": load_questions("de")}
    mt = ROOT / "experiments" / "bm25" / "out" / "translations_opus-mt-de-en.json"
    qsets["de→en (MT)"] = json.loads(mt.read_text(encoding="utf-8"))

    results = []
    for variant in VARIANTS:
        chunks = [c for p in sorted((PROCESSED_DIR / "chunks" / variant).glob("*.jsonl")) for c in read_chunks(p)]
        index = BM25Index.build(chunks)
        rankings = {("BM25", lang): {q: list(np.argsort(-index.scores(t), kind="stable")) for q, t in qs.items()}
                    for lang, qs in qsets.items()}
        if args.bge_m3:
            from finsight.embed import MODELS, VectorCache, encode_queries, fill_cache, load_model
            spec = MODELS["bge-m3"]
            cache, texts = VectorCache(spec), [c.text for c in chunks]
            model = load_model(spec)
            fill_cache(model, cache, texts)
            matrix = cache.matrix(texts)
            for lang in ("en", "de"):
                qs = qsets[lang]
                sims = encode_queries(model, spec, list(qs.values())) @ matrix.T
                rankings[("bge-m3", lang)] = {q: list(np.argsort(-sims[j], kind="stable")) for j, q in enumerate(qs)}
        for (method, lang), r in rankings.items():
            for scoped in (False, True):
                results.append({"chunks": variant, "n_chunks": len(chunks), "method": method, "questions_lang": lang,
                                "scope": "report" if scoped else "corpus", **score(r, chunks, evidence, scoped)})

    OUT.mkdir(exist_ok=True)
    name = "results_bge_m3.json" if args.bge_m3 else "results_bm25.json"
    (OUT / name).write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    keys = list(results[0]["mean"])
    print("| Search in | Method | Questions | Chunks | " + " | ".join(keys) + " |")
    print("|---" * (4 + len(keys)) + "|")
    for r in sorted(results, key=lambda r: (r["scope"], r["method"], r["questions_lang"])):
        print(f"| {r['scope']} | {r['method']} | {r['questions_lang']} | {r['chunks']} | "
              + " | ".join(f"{r['mean'][k]:.2f}" for k in keys) + " |")
    for scope in ("corpus", "report"):
        cols = [r for r in results if r["scope"] == scope and r["questions_lang"] == "en"]
        print(f"\nfirst relevant rank, English, {scope} scope (— = not in top 50)")
        print("| Q | " + " | ".join(f"{r['method']} {r['chunks']}" for r in cols) + " |")
        for q in qsets["en"]:
            print(f"| {q} | " + " | ".join(str(r["questions"][q]["first_rank"] or "—") for r in cols) + " |")


if __name__ == "__main__":
    main()
