"""Compare vector search (several embedding models) with BM25 on the 10 benchmark questions,
asked in English and in German, over the English reports (tracker task 6).

Search: exact cosine similarity over all chunk vectors (brute force with numpy; ~10k chunks is small).
The vector database (Chroma/FAISS) is a storage choice and does not change these rankings.
Relevance and metrics: same as experiments/chunking/compare.py (page-level, eval/evidence_pages.json).

Run from the repo root after scripts/embed_chunks.py for the models to compare:
  python experiments/vector_search/compare.py --variant s400_o0
Models whose vectors are not complete for the variant are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "chunking"))

from compare import load_evidence, load_questions, load_variant, tokenize  # noqa: E402
from finsight.embed import MODELS, VectorCache, encode_queries, load_model  # noqa: E402
from finsight.metrics import first_relevant_rank, hit_at_k, page_recall_at_k, precision_at_k  # noqa: E402

OUT = Path(__file__).parent / "out"
KS = (5, 10)


def score_rows(chunks, ranked_ids_per_q, questions, evidence, scoped):
    per_q = {}
    for q in questions:
        docs = {d for d, _ in evidence[q]}
        top = [i for i in ranked_ids_per_q[q] if not scoped or chunks[i].doc_id in docs][:50]
        pages = [(chunks[i].doc_id, chunks[i].page) for i in top]
        ev = evidence[q]
        per_q[q] = {
            **{f"hit@{k}": hit_at_k(pages, ev, k) for k in KS},
            **{f"recall@{k}": page_recall_at_k(pages, ev, k) for k in KS},
            **{f"precision@{k}": precision_at_k(pages, ev, k) for k in KS},
            "first_rank": first_relevant_rank(pages, ev),
            "top10": [f"{chunks[i].chunk_id} {chunks[i].text[:80]!r}" for i in top[:10]],
        }
    keys = [k for k in next(iter(per_q.values())) if "@" in k]
    return {"mean": {k: sum(r[k] for r in per_q.values()) / len(per_q) for k in keys}, "questions": per_q}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="s400_o0")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()

    evidence = load_evidence()
    langs = {"en": load_questions()}
    de = json.loads((ROOT / "eval" / "questions_de.json").read_text(encoding="utf-8"))
    langs["de"] = {q: t for q, t in de.items() if not q.startswith("_")}
    chunks = load_variant(args.variant)
    texts = [c.text for c in chunks]

    rankings = {}  # (method, lang) -> {q: [chunk index, ...] best first}
    timing = {}
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    for lang, qs in langs.items():
        rankings[("bm25", lang)] = {q: list(np.argsort(-bm25.get_scores(tokenize(t)), kind="stable"))
                                    for q, t in qs.items()}

    for name in args.models:
        spec = MODELS[name]
        cache = VectorCache(spec)
        if cache.missing(texts):
            print(f"skip {name}: {len(cache.missing(texts))} chunk vectors missing")
            continue
        matrix = cache.matrix(texts)
        model = load_model(spec)
        for lang, qs in langs.items():
            t0 = time.time()
            qv = encode_queries(model, spec, list(qs.values()))
            sims = qv @ matrix.T
            timing[(name, lang)] = (time.time() - t0) / len(qs)
            rankings[(name, lang)] = {q: list(np.argsort(-sims[j], kind="stable")) for j, q in enumerate(qs)}

    results = []
    for (method, lang), ranked in rankings.items():
        for scoped in (False, True):
            r = score_rows(chunks, ranked, langs[lang], evidence, scoped)
            results.append({"method": method, "lang": lang, "scope": "report" if scoped else "corpus",
                            "variant": args.variant, "query_s": timing.get((method, lang)), **r})
    OUT.mkdir(exist_ok=True)
    (OUT / f"results_{args.variant}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False),
                                                      encoding="utf-8")

    keys = list(results[0]["mean"])
    print(f"variant {args.variant}, {len(chunks)} chunks")
    print("| search in | method | lang | " + " | ".join(keys) + " |")
    for r in sorted(results, key=lambda r: (r["scope"], r["lang"], r["method"])):
        print(f"| {r['scope']} | {r['method']} | {r['lang']} | " + " | ".join(f"{r['mean'][k]:.2f}" for k in keys) + " |")
    print("\nfirst relevant rank per question, corpus scope (None = not in top 50):")
    cols = [r for r in results if r["scope"] == "corpus"]
    print("| q | " + " | ".join(f"{r['method']} {r['lang']}" for r in cols) + " |")
    for q in langs["en"]:
        print(f"| {q} | " + " | ".join(str(r["questions"][q]["first_rank"]) for r in cols) + " |")


if __name__ == "__main__":
    main()
