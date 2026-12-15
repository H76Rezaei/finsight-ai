"""Compare rerankers on top of hybrid search, 10 benchmark questions in English and German (tracker task 10).

Candidates = the current retriever (D11): BM25 + bge-m3 dense fused with RRF k=60, top 50. German questions get
dense only (BM25 off for other-language questions until the LLM rewrite in task 15, D9/D11).

Each candidate list is reordered by
- bge-reranker-v2-m3 (BAAI cross-encoder)
- qwen3-reranker-0.6b (Qwen3 LLM yes/no judge, with a task instruction)
and each model is fed the chunk text either
- plain: the chunk text as indexed (no bank/year in it, D10 "nolabel"), or
- header: "Commerzbank annual report 2024, PDF page 47, section: ...\\n" + chunk text, so the model can see which
  report a chunk comes from (matters when the whole corpus is searched).
Rerank depth 50, plus 20 and 30 (= rerank only the top 20/30 hybrid candidates, keep the rest below) to see how
many candidates are worth the cost.

Scores are cached in out/scores_<model>.json (key: header|chunk_id|question) so a run can stop and resume.

  python experiments/rerank/compare.py --model bge          # score (resumable, --max-minutes)
  python experiments/rerank/compare.py --model qwen3
  python experiments/rerank/compare.py --report             # tables from cached scores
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
from finsight.bm25 import BM25Index  # noqa: E402
from finsight.config import PROCESSED_DIR  # noqa: E402
from finsight.embed import MODELS, VectorCache, encode_queries, load_model  # noqa: E402
from finsight.generate import source_title  # noqa: E402
from finsight.hybrid import rrf_fuse  # noqa: E402
from finsight.metrics import first_relevant_rank, hit_at_k, page_recall_at_k, precision_at_k  # noqa: E402
from finsight.retrieval import Hit  # noqa: E402

OUT = Path(__file__).parent / "out"
VARIANT = "s400_o0_tables_nolabel"
DEPTH = 50
KS = (1, 3, 5, 10)
RERANKERS = ("bge", "qwen3")
FORMATS = ("plain", "header")
DEPTHS = (20, 30, 50)


def dense_search(qvec, matrix, meta, doc_of, k, doc_ids):
    s = matrix @ qvec
    idx = np.arange(len(meta)) if doc_ids is None else np.flatnonzero(np.isin(doc_of, doc_ids))
    top = idx[np.argsort(-s[idx], kind="stable")[:k]]
    return [Hit(**meta[i], score=float(s[i]), method="vector") for i in top]


def candidates() -> dict:
    """(lang, scope, q) -> hybrid top-50 hits; cached in out/candidates.json."""
    path = OUT / "candidates.json"
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {tuple(k.split("|")): [Hit(**h) for h in v] for k, v in raw.items()}
    bm25 = BM25Index.load(PROCESSED_DIR / "bm25" / VARIANT)
    meta = bm25.meta
    doc_of = np.array([m["doc_id"] for m in meta])
    spec = MODELS["bge-m3"]
    matrix = VectorCache(spec).matrix([m["text"] for m in meta])
    model = load_model(spec)
    evidence = load_evidence()
    out = {}
    for lang in ("en", "de"):
        qs = load_questions(lang)
        for q, text in qs.items():
            qvec = encode_queries(model, spec, [text])[0]
            for scope in ("corpus", "report"):
                docs = sorted({d for d, _ in evidence[q]}) if scope == "report" else None
                lists = {"dense": dense_search(qvec, matrix, meta, doc_of, DEPTH, docs)}
                if lang == "en":
                    lists["bm25"] = bm25.search(text, DEPTH, docs)
                out[(lang, scope, q)] = rrf_fuse(lists, top=DEPTH)
    OUT.mkdir(exist_ok=True)
    path.write_text(json.dumps({"|".join(k): [h.__dict__ for h in v] for k, v in out.items()}, ensure_ascii=False),
                    encoding="utf-8")
    return out


def feed(h: Hit, fmt: str) -> str:
    return h.text if fmt == "plain" else f"{source_title(h)}\n{h.text}"


def score(model_name: str, max_minutes: float) -> None:
    from finsight.rerank import load_reranker

    cands = candidates()
    path = OUT / f"scores_{model_name}.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    questions = {lang: load_questions(lang) for lang in ("en", "de")}
    rr = load_reranker(model_name)
    t_start, timings = time.time(), []
    for fmt in FORMATS:
        for (lang, scope, q), hits in cands.items():
            text = questions[lang][q]
            todo = [h for h in hits if f"{fmt}|{h.chunk_id}|{text}" not in cache]
            if not todo:
                continue
            if (time.time() - t_start) / 60 > max_minutes:
                print("time limit reached, run again to continue")
                break
            t0 = time.perf_counter()
            s = rr.scores(text, [feed(h, fmt) for h in todo])
            timings.append((time.perf_counter() - t0) / len(todo))
            cache.update({f"{fmt}|{h.chunk_id}|{text}": v for h, v in zip(todo, s)})
            path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(fmt, lang, scope, q, f"{len(todo)} pairs, {timings[-1]:.2f} s/pair", flush=True)
    if timings:
        print(f"{model_name}: median {np.median(timings):.3f} s/pair over {len(timings)} lists")
    n = sum(len(v) for v in cands.values()) * len(FORMATS)
    print(f"cached {len(cache)} scores (needed ~{n} minus duplicates)")


def metrics(hits: list[Hit], ev: set) -> dict:
    pages = [h.ref for h in hits]
    return {**{f"hit@{k}": hit_at_k(pages, ev, k) for k in KS},
            **{f"recall@{k}": page_recall_at_k(pages, ev, k) for k in (5, 10)},
            "precision@5": precision_at_k(pages, ev, 5),
            "first_rank": first_relevant_rank(pages, ev)}


def report() -> None:
    cands = candidates()
    evidence = load_evidence()
    questions = {lang: load_questions(lang) for lang in ("en", "de")}
    scores = {m: json.loads((OUT / f"scores_{m}.json").read_text(encoding="utf-8"))
              for m in RERANKERS if (OUT / f"scores_{m}.json").exists()}
    rows = []
    for (lang, scope, q), hits in cands.items():
        text = questions[lang][q]
        configs = {"hybrid (no rerank)": hits}
        for m, cache in scores.items():
            for fmt in FORMATS:
                for d in DEPTHS:
                    head, tail = hits[:d], hits[d:]
                    if not all(f"{fmt}|{h.chunk_id}|{text}" in cache for h in head):
                        continue
                    head = sorted(head, key=lambda h: -cache[f"{fmt}|{h.chunk_id}|{text}"])
                    configs[f"{m} {fmt} d{d}"] = head + tail
        for name, ranked in configs.items():
            rows.append({"lang": lang, "scope": scope, "q": q, "config": name,
                         **metrics(ranked, evidence[q]), "top10": [h.chunk_id for h in ranked[:10]]})
    (OUT / "results.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")

    keys = [k for k in rows[0] if "@" in k]
    for lang in ("en", "de"):
        for scope in ("report", "corpus"):
            sel = [r for r in rows if r["lang"] == lang and r["scope"] == scope]
            names = list(dict.fromkeys(r["config"] for r in sel))
            print(f"\n### {lang.upper()}, search in {scope}\n")
            print("| Config | " + " | ".join(keys) + " |")
            print("|---" * (1 + len(keys)) + "|")
            for n in names:
                rs = [r for r in sel if r["config"] == n]
                print(f"| {n} | " + " | ".join(f"{np.mean([r[k] for r in rs]):.2f}" for k in keys) + " |")
            print(f"\nfirst relevant rank ({lang}, {scope}; — = not in top 50)\n")
            shown = [n for n in names if n == "hybrid (no rerank)" or n.endswith("d50")]
            print("| Q | " + " | ".join(shown) + " |")
            print("|---" * (1 + len(shown)) + "|")
            for q in questions["en"]:
                vals = [next(r["first_rank"] for r in sel if r["q"] == q and r["config"] == n) for n in shown]
                print(f"| {q} | " + " | ".join(str(v or "—") for v in vals) + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=RERANKERS)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=25)
    a = ap.parse_args()
    if a.model:
        score(a.model, a.max_minutes)
    if a.report or not a.model:
        report()


if __name__ == "__main__":
    main()
