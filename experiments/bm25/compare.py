"""Evaluate the task-7 BM25 component on the 10 benchmark questions in English and German, and compare it
with the task-5 BM25 and with bge-m3 vector search (tracker task 7).

Rows:
- tokenizer steps, English questions: task-5 tokenizer, + numbers kept whole, + stemming, + FY/possessives
  (= finsight.bm25.tokenize). All use finsight.bm25 scoring, so only the tokenizer changes.
- BM25 (final) on German questions as asked, and on German questions machine-translated to English with
  Helsinki-NLP/opus-mt-de-en (local model, ~300 MB; translations saved in out/ and listed in RESULTS.md).
- bge-m3 (D8) on English and German questions, exact cosine search (identical to Qdrant, task 6),
  only if its chunk vectors are complete.

Relevance and metrics as in experiments/vector_search (page-level, eval/evidence_pages.json).
Scopes: corpus = all 8 reports; report = only the report(s) holding the evidence (as a bank/year filter would).

  python experiments/bm25/compare.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import finsight.bm25 as bm25mod  # noqa: E402
from finsight.benchmark import load_evidence, load_questions  # noqa: E402
from finsight.chunks import read_chunks  # noqa: E402
from finsight.config import PROCESSED_DIR  # noqa: E402
from finsight.metrics import first_relevant_rank, hit_at_k, page_recall_at_k, precision_at_k  # noqa: E402

OUT = Path(__file__).parent / "out"
KS = (5, 10)
MT_MODEL = "Helsinki-NLP/opus-mt-de-en"


def tok_task5(text):
    return [t for t in re.findall(r"\w+", text.lower()) if t not in bm25mod.STOP]


def tok_numbers(text):
    return [t for t in bm25mod._TOKEN.findall(text.lower()) if t not in bm25mod.STOP]


def tok_stem(text):
    return bm25mod._STEMMER.stemWords(tok_numbers(text))


TOKENIZERS = {"task-5 tokens": tok_task5, "+ numbers whole": tok_numbers, "+ stemming": tok_stem,
              "+ FY2024, possessives (final)": bm25mod.tokenize}


def translate(questions: dict[str, str]) -> dict[str, str]:
    path = OUT / "translations_opus-mt-de-en.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from transformers import MarianMTModel, MarianTokenizer
    tok, model = MarianTokenizer.from_pretrained(MT_MODEL), MarianMTModel.from_pretrained(MT_MODEL)
    out, t0 = {}, time.time()
    for q, text in questions.items():
        gen = model.generate(**tok([text], return_tensors="pt"), num_beams=4, max_new_tokens=128)
        out[q] = tok.decode(gen[0], skip_special_tokens=True)
    print(f"translated {len(out)} questions, {(time.time() - t0) / len(out):.2f} s each")
    OUT.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def score(ranked: dict[str, list[int]], chunks, evidence, scoped: bool) -> dict:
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
                    "top10": [chunks[i].chunk_id for i in top[:10]]}
    keys = [k for k in next(iter(per_q.values())) if "@" in k]
    return {"mean": {k: sum(r[k] for r in per_q.values()) / len(per_q) for k in keys}, "questions": per_q}


def main() -> None:
    chunks = [c for p in sorted((PROCESSED_DIR / "chunks" / "s400_o0").glob("*.jsonl")) for c in read_chunks(p)]
    evidence = load_evidence()
    en, de = load_questions("en"), load_questions("de")
    de_en = translate(de)

    rankings = {}  # (method, question set) -> {q: chunk indices best first}
    final = None
    for name, tok in TOKENIZERS.items():
        bm25mod.tokenize = tok  # build and query with this tokenizer only
        index = bm25mod.BM25Index.build(chunks)
        sets = {"en": en} if tok is not TOKENIZERS["+ FY2024, possessives (final)"] else {"en": en, "de": de, "de→en (MT)": de_en}
        for qname, qs in sets.items():
            rankings[(f"BM25 {name}", qname)] = {q: list(np.argsort(-index.scores(t), kind="stable")) for q, t in qs.items()}
        final = index
    t0 = time.time()
    for t in en.values():
        final.search(t)
    bm25_ms = (time.time() - t0) / len(en) * 1000

    from finsight.embed import MODELS, VectorCache, encode_queries, load_model
    spec = MODELS["bge-m3"]
    cache, texts = VectorCache(spec), [c.text for c in chunks]
    if cache.missing(texts):
        print(f"bge-m3 skipped: {len(cache.missing(texts))} chunk vectors missing")
    else:
        matrix, model = cache.matrix(texts), load_model(spec)
        for qname, qs in {"en": en, "de": de}.items():
            sims = encode_queries(model, spec, list(qs.values())) @ matrix.T
            rankings[("bge-m3", qname)] = {q: list(np.argsort(-sims[j], kind="stable")) for j, q in enumerate(qs)}

    results = [{"method": m, "questions_lang": lang, "scope": "report" if s else "corpus",
                **score(r, chunks, evidence, s)} for (m, lang), r in rankings.items() for s in (False, True)]
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    keys = list(results[0]["mean"])
    print(f"{len(chunks)} chunks; BM25 query time {bm25_ms:.1f} ms")
    print("| Search in | Method | Questions | " + " | ".join(keys) + " |")
    print("|---" * (3 + len(keys)) + "|")
    for r in sorted(results, key=lambda r: r["scope"]):
        print(f"| {r['scope']} | {r['method']} | {r['questions_lang']} | "
              + " | ".join(f"{r['mean'][k]:.2f}" for k in keys) + " |")
    for scope in ("corpus", "report"):
        cols = [r for r in results if r["scope"] == scope]
        print(f"\nfirst relevant rank, {scope} scope (— = not in top 50)")
        print("| Q | " + " | ".join(f"{r['method']} {r['questions_lang']}" for r in cols) + " |")
        for q in en:
            print(f"| {q} | " + " | ".join(str(r["questions"][q]["first_rank"] or "—") for r in cols) + " |")


if __name__ == "__main__":
    main()
