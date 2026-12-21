"""Task 15 retrieval check: does query preparation help search? Retrieval only (no answers, no judge).

Configurations (each runs every golden question in English and German, plus eval/extra_questions.jsonl):

  evidence      today's evaluation setup (tasks 9-14): search only the report holding the evidence; German dense
                only (D11). A hint real users don't give; kept as the reference.
  bank          BEFORE: search all reports of the question's bank (D17); German dense only (D11). $0.
  bank_prep     AFTER: bank scope + saved rewrite (scripts/prepare_questions.py): BM25 searches with the
                rewritten question for every language; vector search + reranker keep the original question.
  bank_prep_dr  like bank_prep, but vector search + reranker also use the rewrite ("dense on rewrite").

The prep configurations read eval/prepared/prepared.jsonl and make no API call here.

    python experiments/query_prep/measure.py bank evidence
    python experiments/query_prep/measure.py bank_prep bank_prep_dr
    python experiments/query_prep/measure.py --summary

Output: out/<config>.jsonl (top-10 chunk ids, evidence hit@5/@10 per question); --summary prints the table.

Limit: evidence pages are recorded in one report. Searching both reports of a bank can find the same figure in the
other report's prior-year column, which counts as a miss here. Misses are checked by reading (RESULTS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import load_prepared  # noqa: E402
from finsight.generate import Answer  # noqa: E402
from finsight.golden import SCOPES, GoldenItem, evidence_hit, load_golden  # noqa: E402

OUT = Path(__file__).parent / "out"
PREPARED = ROOT / "eval" / "prepared" / "prepared.jsonl"
EXTRA = ROOT / "eval" / "extra_questions.jsonl"


@dataclass(frozen=True)
class Config:
    scope: str
    prep: bool = False
    dense_on_rewrite: bool = False


CONFIGS = {
    "evidence": Config("evidence"),
    "bank": Config("bank"),
    "bank_prep": Config("bank", prep=True),
    "bank_prep_dr": Config("bank", prep=True, dense_on_rewrite=True),
}


class RecordingAnswerer:
    """Stands in for Claude: keeps the chunks it is given, makes no API call."""
    name = model = "recording"

    def answer(self, question, hits):
        return Answer(question=question, text="", found=False, citations=[], hits=hits, model=self.model,
                      stop_reason=None)


def extra_items() -> list[tuple[GoldenItem, str, str]]:
    out = []
    if EXTRA.exists():
        for line in EXTRA.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                it = GoldenItem(r["id"], "year_test", r["question"] if r["lang"] == "en" else "", None, r["answer"],
                                r["key_facts"], r["evidence"], [], True, r.get("status"))
                out.append((it, r["lang"], r["question"]))
    return out


def all_jobs() -> list[tuple[GoldenItem, str, str]]:
    jobs = []
    for it in load_golden():
        jobs.append((it, "en", it.question_en))
        if it.question_de:
            jobs.append((it, "de", it.question_de))
    return jobs + extra_items()


def run_config(name: str) -> None:
    from finsight.graph import run
    from finsight.rag import RagPipeline

    cfg = CONFIGS[name]
    saved = load_prepared(PREPARED) if cfg.prep else {}
    rag = RagPipeline.open_default(answerer=RecordingAnswerer(), dense_on_rewrite=cfg.dense_on_rewrite)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{name}.jsonl"
    done = {(r["id"], r["lang"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    todo = [j for j in all_jobs() if (j[0].id, j[1]) not in done]
    t0 = time.perf_counter()
    with path.open("a", encoding="utf-8") as f:
        for n, (it, lang, q) in enumerate(todo, 1):
            prepared = saved.get(q) if cfg.prep else None
            if cfg.prep and prepared is None:
                sys.exit(f"no saved rewrite for {it.id} {lang}: run scripts/prepare_questions.py first")
            docs = SCOPES[cfg.scope](it)
            state = run(rag, q, doc_ids=docs, use_bm25=(lang == "en"), prepared=prepared)
            hits = state["hits"]
            pages = [h.ref for h in hits]
            row = {"id": it.id, "lang": lang, "type": it.type, "docs": docs,
                   "bm25_query": prepared.search_query if prepared else (q if lang == "en" else None),
                   "hit5": evidence_hit(it, pages[:5]), "hit10": evidence_hit(it, pages[:10]),
                   "chunks": [h.chunk_id for h in hits]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{name} {n}/{len(todo)} {it.id} {lang} hit10={row['hit10']}", flush=True)
    print(f"{name}: {len(todo)} questions in {time.perf_counter() - t0:.0f} s")


def summary() -> None:
    def group(r):
        if r["type"] == "year_test":
            return "year tests (Y)"
        if r["type"] == "cross_comparison":
            return "cross-bank"
        return "single-company"

    print("config | lang | group | n | hit@5 | hit@10")
    for f in sorted(OUT.glob("*.jsonl")):
        rows = [r for r in map(json.loads, f.read_text().splitlines()) if r["hit10"] is not None]
        buckets = defaultdict(list)
        for r in rows:
            buckets[(r["lang"], group(r))].append(r)
            buckets[(r["lang"], "all")].append(r)
        for (lang, g), rs in sorted(buckets.items()):
            h5 = sum(r["hit5"] for r in rs)
            h10 = sum(r["hit10"] for r in rs)
            print(f"{f.stem} | {lang} | {g} | {len(rs)} | {h5} ({h5 / len(rs):.2f}) | {h10} ({h10 / len(rs):.2f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*", help=f"any of {', '.join(CONFIGS)}")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if bad := [c for c in args.configs if c not in CONFIGS]:
        ap.error(f"unknown config(s) {bad}")
    for c in args.configs:
        run_config(c)
    if args.summary or not args.configs:
        summary()


if __name__ == "__main__":
    main()
