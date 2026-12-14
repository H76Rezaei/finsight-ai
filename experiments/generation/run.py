"""Run the RAG pipeline (task 9) on the benchmark questions and save every answer.

  python experiments/generation/run.py                 # 10 English + 10 German questions
  python experiments/generation/run.py --lang en --q 1 4

Scope: each question searches only the report(s) that hold its evidence pages (the "report" scope of tasks 5-8),
standing in for the bank/year filter the task-15 rewrite step will extract. German questions run dense-only (D11).

Unanswerable questions (eval/unanswerable.json) run with the report filter given there; the expected result is
found=False.

Saved per run: out/answers_<lang>.json with the answer text, sources, tokens and seconds per question.
Printed: a rough citation check against eval/evidence_pages.json: a cited page counts as "on evidence" if it is one
of the question's evidence pages. Evidence pages are not a complete list of every page that supports an answer, so
an off-evidence citation is a page to read, not automatically a wrong citation. Answer correctness needs the
reference answers (task 11) and is not measured here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from finsight.benchmark import load_evidence, load_questions  # noqa: E402
from finsight.rag import RagPipeline  # noqa: E402
from finsight.retrieval import doc_ids_for  # noqa: E402

OUT = Path(__file__).parent / "out"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="+", default=["en", "de"])
    ap.add_argument("--q", nargs="+", help="question numbers (default: all)")
    args = ap.parse_args()
    evidence = load_evidence()
    rag = RagPipeline.open_default()
    OUT.mkdir(exist_ok=True)
    for lang in args.lang:
        jobs = [(q, text, sorted({d for d, _ in evidence[q]})) for q, text in load_questions(lang).items()]
        unans = json.loads((ROOT / "eval" / "unanswerable.json").read_text(encoding="utf-8"))
        jobs += [(q, u[lang], doc_ids_for(u["banks"])) for q, u in unans.items() if not q.startswith("_")]
        rows = []
        for q, text, docs in jobs:
            if args.q and q not in args.q:
                continue
            ans = rag.answer(text, doc_ids=docs, use_bm25=(lang == "en"))
            cited = {(c.doc_id, c.page) for c in ans.sources()}
            on = cited & evidence.get(q, set())
            rows.append({"q": q, "lang": lang, "question": text, "docs": docs,
                         "cited_pages": sorted(cited), "on_evidence": sorted(on), **ans.to_dict()})
            print(f"{lang} {q:>3}: found={ans.found!s:5} sources={len(cited)} on-evidence={len(on)} "
                  f"{ans.input_tokens}+{ans.output_tokens} tok {ans.seconds:.1f}s")
        path = OUT / f"answers_{lang}.json"
        old = {r["q"]: r for r in json.loads(path.read_text())} if path.exists() and args.q else {}
        old.update({r["q"]: r for r in rows})
        path.write_text(json.dumps(sorted(old.values(), key=lambda r: (r["q"].startswith("U"), int(r["q"].lstrip("U")))), indent=1, ensure_ascii=False))
        print(f"-> {path}")


if __name__ == "__main__":
    main()
