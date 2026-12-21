"""Rewrite the golden-set questions once with Claude and save the result (tracker task 15, D17).

  python scripts/prepare_questions.py                       # all golden questions, English + German
  python scripts/prepare_questions.py --budget 1.00         # stop before spending more than $1 (default)

Writes eval/prepared/prepared.jsonl: one line per question with question_language, search_query (the question in
the reports' language), data_years, tokens and seconds. Resumable: questions already in the file are skipped.
Experiments and scripts/evaluate.py --prepared read this file, so the rewrites are paid for once (~$0.002 each,
~$0.25 for the 110 golden questions) and every comparison uses the same rewrites.

Needs only the repository and FINSIGHT_ANTHROPIC_API_KEY (no indexes, no PDFs), so it can run on any machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.golden import load_golden  # noqa: E402
from finsight.query_prep import ClaudeQueryPreparer, cost_usd  # noqa: E402

OUT = ROOT / "eval" / "prepared" / "prepared.jsonl"


def questions(extra: Path | None) -> list[tuple[str, str, str]]:
    """(id, lang, question) for every golden question, plus extra test questions (JSONL with id, lang, question)."""
    out = []
    for it in load_golden():
        out.append((it.id, "en", it.question_en))
        if it.question_de:
            out.append((it.id, "de", it.question_de))
    if extra and extra.exists():
        for line in extra.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out.append((r["id"], r["lang"], r["question"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--extra", type=Path, default=ROOT / "eval" / "extra_questions.jsonl",
                    help="extra test questions (JSONL: id, lang, question)")
    ap.add_argument("--budget", type=float, default=1.00, help="USD cap for this file (all runs together)")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()] if args.out.exists() else []
    done = {r["question"] for r in rows}
    spent = sum(r["usd"] for r in rows)
    todo = [q for q in questions(args.extra) if q[2] not in done]
    print(f"{len(done)} done, {len(todo)} to do, ${spent:.4f} spent so far (cap ${args.budget:.2f})")
    prep = ClaudeQueryPreparer()
    with args.out.open("a", encoding="utf-8") as f:
        for n, (qid, lang, q) in enumerate(todo, 1):
            if spent + 0.01 >= args.budget:
                sys.exit(f"stopping: ${spent:.4f} spent, within $0.01 of the ${args.budget:.2f} cap")
            p = prep.prepare(q)
            usd = cost_usd(p)
            spent += usd
            f.write(json.dumps({"id": qid, "lang": lang, **p.to_dict(), "usd": round(usd, 6)},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"{n}/{len(todo)} {qid} {lang} [{p.question_language}] {p.data_years} -> {p.search_query}",
                  flush=True)
    print(f"done, ${spent:.4f} spent in total -> {args.out}")


if __name__ == "__main__":
    main()
