"""Task 14 check: does the LangGraph pipeline give the answer step the same chunks as before? Retrieval only, $0.

Runs every golden-set question that has a saved task-13 baseline result (config A: today's settings, run through
the pre-LangGraph code) through ``finsight.graph.run`` with a recording answerer instead of Claude, and compares
the 10 chunk ids handed to the answer step, in order. Same scope rule as scripts/evaluate.py (each question
searches the report(s) holding its evidence; German questions dense only, D11).

    python experiments/langgraph/check_same_chunks.py          # -> out/compare.jsonl + summary printed
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import jobs, scope  # noqa: E402
from finsight.generate import Answer  # noqa: E402
from finsight.golden import load_golden  # noqa: E402
from finsight.graph import run  # noqa: E402
from finsight.rag import RagPipeline  # noqa: E402

BASELINE = ROOT / "experiments" / "configs" / "out" / "A_baseline.jsonl"
OUT = Path(__file__).parent / "out"


class RecordingAnswerer:
    """Stands in for Claude: returns the chunks it was given, makes no API call."""
    name = model = "recording"

    def answer(self, question, hits):
        return Answer(question=question, text="", found=False, citations=[], hits=hits, model=self.model,
                      stop_reason=None)


def main() -> None:
    base = {(r["id"], r["lang"]): r for r in map(json.loads, BASELINE.read_text(encoding="utf-8").splitlines())}
    todo = [(it, lang, q) for it, lang, q in jobs(load_golden(), ["en", "de"]) if (it.id, lang) in base]
    rag = RagPipeline.open_default(answerer=RecordingAnswerer())
    OUT.mkdir(exist_ok=True)
    rows, t0 = [], time.perf_counter()
    for n, (it, lang, q) in enumerate(todo, 1):
        state = run(rag, q, doc_ids=scope(it), use_bm25=(lang == "en"))
        new = [h.chunk_id for h in state["hits"]]
        old = base[(it.id, lang)]["chunks"]
        rows.append({"id": it.id, "lang": lang, "same_order": new == old, "same_set": set(new) == set(old),
                     "new": new, "old": old})
        print(f"{n}/{len(todo)} {it.id} {lang} same={new == old}", flush=True)
    (OUT / "compare.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    same = sum(r["same_order"] for r in rows)
    same_set = sum(r["same_set"] for r in rows)
    print(f"\n{len(rows)} questions: identical top-10 (same order) {same}, same chunks any order {same_set}, "
          f"{time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
