"""Evaluate the RAG pipeline on the golden set with an LLM judge (tracker task 12, D14).

  python scripts/evaluate.py --judge gemini:gemini-3.5-flash                    # all 110 items
  python scripts/evaluate.py --judge gemini:gemini-3.5-flash --ids ING23-01 U-01 --lang en
  python scripts/evaluate.py --judge openai:gpt-6-luna --run 2026-12-17_base     # re-judge a run's saved answers

One run = one folder eval/runs/<run>/:
  answers.jsonl   one line per item and language: question, answer, citations, the 10 chunks given to the LLM
  scores.jsonl    one line per item and language: the four DeepEval scores with the judge's reasons, plus the two
                  rule-based scores from task 11 (key_fact_score, evidence_hit)
  summary.json    run settings (pipeline, answer model, judge, git commit) and mean scores overall / per type / per language

Both stages skip items already in the files, so a crashed run continues where it stopped, and the answers of one run
can be judged again by another judge (--judge-tag keeps separate score files).

Scope: like tasks 5-10, each question searches only the report(s) holding its evidence pages, standing in for the
bank/year filter the task-15 rewrite step will extract. Unanswerable questions search all reports of the banks in
their "closest" evidence, or every report if none. German questions run dense-only (D11).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.golden import GoldenItem, evidence_hit, key_fact_score, load_golden  # noqa: E402
from finsight.judge import METRICS, context_text, judge_case, make_case, make_judge, make_metrics  # noqa: E402
from finsight.retrieval import doc_ids_for, load_reports  # noqa: E402

RUNS = ROOT / "eval" / "runs"
SHORT = {"faithfulness": "faith", "answer_relevancy": "relev", "contextual_precision": "c_prec",
         "contextual_recall": "c_rec", "answer_correctness": "correct"}


def scope(item: GoldenItem) -> list[str] | None:
    if item.evidence:
        return sorted({d for g in item.evidence for d in g})
    banks = {r.doc_id: r.bank for r in load_reports()}
    closest = sorted({banks[d] for g in item.closest for d in g if d in banks})
    return doc_ids_for(closest) if closest else None


def jobs(items: list[GoldenItem], langs: list[str]) -> list[tuple[GoldenItem, str, str]]:
    out = []
    for it in items:
        for lang in langs:
            q = it.question_en if lang == "en" else it.question_de
            if q:
                out.append((it, lang, q))
    return out


def read_jsonl(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {(r["id"], r["lang"]): r for r in rows}


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def answer_stage(todo, path: Path, settings: dict) -> None:
    done = read_jsonl(path)
    todo = [j for j in todo if (j[0].id, j[1]) not in done]
    if not todo:
        return
    from finsight.rag import RagPipeline
    rag = RagPipeline.open_default()
    settings.update(answer_model=getattr(rag.answerer, "model", None), k=rag.k, rerank_depth=rag.rerank_depth,
                    reranker=type(rag.reranker).__name__ if rag.reranker else None)
    for n, (it, lang, q) in enumerate(todo, 1):
        docs = scope(it)
        ans = rag.answer(q, doc_ids=docs, use_bm25=(lang == "en"))
        append(path, {
            "id": it.id, "lang": lang, "type": it.type, "question": q, "docs": docs,
            "answer": ans.raw_text or ans.text, "answer_marked": ans.text, "found": ans.found,
            "citations": [{"marker": c.marker, "doc_id": c.doc_id, "page": c.page, "quote": c.quote}
                          for c in ans.sources()],
            "contexts": [{"chunk_id": h.chunk_id, "doc_id": h.doc_id, "page": h.page, "text": h.text} for h in ans.hits],
            "model": ans.model, "input_tokens": ans.input_tokens, "output_tokens": ans.output_tokens,
            "seconds": round(ans.seconds, 2),
        })
        print(f"answer {n}/{len(todo)} {it.id} {lang}: found={ans.found} {ans.seconds:.1f}s", flush=True)


def has_error(row: dict) -> bool:
    return any(isinstance(row.get(m), dict) and row[m].get("error") for m in METRICS)


def judge_stage(todo, answers: dict, path: Path, judge_spec: str, budget: float | None = None,
                workers: int = 1) -> None:
    """Judge every answered item once. Items whose saved row has a failed metric (e.g. Gemini 503 "high demand")
    are judged again; the newer row replaces the older one when the file is read. ``workers`` items are judged at
    the same time (each worker has its own metric objects; the judge model and cost ledger are shared)."""
    done = read_jsonl(path)
    todo = [j for j in todo if (j[0].id, j[1]) in answers
            and ((j[0].id, j[1]) not in done or has_error(done[(j[0].id, j[1])]))]
    if not todo:
        return
    judge = make_judge(judge_spec, ledger_path=path.parent / "judge_cost.json", cap_usd=budget)
    local, write_lock, counter = threading.local(), threading.Lock(), iter(range(1, len(todo) + 1))

    def one(job) -> None:
        it, lang, q = job
        if not hasattr(local, "metrics"):
            local.metrics = make_metrics(judge)
        a = answers[(it.id, lang)]
        contexts = [context_text(c["doc_id"], c["page"], c["text"]) for c in a["contexts"]]
        t0 = time.time()
        res = judge_case(make_case(q, a["answer"], it.answer, contexts), local.metrics)
        retrieved = {(c["doc_id"], c["page"]) for c in a["contexts"]}
        row = {
            "id": it.id, "lang": lang, "type": it.type, "judge": judge_spec,
            **{m: r.to_dict() for m, r in res.items()},
            "key_fact_score": key_fact_score(it, a["answer"]),
            "evidence_hit": evidence_hit(it, retrieved),
            "seconds": round(time.time() - t0, 1),
        }
        line = " ".join(f"{SHORT[m]}={r.score:.2f}" if r.score is not None else f"{SHORT[m]}=ERR" for m, r in res.items())
        with write_lock:
            append(path, row)
            spent = f" (spent ${judge.ledger.data['usd']:.2f})" if hasattr(judge, "ledger") else ""
            print(f"judge {next(counter)}/{len(todo)} {it.id} {lang}: {line}{spent}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in [pool.submit(one, j) for j in todo]:
            f.result()  # re-raises BudgetExceeded (other workers stop at their next call)


def summarize(rows: list[dict]) -> dict:
    """Means per score; None scores (errors, or a rule score that doesn't apply) are left out and counted."""
    names = [*METRICS, "key_fact_score", "evidence_hit"]

    def block(rs: list[dict]) -> dict:
        out = {"n": len(rs)}
        for m in names:
            vals = [r[m]["score"] if isinstance(r.get(m), dict) else r.get(m) for r in rs]
            ok = [float(v) for v in vals if v is not None]
            out[m] = round(mean(ok), 3) if ok else None
            if len(ok) < len(rs):
                out[f"{m}_missing"] = len(rs) - len(ok)
        return out

    by_type, by_lang = defaultdict(list), defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
        by_lang[r["lang"]].append(r)
    return {"all": block(rows), "by_type": {k: block(v) for k, v in sorted(by_type.items())},
            "by_lang": {k: block(v) for k, v in sorted(by_lang.items())}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, help="provider:model, e.g. gemini:gemini-3.5-flash")
    ap.add_argument("--run", help="run folder name (default: new, dated)")
    ap.add_argument("--judge-tag", help="suffix for scores/summary files when judging a run again with another judge")
    ap.add_argument("--ids", nargs="+", help="golden ids (default: all)")
    ap.add_argument("--lang", nargs="+", default=["en", "de"])
    ap.add_argument("--budget", type=float, help="USD cap for judge spend in this run folder (all judge tags "
                    "together); kept in judge_cost.json, the run stops before crossing it")
    ap.add_argument("--workers", type=int, default=1, help="items judged in parallel")
    ap.add_argument("--note", default="", help="free text saved in summary.json, e.g. what changed in this run")
    args = ap.parse_args()

    items = [it for it in load_golden() if not args.ids or it.id in args.ids]
    todo = jobs(items, args.lang)
    run = RUNS / (args.run or datetime.now().strftime("%Y-%m-%d_%H%M"))
    run.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.judge_tag}" if args.judge_tag else ""
    settings_path = run / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {
        "created": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "pipeline": "hybrid BM25+bge-m3 RRF (D11) -> bge-reranker-v2-m3 (D13) -> Claude citations answerer (D12)",
        "chunks": "s400_o0_tables_nolabel", "note": args.note}

    answer_stage(todo, run / "answers.jsonl", settings)
    settings_path.write_text(json.dumps(settings, indent=1))
    answers = read_jsonl(run / "answers.jsonl")
    judge_stage(todo, answers, run / f"scores{tag}.jsonl", args.judge, args.budget, args.workers)

    rows = list(read_jsonl(run / f"scores{tag}.jsonl").values())
    summary = {"run": run.name, "judge": args.judge, "settings": settings, **summarize(rows)}
    (run / f"summary{tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["all"], indent=1))
    print(f"-> {run}")


if __name__ == "__main__":
    main()
