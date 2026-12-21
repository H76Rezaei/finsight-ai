"""Evaluate the RAG pipeline on the golden set with an LLM judge (tracker task 12, D14).

  python scripts/evaluate.py --judge gemini:gemini-3.5-flash                    # all 110 items
  python scripts/evaluate.py --judge gemini:gemini-3.5-flash --ids ING23-01 U-01 --lang en
  python scripts/evaluate.py --judge openai:gpt-6-luna --run 2026-12-17_base     # re-judge a run's saved answers
  python scripts/evaluate.py --judge gemini:gemini-3.8-flash --run t13_E --variant s800_o0_tables_nolabel \
      --subset eval/subset_55.json --ledger eval/runs/task13_cost.json --budget 15   # task 13: one cap for all runs

One run = one folder eval/runs/<run>/:
  answers.jsonl   one line per item and language: question, answer, citations, the 10 chunks given to the LLM
  scores.jsonl    one line per item and language: the four DeepEval scores with the judge's reasons, plus the two
                  rule-based scores from task 11 (key_fact_score, evidence_hit)
  summary.json    run settings (pipeline, answer model, judge, git commit) and mean scores overall / per type / per language

Pipeline settings (task 13): --variant (chunks), --embed (embedding model), --no-bm25 (dense only), --no-rerank.
--ledger names a cost file shared by several runs; with it, Claude answers are counted and capped too (not only the
Gemini judge), so --budget limits the total spend of all runs that use that file.

Both stages skip items already in the files, so a crashed run continues where it stopped, and the answers of one run
can be judged again by another judge (--judge-tag keeps separate score files).

Scope (--scope, D17): "bank" (default since task 15) searches all reports of the question's bank, as the deployed app
does; "evidence" searches only the report(s) holding the evidence pages (tasks 9-14, a hint a real user doesn't give).

Query preparation (task 15): --prepare rewrites each question with Claude before searching (BM25 then stays on for
German); --prepared FILE uses saved rewrites from scripts/prepare_questions.py instead of calling the API again.
Without either, German questions run dense-only (D11).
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

from finsight.golden import SCOPES, GoldenItem, evidence_hit, evidence_scope, key_fact_score, load_golden  # noqa: E402
from finsight.judge import METRICS, context_text, judge_case, make_case, make_judge, make_metrics  # noqa: E402
from finsight.judge import CostLedger  # noqa: E402

RUNS = ROOT / "eval" / "runs"
SHORT = {"faithfulness": "faith", "answer_relevancy": "relev", "contextual_precision": "c_prec",
         "contextual_recall": "c_rec", "answer_correctness": "correct"}


def scope(item: GoldenItem) -> list[str] | None:
    """Evidence scope (tasks 9-14), kept for older experiment scripts; new runs default to --scope bank (D17)."""
    return evidence_scope(item)


def load_prepared(path: Path) -> dict:
    """Saved rewrites (scripts/prepare_questions.py): question text -> PreparedQuery."""
    from finsight.query_prep import PreparedQuery
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["question"]: PreparedQuery(**{k: r[k] for k in PreparedQuery.__dataclass_fields__}) for r in rows}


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


def answer_stage(todo, path: Path, settings: dict, pipe: dict, ledger: CostLedger | None = None) -> None:
    done = read_jsonl(path)
    todo = [j for j in todo if (j[0].id, j[1]) not in done]
    if not todo:
        return
    from finsight.generate import PRICES as ANSWER_PRICES
    from finsight.graph import run
    from finsight.rag import RagPipeline
    rag = RagPipeline.open_default(pipe["variant"], reranker="bge" if pipe["rerank"] else None, embed=pipe["embed"],
                                   preparer="claude" if pipe.get("prepare") else None,
                                   dense_on_rewrite=pipe.get("dense_on_rewrite", False))
    settings.update(answer_model=getattr(rag.answerer, "model", None), k=rag.k, rerank_depth=rag.rerank_depth,
                    reranker=type(rag.reranker).__name__ if rag.reranker else None)
    saved = load_prepared(Path(pipe["prepared"])) if pipe.get("prepared") else {}
    for n, (it, lang, q) in enumerate(todo, 1):
        docs = SCOPES[pipe.get("scope", "evidence")](it)
        if ledger:
            ledger.check()
        prepared = saved.get(q)
        if pipe.get("prepared") and prepared is None:
            sys.exit(f"no saved rewrite for {it.id} {lang} in {pipe['prepared']}")
        t0 = time.perf_counter()
        state = run(rag, q, doc_ids=docs, use_bm25=pipe["bm25"] and lang == "en", prepared=prepared)  # LangGraph
        ans, prep = state["answer"], state.get("prepared")
        retrieve_s = time.perf_counter() - t0 - ans.seconds - (prep.seconds if prep and not prepared else 0)
        if ledger and ans.input_tokens is not None:
            ledger.add(ans.input_tokens or 0, ans.output_tokens or 0, model=ans.model,
                       price=ANSWER_PRICES.get(ans.model, ANSWER_PRICES[rag.answerer.model]))
        if ledger and prep and not prepared:
            ledger.add(prep.input_tokens, prep.output_tokens, model=prep.model,
                       price=ANSWER_PRICES.get(prep.model, ANSWER_PRICES[rag.answerer.model]))
        append(path, {
            "id": it.id, "lang": lang, "type": it.type, "question": q, "docs": docs,
            "prepared": prep.to_dict() if prep else None,
            "answer": ans.raw_text or ans.text, "answer_marked": ans.text, "found": ans.found,
            "citations": [{"marker": c.marker, "doc_id": c.doc_id, "page": c.page, "quote": c.quote}
                          for c in ans.sources()],
            "contexts": [{"chunk_id": h.chunk_id, "doc_id": h.doc_id, "page": h.page, "text": h.text} for h in ans.hits],
            "model": ans.model, "input_tokens": ans.input_tokens, "output_tokens": ans.output_tokens,
            "seconds": round(ans.seconds, 2), "retrieve_seconds": round(retrieve_s, 2),
        })
        print(f"answer {n}/{len(todo)} {it.id} {lang}: found={ans.found} {ans.seconds:.1f}s", flush=True)


def has_error(row: dict) -> bool:
    return any(isinstance(row.get(m), dict) and row[m].get("error") for m in METRICS)


def judge_stage(todo, answers: dict, path: Path, judge_spec: str, budget: float | None = None,
                workers: int = 1, ledger_path: Path | None = None) -> None:
    """Judge every answered item once. Items whose saved row has a failed metric (e.g. Gemini 503 "high demand")
    are judged again; the newer row replaces the older one when the file is read. ``workers`` items are judged at
    the same time (each worker has its own metric objects; the judge model and cost ledger are shared)."""
    done = read_jsonl(path)
    todo = [j for j in todo if (j[0].id, j[1]) in answers
            and ((j[0].id, j[1]) not in done or has_error(done[(j[0].id, j[1])]))]
    if not todo:
        return
    judge = make_judge(judge_spec, ledger_path=ledger_path or path.parent / "judge_cost.json", cap_usd=budget)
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
    ap.add_argument("--variant", default="s400_o0_tables_nolabel", help="chunk variant")
    ap.add_argument("--embed", default="bge-m3", help="embedding model key (finsight.embed.MODELS)")
    ap.add_argument("--no-bm25", action="store_true", help="dense search only")
    ap.add_argument("--no-rerank", action="store_true", help="hybrid order only, no reranker")
    ap.add_argument("--subset", help="JSON file with [id, lang] pairs: only these items")
    ap.add_argument("--scope", choices=sorted(SCOPES), default="bank", help="reports each question searches (D17)")
    ap.add_argument("--prepare", action="store_true", help="rewrite questions with Claude first (task 15)")
    ap.add_argument("--prepared", help="saved rewrites (JSONL from scripts/prepare_questions.py)")
    ap.add_argument("--dense-on-rewrite", action="store_true", help="vector search + reranker use the rewrite too")
    ap.add_argument("--ledger", help="cost file shared across runs; counts Claude answers and Gemini judging "
                    "against --budget together")
    args = ap.parse_args()

    items = [it for it in load_golden() if not args.ids or it.id in args.ids]
    todo = jobs(items, args.lang)
    if args.subset:
        keep = {tuple(x) for x in json.loads(Path(args.subset).read_text())}
        todo = [j for j in todo if (j[0].id, j[1]) in keep]
    pipe = {"variant": args.variant, "embed": args.embed, "bm25": not args.no_bm25, "rerank": not args.no_rerank,
            "scope": args.scope, "prepare": args.prepare or bool(args.prepared), "prepared": args.prepared,
            "dense_on_rewrite": args.dense_on_rewrite}
    ledger_path = Path(args.ledger) if args.ledger else None
    ledger = None
    if ledger_path:
        if args.budget is None:
            sys.exit("--ledger needs --budget")
        from finsight.judge import PRICES as JUDGE_PRICES
        jmodel = args.judge.partition(":")[2]
        ledger = CostLedger(ledger_path, args.budget, *JUDGE_PRICES.get(jmodel, (0.0, 0.0)))
    run = RUNS / (args.run or datetime.now().strftime("%Y-%m-%d_%H%M"))
    run.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.judge_tag}" if args.judge_tag else ""
    settings_path = run / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {
        "created": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "pipeline": (f"{'prepare_query (Claude, D17) -> ' if pipe['prepare'] else ''}"
                     f"{'hybrid BM25+' if pipe['bm25'] else 'dense '}{pipe['embed']}"
                     f"{' RRF (D11)' if pipe['bm25'] else ''}"
                     f"{' -> bge-reranker-v2-m3 (D13)' if pipe['rerank'] else ''} -> Claude citations answerer (D12)"),
        "chunks": args.variant, "pipe": pipe, "subset": args.subset, "note": args.note}
    old_pipe = {"scope": "evidence", "prepare": False, "prepared": None, "dense_on_rewrite": False,
                **settings.get("pipe", pipe)}  # runs before task 15 had no such keys
    if old_pipe != pipe:
        sys.exit(f"run {run.name} was made with {settings['pipe']}, not {pipe}")

    answer_stage(todo, run / "answers.jsonl", settings, pipe, ledger)
    settings_path.write_text(json.dumps(settings, indent=1))
    answers = read_jsonl(run / "answers.jsonl")
    judge_stage(todo, answers, run / f"scores{tag}.jsonl", args.judge, args.budget, args.workers, ledger_path)

    rows = list(read_jsonl(run / f"scores{tag}.jsonl").values())
    summary = {"run": run.name, "judge": args.judge, "settings": settings, **summarize(rows)}
    (run / f"summary{tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["all"], indent=1))
    print(f"-> {run}")


if __name__ == "__main__":
    main()
