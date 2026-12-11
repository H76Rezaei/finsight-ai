"""Resumable batch run of table extraction over whole reports.

Progress is checkpointed per page in ``<report>.progress.jsonl``: one line per finished page,
holding that page's tables (possibly none) or the error it raised. A line is written only after
the page is done and is flushed to disk at once, so after a crash:

- every page with a complete line is skipped on the next run,
- a half-written last line (crash during the write) is ignored and that page is redone,
- pages that failed are retried on the next run, then recorded again.

When every page of a report is done without error, the final ``<report>.jsonl`` (one table
per line, see ``finsight.tables``) is written from the progress file.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

from finsight.tables import Table, write_tables

PageTables = Callable[[Path, int], list[Table]]


def load_progress(path: Path) -> dict[int, dict]:
    """Finished pages from a progress file. Broken lines (from a crash mid-write) are skipped."""
    done: dict[int, dict] = {}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["page"]] = rec  # a later line for the same page (a retry) wins
    return done


def _repair_tail(path: Path) -> None:
    """Cut a half-written last line so new records start on a clean line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    path.write_bytes(data[: data.rfind(b"\n") + 1])


def run_report(
    pdf_path: Path,
    n_pages: int,
    out_dir: Path,
    page_tables: PageTables,
    log: Callable[[str], None] = print,
) -> dict:
    """Extract tables from every page of one report, resuming from earlier progress.

    ``page_tables(pdf_path, page)`` returns the tables of one 1-based page (Docling in practice;
    a stand-in in tests). Returns counts for this report.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / f"{pdf_path.stem}.progress.jsonl"
    _repair_tail(progress_path)
    done = load_progress(progress_path)
    todo = [p for p in range(1, n_pages + 1) if p not in done or "error" in done[p]]
    log(f"{pdf_path.name}: {n_pages - len(todo)} of {n_pages} pages already done, {len(todo)} to go")

    with progress_path.open("a", encoding="utf-8") as f:
        for i, page in enumerate(todo, 1):
            start = time.perf_counter()
            try:
                tables = page_tables(pdf_path, page)
                rec = {"page": page, "tables": [t.to_dict() for t in tables]}
            except Exception as exc:  # record and move on; retried on the next run
                rec = {"page": page, "error": f"{type(exc).__name__}: {exc}"}
            rec["secs"] = round(time.perf_counter() - start, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            done[page] = rec
            if i % 25 == 0 or i == len(todo):
                log(f"  {pdf_path.stem}: {i}/{len(todo)} pages this run (last: p.{page}, {rec['secs']} s)")

    errors = sorted(p for p, r in done.items() if "error" in r)
    n_tables = sum(len(r.get("tables", [])) for r in done.values())
    complete = len(done) == n_pages and not errors
    if complete:
        tables = [Table.from_dict(t) for p in sorted(done) for t in done[p]["tables"]]
        write_tables(tables, out_dir / f"{pdf_path.stem}.jsonl")
    return {"report": pdf_path.stem, "pages_done": len(done), "pages": n_pages,
            "tables": n_tables, "errors": errors, "complete": complete}
