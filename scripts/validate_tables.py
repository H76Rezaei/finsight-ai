"""Check a finished Docling table run before using it.

For each report it checks:
  - coverage: the progress file has exactly one finished record for every PDF page, no errors
  - duplicates: pages recorded more than once, and whether the repeated records differ
  - final file: <report>.jsonl holds the same tables as the progress file, in page order
  - parts: for reports run in parallel parts (tables/parts_merged/*.part.jsonl), every page in
    a part matches the merged progress file
  - structure: table index 0..k per page, cells inside the grid, no cell slot covered twice,
    empty grid slots
  - boxes: table boxes inside the page, cell boxes inside their table box
  - text: for every cell with a box, the PDF text under that box (PyMuPDF) matches the cell text

Usage:
    python scripts/validate_tables.py [--tables DIR] [--raw DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pymupdf  # noqa: E402

from finsight.config import PROCESSED_DIR, RAW_DIR  # noqa: E402

TOL = 2.0  # points of slack for boxes


def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-z%]", "", s.lower())


def _text_in_box(words: list, box) -> str:
    """PDF words (PyMuPDF get_text("words")) whose centre lies inside box (1 pt slack)."""
    x0, y0, x1, y1 = box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1
    return " ".join(w[4] for w in words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def inside(inner, outer, tol=TOL) -> bool:
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def check_report(stem: str, tables_dir: Path, pdf_path: Path) -> dict:
    res: dict = {"report": stem, "problems": []}
    prob = res["problems"].append
    progress = read_jsonl(tables_dir / f"{stem}.progress.jsonl")
    final = read_jsonl(tables_dir / f"{stem}.jsonl")

    doc = pymupdf.open(pdf_path)
    n_pages = doc.page_count
    res["pdf_pages"] = n_pages

    # coverage and duplicates (later record wins, as in table_run.load_progress)
    by_page: dict[int, list[dict]] = defaultdict(list)
    for rec in progress:
        by_page[rec["page"]].append(rec)
    done = {p: recs[-1] for p, recs in by_page.items()}
    missing = sorted(set(range(1, n_pages + 1)) - set(done))
    extra = sorted(set(done) - set(range(1, n_pages + 1)))
    errors = sorted(p for p, r in done.items() if "error" in r)
    dups = {p: len(r) for p, r in by_page.items() if len(r) > 1}
    dup_differ = [p for p, recs in by_page.items() if len(recs) > 1
                  and len({json.dumps(r.get("tables"), sort_keys=True) for r in recs}) > 1]
    res.update(missing=missing, extra=extra, errors=errors, duplicate_pages=len(dups),
               duplicates_that_differ=dup_differ)
    if missing or extra or errors:
        prob(f"coverage: missing {missing[:10]} extra {extra[:10]} errors {errors[:10]}")
    if dup_differ:
        prob(f"{len(dup_differ)} pages recorded twice with different tables, e.g. {dup_differ[:5]}")

    # final file == progress
    expected = [t for p in sorted(done) for t in done[p].get("tables", [])]
    res["tables"] = len(final)
    res["pages_with_tables"] = sum(1 for p in done if done[p].get("tables"))
    if json.dumps(expected, sort_keys=True) != json.dumps(final, sort_keys=True):
        prob(f"final jsonl differs from progress ({len(final)} vs {len(expected)} tables)")
    res["secs_total_h"] = round(sum(r.get("secs", 0) for r in done.values()) / 3600, 2)

    # parallel parts
    parts = sorted((tables_dir / "parts_merged").glob(f"{stem}.*.part.jsonl"))
    res["parts"] = {}
    for part in parts:
        recs = read_jsonl(part)
        bad = [r["page"] for r in recs if "error" not in r and r["page"] in done
               and json.dumps(r.get("tables"), sort_keys=True) != json.dumps(done[r["page"]].get("tables"), sort_keys=True)]
        pages = sorted({r["page"] for r in recs})
        res["parts"][part.name] = {"records": len(recs), "pages": f"{pages[0]}-{pages[-1]}" if pages else "-",
                                   "mismatch": bad[:10], "errors": sum("error" in r for r in recs)}
        if bad:
            prob(f"{part.name}: {len(bad)} pages differ from merged file")

    # structure, boxes, text
    idx_by_page: dict[int, list[int]] = defaultdict(list)
    n_cells = n_boxed = n_text_ok = n_text_checked = 0
    overlaps = outside_grid = table_out_of_page = cells_out_of_table = 0
    empty_slots = total_slots = 0
    mismatches: list[str] = []
    words_by_page: dict[int, list] = {}
    for t in final:
        if t["doc_id"] != stem:
            prob(f"doc_id {t['doc_id']} in {stem}")
        idx_by_page[t["page"]].append(t["index"])
        page = doc[t["page"] - 1]
        if t["page"] not in words_by_page:
            words_by_page.clear()  # tables come in page order; keep one page at a time
            words_by_page[t["page"]] = page.get_text("words")
        words = words_by_page[t["page"]]
        pw, ph = page.rect.width, page.rect.height
        if not inside(t["bbox"], [0, 0, pw, ph]):
            table_out_of_page += 1
        covered = Counter()
        for c in t["cells"]:
            n_cells += 1
            if c["row"] + c["row_span"] > t["n_rows"] or c["col"] + c["col_span"] > t["n_cols"]:
                outside_grid += 1
            for r in range(c["row"], c["row"] + c["row_span"]):
                for k in range(c["col"], c["col"] + c["col_span"]):
                    covered[(r, k)] += 1
            if c["bbox"] is None:
                continue
            n_boxed += 1
            if not inside(c["bbox"], t["bbox"], tol=5):
                cells_out_of_table += 1
            if c["text"]:
                n_text_checked += 1
                pdf_text = _text_in_box(words, c["bbox"])
                a, b = _norm(c["text"]), _norm(pdf_text)
                if a == b or (a and a in b):
                    n_text_ok += 1
                elif len(mismatches) < 5:
                    mismatches.append(f"p.{t['page']} {c['text'][:40]!r} vs pdf {pdf_text.strip()[:40]!r}")
        overlaps += sum(1 for v in covered.values() if v > 1)
        total_slots += t["n_rows"] * t["n_cols"]
        empty_slots += t["n_rows"] * t["n_cols"] - len(covered)
    bad_idx = [p for p, ix in idx_by_page.items() if sorted(ix) != list(range(len(ix)))]
    if bad_idx:
        prob(f"table index not 0..k on pages {bad_idx[:10]}")
    res.update(cells=n_cells, cells_with_box=n_boxed, cell_text_checked=n_text_checked,
               cell_text_match=round(n_text_ok / max(n_text_checked, 1), 4),
               text_mismatch_examples=mismatches, overlapping_slots=overlaps,
               cells_outside_grid=outside_grid, tables_outside_page=table_out_of_page,
               cell_boxes_outside_table=cells_out_of_table,
               empty_slot_share=round(empty_slots / max(total_slots, 1), 3))
    for name, val in [("cells_outside_grid", outside_grid), ("tables_outside_page", table_out_of_page)]:
        if val:
            prob(f"{name}: {val}")
    doc.close()
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=PROCESSED_DIR / "tables")
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--json", type=Path, help="also write the full results here")
    args = ap.parse_args()

    stems = sorted(p.name[: -len(".progress.jsonl")] for p in args.tables.glob("*.progress.jsonl"))
    results = [check_report(s, args.tables, args.raw / f"{s}.pdf") for s in stems]
    for r in results:
        print(f"{r['report']:34s} pages {r['pdf_pages']:4d}  tables {r['tables']:4d} on {r['pages_with_tables']:4d} pages  "
              f"dup pages {r['duplicate_pages']:3d}  cell text match {r['cell_text_match']:.1%}  "
              f"empty slots {r['empty_slot_share']:.1%}  overlaps {r['overlapping_slots']}  "
              f"cells out of table {r['cell_boxes_outside_table']}  "
              f"{'OK' if not r['problems'] else 'PROBLEMS: ' + '; '.join(r['problems'])}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if all(not r["problems"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
