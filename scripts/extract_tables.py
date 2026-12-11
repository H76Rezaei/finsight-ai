"""Extract tables with Docling from every page of the reports in data/raw/. Resumable.

Writes, per report, into data/processed/tables/:
    <report>.progress.jsonl  checkpoint: one line per finished page (kept; makes re-runs resume)
    <report>.jsonl           final output, one table per line, written once all pages are done

If the run stops (crash, Ctrl+C, machine off), start the same command again: finished pages
are skipped. Pages that raised an error are retried.

Usage:
    python scripts/extract_tables.py                       # all reports (~8 h on a 4-core CPU)
    python scripts/extract_tables.py ing_2024_annual_report.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pymupdf  # noqa: E402

from finsight.config import PROCESSED_DIR, RAW_DIR  # noqa: E402
from finsight.table_run import run_report  # noqa: E402
from finsight.tables import make_converter, tables_from_docling  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="PDF file names in data/raw (default: all)")
    args = parser.parse_args()

    pdfs = [RAW_DIR / name for name in args.files] if args.files else sorted(RAW_DIR.glob("*.pdf"))
    converter = make_converter()  # loads the models once (~25 s)

    def page_tables(pdf_path: Path, page: int):
        result = converter.convert(pdf_path, page_range=(page, page))
        return tables_from_docling(result.document, pdf_path.stem)

    out_dir = PROCESSED_DIR / "tables"
    summaries = []
    for pdf in pdfs:
        with pymupdf.open(pdf) as doc:
            n_pages = doc.page_count
        summaries.append(run_report(pdf, n_pages, out_dir, page_tables, log=lambda m: print(m, flush=True)))

    for s in summaries:
        state = "complete" if s["complete"] else f"INCOMPLETE ({s['pages_done']}/{s['pages']} pages)"
        print(f"{s['report']:38s} {s['tables']:5d} tables  {state}  errors on pages: {s['errors'] or 'none'}")
    return 0 if all(s["complete"] for s in summaries) else 1


if __name__ == "__main__":
    sys.exit(main())
