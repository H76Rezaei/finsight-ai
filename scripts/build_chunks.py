"""Build chunks for every report from the clean paragraphs (tracker task 5).

Reads  data/processed/paragraphs/<report>.jsonl   (from scripts/build_paragraphs.py)
Writes data/processed/chunks/<variant>/<report>.jsonl

Variants (chosen by the project owner): ~400 tokens per chunk, without and with a ~50-token overlap.
With Docling tables in data/processed/tables/ (D10), two more variants without overlap:
  s400_o0_tables          text chunks as in s400_o0 plus table chunks ("keep both", the default)
  s400_o0_tables_replace  table chunks; PyMuPDF lines inside table boxes left out of the text chunks
  s400_o0_tables_nolabel  as s400_o0_tables, without the "<bank> <year> Annual Report, p.N" line in table chunks
                          (the one to use, D10)
  s200_o0_tables_nolabel, s800_o0_tables_nolabel
                          as s400_o0_tables_nolabel with ~200 / ~800-token chunks (task-13 chunk-size comparison)
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.chunks import count_tokens, report_chunks, write_chunks  # noqa: E402
from finsight.paragraphs import read_paragraphs  # noqa: E402
from finsight.table_chunks import read_tables, report_table_chunks, text_lines_outside  # noqa: E402

PARAGRAPHS = ROOT / "data" / "processed" / "paragraphs"
OUT = ROOT / "data" / "processed" / "chunks"
TABLES = ROOT / "data" / "processed" / "tables"

VARIANTS = {"s400_o0": (400, 0), "s400_o50": (400, 50)}
# name -> (replace PyMuPDF table text, report line in table chunk text, chunk size in tokens). Names as measured
# in experiments/tables_in_chunks/RESULTS.md; s400_o0_tables_nolabel is the one to use (D10).
# s200/s800: the same chunking with smaller / bigger chunks, for the task-13 chunk-size comparison.
TABLE_VARIANTS = {"s400_o0_tables": (False, True, 400), "s400_o0_tables_replace": (True, True, 400),
                  "s400_o0_tables_nolabel": (False, False, 400),
                  "s200_o0_tables_nolabel": (False, False, 200), "s800_o0_tables_nolabel": (False, False, 800)}


def _report(name: str, sizes: list[int], total: int, extra: str = "") -> None:
    sizes.sort()
    print(f"{name}: {total} chunks{extra}, tokens median {statistics.median(sizes):.0f}, "
          f"p10 {sizes[len(sizes) // 10]}, p90 {sizes[9 * len(sizes) // 10]}, max {sizes[-1]}")


def main() -> None:
    files = sorted(PARAGRAPHS.glob("*.jsonl"))
    if not files:
        sys.exit(f"No paragraphs in {PARAGRAPHS}. Run scripts/build_paragraphs.py first.")
    for name, (size, overlap) in VARIANTS.items():
        sizes: list[int] = []
        total = 0
        for path in files:
            chunks = report_chunks(read_paragraphs(path), size, overlap)
            total += write_chunks(chunks, OUT / name / path.name)
            sizes += [count_tokens(c.text) for c in chunks]
        _report(name, sizes, total)

    if not any(TABLES.glob("*_annual_report.jsonl")):
        print(f"No Docling tables in {TABLES}: table variants skipped (see docs/tables.md).")
        return
    for name, (replace, report_line, size) in TABLE_VARIANTS.items():
        sizes, total, n_table, skipped = [], 0, 0, 0
        for path in files:
            table_path = TABLES / path.name
            if not table_path.exists():
                sys.exit(f"Missing {table_path}")
            paragraphs = list(read_paragraphs(path))
            tables = list(read_tables(table_path))
            t_chunks, used = report_table_chunks(tables, paragraphs, size, report_line)
            skipped += len(tables) - len(used)
            text_paras = text_lines_outside(paragraphs, used) if replace else paragraphs
            chunks = report_chunks(text_paras, size, 0) + t_chunks
            chunks.sort(key=lambda c: c.page)  # stable: text chunks of a page before its table chunks
            total += write_chunks(chunks, OUT / name / path.name)
            n_table += len(t_chunks)
            sizes += [count_tokens(c.text) for c in chunks]
        _report(name, sizes, total, f" ({n_table} table chunks, {skipped} contents tables skipped)")


if __name__ == "__main__":
    main()
