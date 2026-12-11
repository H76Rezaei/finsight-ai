"""On the four test tables: store Docling tables in our format, reload them, draw the cell boxes,
and show what ordinary text remains once table regions are removed.

Outputs in experiments/docling_fit/out/: tables.jsonl, <case>_cells.png, <case>.txt
"""

import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/tables"))
from cases import CASES  # noqa: E402

from finsight.extract import extract_page  # noqa: E402
from finsight.tables import extract_tables, make_converter, read_tables, text_outside_tables, write_tables  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
converter = make_converter()

tables = []
for case in CASES:
    tables += list(extract_tables(ROOT / "data/raw" / case["file"], [case["page"]], converter))

path = OUT / "tables.jsonl"
write_tables(tables, path)
reloaded = list(read_tables(path))
print("round trip identical:", reloaded == tables, f"({len(tables)} tables, {path.stat().st_size // 1024} KB)")

for case, table in zip(CASES, reloaded):
    pdf = ROOT / "data/raw" / case["file"]
    with pymupdf.open(pdf) as doc:
        page = doc[case["page"] - 1]
        text_page = extract_page(page, pdf.stem)
        kept = text_outside_tables(text_page, [table])
        # draw: table box green, cell boxes blue
        page.draw_rect(pymupdf.Rect(table.bbox), color=(0, 0.6, 0), width=1.2)
        for c in table.cells:
            if c.bbox:
                page.draw_rect(pymupdf.Rect(c.bbox), color=(0.1, 0.3, 0.9), width=0.5)
        page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).save(OUT / f"{case['id']}_cells.png")
    lines_before = sum(len(b.lines) for b in text_page.blocks)
    lines_after = sum(len(b.lines) for b in kept)
    report = [
        f"# {case['id']}  page={table.page}  table bbox={table.bbox}  {table.n_rows}x{table.n_cols}",
        f"cells with a box: {sum(c.bbox is not None for c in table.cells)}/{len(table.cells)}",
        f"PyMuPDF lines on page: {lines_before}, outside the table: {lines_after}",
        "", "## column names", *table.column_names(),
        "", "## first 5 row texts", *table.row_texts()[:5],
        "", "## ordinary text left outside the table", *(b.text.replace("\n", " / ") for b in kept),
    ]
    (OUT / f"{case['id']}.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:3]))
