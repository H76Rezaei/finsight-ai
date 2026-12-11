"""Tables extracted with Docling, stored with page number and cell positions.

This sits next to ``finsight.extract`` (PyMuPDF): PyMuPDF gives the ordinary text of every
page, Docling gives the structure of tables on pages that contain them. Text blocks that lie
inside a Docling table are then left out of the ordinary text so a table is not stored twice.

All boxes use the same convention as ``finsight.extract``: ``[x0, y0, x1, y1]`` in PDF points,
origin top-left, y downwards. Docling reports table boxes with a bottom-left origin and cell
boxes with a top-left origin; both are converted here.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from finsight.extract import Block, Page

BBox = list[float]


@dataclass
class Cell:
    row: int  # 0-based start row
    col: int  # 0-based start column
    row_span: int
    col_span: int
    text: str
    bbox: BBox | None
    is_column_header: bool = False
    is_row_header: bool = False


@dataclass
class Table:
    doc_id: str
    page: int  # 1-based PDF page
    index: int  # n-th table on the page, from 0
    bbox: BBox
    n_rows: int
    n_cols: int
    cells: list[Cell] = field(default_factory=list)

    def grid(self) -> list[list[str]]:
        """Rows x columns of cell text; a spanning cell's text is repeated in every slot it covers."""
        grid = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for c in self.cells:
            for r in range(c.row, min(c.row + c.row_span, self.n_rows)):
                for k in range(c.col, min(c.col + c.col_span, self.n_cols)):
                    grid[r][k] = c.text
        return grid

    def header_row_count(self) -> int:
        """Number of leading rows that hold column headers (at least 1 if any header cell exists)."""
        header_rows = {r for c in self.cells if c.is_column_header for r in range(c.row, c.row + c.row_span)}
        n = 0
        while n in header_rows:
            n += 1
        return n

    def column_names(self) -> list[str]:
        """One name per column: header rows joined with ' - ' (duplicates from spans removed)."""
        grid, h = self.grid(), self.header_row_count()
        names = []
        for k in range(self.n_cols):
            parts: list[str] = []
            for r in range(h):
                if grid[r][k] and grid[r][k] not in parts:
                    parts.append(grid[r][k])
            names.append(" - ".join(parts))
        return names

    def to_markdown(self) -> str:
        grid, h = self.grid(), max(self.header_row_count(), 1)
        header = self.column_names() if self.header_row_count() else grid[0]
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * self.n_cols]
        lines += ["| " + " | ".join(row) + " |" for row in grid[h:]]
        return "\n".join(lines)

    def row_texts(self) -> list[str]:
        """Each body row as one self-contained line: 'label | column: value; column: value'.

        Keeps every value next to its row label and column name, so a chunk holding one row
        still says which column a number belongs to.
        """
        grid, h = self.grid(), self.header_row_count()
        names = self.column_names()
        out = []
        for row in grid[h:]:
            label, values = row[0], row[1:]
            pairs = [f"{n}: {v}" if n else v for n, v in zip(names[1:], values) if v]
            out.append(f"{label} | " + "; ".join(pairs) if pairs else label)
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Table":
        cells = [Cell(**c) for c in d["cells"]]
        return cls(**{**d, "cells": cells})


def _box(bbox, page_height: float) -> BBox:
    """Docling BoundingBox -> [x0, y0, x1, y1] with top-left origin, rounded."""
    tl = bbox.to_top_left_origin(page_height=page_height)
    return [round(tl.l, 2), round(tl.t, 2), round(tl.r, 2), round(tl.b, 2)]


def tables_from_docling(document, doc_id: str) -> list[Table]:
    """Convert the tables of a DoclingDocument into Table objects."""
    tables: list[Table] = []
    per_page: dict[int, int] = {}
    for t in document.tables:
        prov = t.prov[0]
        height = document.pages[prov.page_no].size.height
        idx = per_page.get(prov.page_no, 0)
        per_page[prov.page_no] = idx + 1
        cells = [
            Cell(
                row=c.start_row_offset_idx,
                col=c.start_col_offset_idx,
                row_span=c.row_span,
                col_span=c.col_span,
                text=c.text.strip(),
                bbox=_box(c.bbox, height) if c.bbox else None,
                is_column_header=c.column_header,
                is_row_header=c.row_header,
            )
            for c in t.data.table_cells
        ]
        tables.append(
            Table(doc_id=doc_id, page=prov.page_no, index=idx, bbox=_box(prov.bbox, height),
                  n_rows=t.data.num_rows, n_cols=t.data.num_cols, cells=cells)
        )
    return tables


def make_converter():
    """Docling converter as used in the comparison: no OCR, TableFormer ACCURATE, PDF text in cells."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    options.table_structure_options.do_cell_matching = True
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def extract_tables(pdf_path: Path, pages: Iterable[int], converter=None) -> Iterator[Table]:
    """Run Docling on the given 1-based pages only, one page at a time."""
    converter = converter or make_converter()
    for page in pages:
        result = converter.convert(pdf_path, page_range=(page, page))
        yield from tables_from_docling(result.document, pdf_path.stem)


def _overlap_ratio(inner: BBox, outer: BBox) -> float:
    """Share of ``inner``'s area that lies inside ``outer``."""
    x0, y0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x1, y1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    if x1 <= x0 or y1 <= y0 or area <= 0:
        return 0.0
    return (x1 - x0) * (y1 - y0) / area


def text_outside_tables(page: Page, tables: list[Table], threshold: float = 0.5) -> list[Block]:
    """PyMuPDF blocks of a page that are not inside one of its tables (line by line).

    A line counts as inside a table when more than ``threshold`` of its box lies within the
    table box. Blocks whose lines are all inside are dropped; partly covered blocks keep only
    their outside lines.
    """
    boxes = [t.bbox for t in tables if t.page == page.page]
    kept: list[Block] = []
    for block in page.blocks:
        lines = [ln for ln in block.lines if all(_overlap_ratio(ln.bbox, b) <= threshold for b in boxes)]
        if not lines:
            continue
        if len(lines) == len(block.lines):
            kept.append(block)
        else:
            x0 = min(ln.bbox[0] for ln in lines); y0 = min(ln.bbox[1] for ln in lines)  # noqa: E702
            x1 = max(ln.bbox[2] for ln in lines); y1 = max(ln.bbox[3] for ln in lines)  # noqa: E702
            kept.append(Block(text="\n".join(ln.text for ln in lines), bbox=[x0, y0, x1, y1], lines=lines))
    return kept


def write_tables(tables: Iterable[Table], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for t in tables:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_tables(path: Path) -> Iterator[Table]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield Table.from_dict(json.loads(line))
