"""Turn Docling tables into search chunks (decision D10 in docs/decisions.md).

A table chunk is a group of whole table rows from one table, up to ``max_tokens`` tokens, with a short
header (title and column names) repeated in every chunk of that table:

    Table: Income statement for the period January 1 to December 31, 2024
    Columns: (Note) | 2024 | 2023
    Net profit | 2024: 2,390; 2023: 2,234
    Shareholders of DZ BANK | 2024: 2,221; 2023: 2,130

Each body row is written as ``label | column: value; column: value`` (``Table.row_texts``), so a number
always stands next to its row label and column name. Column names over 12 words (wide ESG tables) are
shortened to their first and last words. The title is the PyMuPDF paragraph just above the
table box, because Docling gives no caption. The chunk's ``lines`` are the table's cells (text + box),
so a table chunk can be highlighted like a text chunk.

Tables of contents are detected (``is_contents``) and get no table chunk; their plain text stays in the
text chunks.

Two modes for the plain PyMuPDF text on table pages (``text_lines_outside``):
- keep both (default, chosen by the project owner): text chunks are built as before, table chunks are added;
- replace: lines inside a table box are removed from the text before chunking, except lines of tables
  that got no table chunk (tables of contents).
"""

from __future__ import annotations

import re
from typing import Iterable

from finsight.chunks import Chunk, count_tokens
from finsight.extract import Line
from finsight.paragraphs import Paragraph
from finsight.tables import Table, _overlap_ratio, read_tables  # noqa: F401 (re-exported for scripts)

TITLE_MAX_GAP = 60.0  # points between the bottom of the title paragraph and the top of the table
TITLE_MAX_TOKENS = 40

_PAGE_REF = re.compile(r"(^|\s)(\d{1,3}|U\d)(\s*[-–]\s*\d{1,3})?$")
_AMOUNT = re.compile(r"\d[,.]\d{3}\b|%|\(\d")
_NUMBER_CELL = re.compile(r"[-–]?\s*\d[\d,.]*")
_YEAR = re.compile(r"\b(19|20)\d{2}\b")


def is_contents(table: Table) -> bool:
    """True for a table of contents or a disclosure index: most rows end in a page reference, no amounts,
    no year in a column header, and almost no row has two numbers (a real figures table does).

    Conservative: on the 2024/2023 reports it flags 33 of 3,178 tables. It misses some contents pages
    (e.g. DB 2024 p.91) and flags a few small number tables (CBK "Expected useful life"); in keep-both
    mode a miss or a false flag only adds or removes a table chunk, the plain text stays.
    """
    rows = [[c for c in r if c] for r in table.grid()]
    rows = [r for r in rows if r]
    if len(rows) < 4:
        return False
    ends_in_page = sum(bool(_PAGE_REF.search(r[-1])) for r in rows) / len(rows)
    two_numbers = sum(sum(bool(_NUMBER_CELL.fullmatch(c)) for c in r) >= 2 for r in rows) / len(rows)
    amounts = any(_AMOUNT.search(c.text) for c in table.cells if c.text)
    year_header = any(c.is_column_header and _YEAR.search(c.text) for c in table.cells)
    return ends_in_page >= 0.6 and two_numbers < 0.2 and not amounts and not year_header


def report_label(doc_id: str) -> str:
    """'dz_bank_2024_annual_report' -> 'DZ BANK 2024 Annual Report'."""
    names = {"deutsche_bank": "Deutsche Bank", "commerzbank": "Commerzbank", "dz_bank": "DZ BANK", "ing": "ING"}
    m = re.match(r"(.+)_(\d{4})_annual_report$", doc_id)
    if not m:
        return doc_id
    return f"{names.get(m.group(1), m.group(1))} {m.group(2)} Annual Report"


def table_title(table: Table, paragraphs: list[Paragraph]) -> str | None:
    """Text of the paragraph that ends closest above the table (within TITLE_MAX_GAP points) and
    overlaps it horizontally. Shortened to TITLE_MAX_TOKENS tokens."""
    top = table.bbox[1]
    best, best_gap = None, TITLE_MAX_GAP
    for p in paragraphs:
        x0, y0, x1, y1 = p.bbox
        gap = top - y1
        if -2 <= gap <= best_gap and x1 > table.bbox[0] and x0 < table.bbox[2]:
            best, best_gap = p, gap
    if best is None:
        return None
    words = best.text.split()
    text = " ".join(words)
    while count_tokens(text) > TITLE_MAX_TOKENS and len(words) > 1:
        words = words[:-1]
        text = " ".join(words) + " ..."
    return text


NAME_MAX_WORDS = 12  # column names longer than this are shortened (wide ESG tables have 40-word names)


def short_name(name: str, max_words: int = NAME_MAX_WORDS) -> str:
    """Keep the start (often the period, e.g. "Dec 31, 2024") and the end (the most specific header level)."""
    words = name.split()
    if len(words) <= max_words:
        return name
    head = max_words // 2 - 1
    return " ".join(words[:head]) + " ... " + " ".join(words[-(max_words - head):])


WIDE_COLS = 6  # tables with more columns write rows compactly: "label | v1 | v2 | ..."


def row_texts(table: Table) -> list[str]:
    """``Table.row_texts`` with shortened column names. Wide tables (more than WIDE_COLS columns) leave out
    the column names in rows and rely on the "Columns:" line of the chunk header, because repeating up to
    16 long names per row made one table into ~50 chunks and flooded keyword search with header words."""
    grid, h = table.grid(), table.header_row_count()
    if table.n_cols > WIDE_COLS:
        return [" | ".join(v if v else "-" for v in row).rstrip(" |-") for row in grid[h:]]
    names = [short_name(n) for n in table.column_names()]
    out = []
    for row in grid[h:]:
        label, values = row[0], row[1:]
        pairs = [f"{n}: {v}" if n else v for n, v in zip(names[1:], values) if v]
        out.append(f"{label} | " + "; ".join(pairs) if pairs else label)
    return out


def _row_cells(table: Table) -> list[list[Line]]:
    """Cells (as Lines with boxes) of each body row, matching ``table.row_texts()``."""
    h = table.header_row_count()
    rows: list[list[Line]] = [[] for _ in range(table.n_rows - h)]
    for c in table.cells:
        if c.row >= h and c.text and c.bbox:
            rows[c.row - h].append(Line(text=c.text, bbox=c.bbox))
    return rows


def table_chunks(table: Table, paragraphs: list[Paragraph], max_tokens: int = 400,
                 report_line: bool = False) -> list[Chunk]:
    """Chunks of one table: header lines + as many whole rows as fit in ``max_tokens``.

    A single row longer than the limit becomes a chunk of its own (rows are never split).
    ``report_line=True`` adds a first line "<bank> <year> Annual Report, p.N". Off by default: with it, bge-m3
    ranked nearly every table of the asked-for bank and year above the right page, because text chunks have
    no such line (experiments/tables_in_chunks/RESULTS.md). doc_id and page stay in the chunk's metadata.
    """
    head = [f"{report_label(table.doc_id)}, p.{table.page}"] if report_line else []
    title = table_title(table, paragraphs)
    if title:
        head.append(f"Table: {title}")
    names = [short_name(n) for n in table.column_names() if n]
    if names:
        head.append("Columns: " + " | ".join(names))
    head_text = "\n".join(head)
    head_size = count_tokens(head_text)
    header_cells = [Line(text=c.text, bbox=c.bbox) for c in table.cells
                    if c.row < table.header_row_count() and c.text and c.bbox]

    rows = [(t, cells) for t, cells in zip(row_texts(table), _row_cells(table)) if t.strip(" |")]
    groups: list[list[tuple[str, list[Line]]]] = [[]]
    size = head_size
    for text, cells in rows:
        n = count_tokens(text)
        if groups[-1] and size + n > max_tokens:
            groups.append([])
            size = head_size
        groups[-1].append((text, cells))
        size += n
    if not groups[-1]:
        groups = [[]]  # header-only table: still one chunk, so its words are searchable

    section = paragraphs[0].section if paragraphs else None
    return [
        Chunk(
            chunk_id=f"{table.doc_id}:p{table.page}:t{table.index}:c{i}", doc_id=table.doc_id, page=table.page,
            section=section, kind="table",
            text=head_text + ("\n" + "\n".join(t for t, _ in group) if group else ""),
            lines=header_cells + [ln for _, cells in group for ln in cells],
        )
        for i, group in enumerate(groups)
    ]


def report_table_chunks(tables: Iterable[Table], paragraphs: Iterable[Paragraph], max_tokens: int = 400,
                        report_line: bool = False) -> tuple[list[Chunk], list[Table]]:
    """Table chunks of one report, and the tables that got chunks (tables of contents are skipped)."""
    by_page: dict[int, list[Paragraph]] = {}
    for p in paragraphs:
        by_page.setdefault(p.page, []).append(p)
    chunks: list[Chunk] = []
    used: list[Table] = []
    for t in tables:
        if is_contents(t):
            continue
        used.append(t)
        chunks.extend(table_chunks(t, by_page.get(t.page, []), max_tokens, report_line))
    return chunks, used


def text_lines_outside(paragraphs: Iterable[Paragraph], tables: list[Table], threshold: float = 0.5) -> list[Paragraph]:
    """Paragraphs with the lines inside a table box removed (replace mode). Same rule as
    ``finsight.tables.text_outside_tables``: a line is inside when more than ``threshold`` of its box is.
    Paragraphs left without lines are dropped."""
    boxes: dict[int, list] = {}
    for t in tables:
        boxes.setdefault(t.page, []).append(t.bbox)
    out = []
    for p in paragraphs:
        page_boxes = boxes.get(p.page, [])
        lines = [ln for ln in p.lines if all(_overlap_ratio(ln.bbox, b) <= threshold for b in page_boxes)]
        if not lines:
            continue
        if len(lines) < len(p.lines):
            p = Paragraph(doc_id=p.doc_id, page=p.page, section=p.section,
                          text=" ".join(ln.text for ln in lines), lines=lines)
        out.append(p)
    return out
