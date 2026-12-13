"""Tests for finsight.table_chunks (tables built by hand, no Docling needed)."""

from finsight.extract import Line
from finsight.paragraphs import Paragraph
from finsight.table_chunks import (is_contents, report_label, report_table_chunks, short_name, table_chunks,
                                   table_title, text_lines_outside)
from finsight.tables import Cell, Table


def income_table(n_body_rows: int = 3) -> Table:
    cells = [Cell(0, 0, 1, 1, "€ million", [70, 200, 120, 210], is_column_header=True),
             Cell(0, 1, 1, 1, "2024", [400, 200, 430, 210], is_column_header=True),
             Cell(0, 2, 1, 1, "2023", [460, 200, 490, 210], is_column_header=True)]
    for r in range(1, n_body_rows + 1):
        y = 200 + 12 * r
        cells += [Cell(r, 0, 1, 1, f"Line item {r}", [70, y, 200, y + 9], is_row_header=True),
                  Cell(r, 1, 1, 1, f"{r},000", [400, y, 430, y + 9]),
                  Cell(r, 2, 1, 1, f"{r},500", [460, y, 490, y + 9])]
    return Table(doc_id="dz_bank_2024_annual_report", page=520, index=0, bbox=[66, 195, 528, 212 + 12 * n_body_rows],
                 n_rows=n_body_rows + 1, n_cols=3, cells=cells)


def para(text, bbox, page=520, section="Income statement"):
    return Paragraph(doc_id="dz_bank_2024_annual_report", page=page, section=section, text=text,
                     lines=[Line(text=text, bbox=bbox)])


TITLE = para("Income statement for the period January 1 to December 31, 2024", [66, 170, 400, 182])


def test_report_label():
    assert report_label("dz_bank_2024_annual_report") == "DZ BANK 2024 Annual Report"
    assert report_label("deutsche_bank_2023_annual_report") == "Deutsche Bank 2023 Annual Report"


def test_title_is_paragraph_just_above_table():
    far = para("Some text far above", [66, 50, 400, 60])
    below = para("Footnote under the table", [66, 300, 400, 310])
    assert table_title(income_table(), [far, TITLE, below]) == TITLE.text
    assert table_title(income_table(), [far]) is None  # more than 60 pt above


def test_chunk_text_has_header_and_rows_with_column_names():
    [chunk] = table_chunks(income_table(), [TITLE])
    lines = chunk.text.split("\n")
    assert lines[0] == "Table: " + TITLE.text
    assert lines[1] == "Columns: € million | 2024 | 2023"
    assert lines[2] == "Line item 1 | 2024: 1,000; 2023: 1,500"
    [labelled] = table_chunks(income_table(), [TITLE], report_line=True)
    assert labelled.text.split("\n")[0] == "DZ BANK 2024 Annual Report, p.520"
    assert chunk.kind == "table" and chunk.section == "Income statement"
    assert chunk.chunk_id == "dz_bank_2024_annual_report:p520:t0:c0"
    assert {ln.text for ln in chunk.lines} >= {"2024", "Line item 2", "2,000"}  # cells keep boxes


def test_long_table_is_split_between_rows_and_header_repeats():
    chunks = table_chunks(income_table(60), [TITLE], max_tokens=120)
    assert len(chunks) > 1
    assert all(c.text.startswith("Table: " + TITLE.text + "\nColumns:") for c in chunks)
    rows = [ln for c in chunks for ln in c.text.split("\n")[2:]]
    assert rows == [f"Line item {r} | 2024: {r},000; 2023: {r},500" for r in range(1, 61)]  # none lost, none split


def test_short_name_keeps_start_and_end():
    name = " ".join(f"w{i}" for i in range(30))
    assert short_name(name) == "w0 w1 w2 w3 w4 ... w23 w24 w25 w26 w27 w28 w29"
    assert short_name("Dec 31, 2024") == "Dec 31, 2024"


def contents_table() -> Table:
    titles = ["Business model", "Strategy", "Risk report", "Outlook", "Financial statements"]
    cells = []
    for r, t in enumerate(titles):
        cells += [Cell(r, 0, 1, 1, t, [70, 100 + 12 * r, 200, 109 + 12 * r]),
                  Cell(r, 1, 1, 1, str(10 + 7 * r), [400, 100 + 12 * r, 420, 109 + 12 * r])]
    return Table(doc_id="dz_bank_2024_annual_report", page=8, index=0, bbox=[66, 95, 430, 170],
                 n_rows=5, n_cols=2, cells=cells)


def test_contents_table_detected_and_skipped():
    assert is_contents(contents_table())
    assert not is_contents(income_table(5))
    chunks, used = report_table_chunks([contents_table(), income_table()], [TITLE])
    assert [t.page for t in used] == [520]
    assert {c.page for c in chunks} == {520}


def test_replace_mode_drops_lines_inside_used_tables_only():
    inside = para("Line item 1 1,000 1,500", [70, 212, 490, 221])
    contents_text = para("Strategy 17", [70, 112, 420, 121], page=8)
    kept = text_lines_outside([TITLE, inside, contents_text], [income_table()])
    assert [p.text for p in kept] == [TITLE.text, "Strategy 17"]
