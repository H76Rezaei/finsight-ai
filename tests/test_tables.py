"""Tests for finsight.tables that do not need Docling installed (tables are built by hand)."""

import pytest

from finsight.extract import Block, Line, Page
from finsight.tables import Cell, Table, read_tables, text_outside_tables, write_tables


def make_table() -> Table:
    # Two header rows: "2024 change" spans two columns on row 0; row 1 splits it into "in € m." and "in %".
    c = Cell
    cells = [
        c(0, 0, 2, 1, "in € m.", [10, 10, 50, 30], is_column_header=True),
        c(0, 1, 2, 1, "2024", [60, 10, 90, 30], is_column_header=True),
        c(0, 2, 1, 2, "2024 change", [100, 10, 180, 20], is_column_header=True),
        c(1, 2, 1, 1, "in € m.", [100, 20, 140, 30], is_column_header=True),
        c(1, 3, 1, 1, "in %", [140, 20, 180, 30], is_column_header=True),
        c(2, 0, 1, 1, "Net interest income", [10, 40, 50, 50], is_row_header=True),
        c(2, 1, 1, 1, "13,065", [60, 40, 90, 50]),
        c(2, 2, 1, 1, "(536)", [100, 40, 140, 50]),
        c(2, 3, 1, 1, "(4)", [140, 40, 180, 50]),
        c(3, 0, 1, 1, "Interest income", [10, 55, 50, 65], is_row_header=True),
        c(3, 1, 1, 1, "15,716", [60, 55, 90, 65]),
    ]
    return Table(doc_id="db", page=44, index=0, bbox=[10, 10, 180, 65], n_rows=4, n_cols=4, cells=cells)


def test_header_rows_and_column_names():
    t = make_table()
    assert t.header_row_count() == 2
    assert t.column_names() == ["in € m.", "2024", "2024 change - in € m.", "2024 change - in %"]


def test_empty_cells_stay_empty_in_the_grid():
    grid = make_table().grid()
    assert grid[3] == ["Interest income", "15,716", "", ""]


def test_row_texts_keep_value_with_row_and_column():
    rows = make_table().row_texts()
    assert rows[0] == "Net interest income | 2024: 13,065; 2024 change - in € m.: (536); 2024 change - in %: (4)"
    assert rows[1] == "Interest income | 2024: 15,716"


def test_markdown_has_one_header_line():
    md = make_table().to_markdown().splitlines()
    assert md[0] == "| in € m. | 2024 | 2024 change - in € m. | 2024 change - in % |"
    assert md[2] == "| Net interest income | 13,065 | (536) | (4) |"
    assert len(md) == 4


def test_jsonl_round_trip(tmp_path):
    t = make_table()
    path = tmp_path / "tables.jsonl"
    assert write_tables([t], path) == 1
    assert list(read_tables(path)) == [t]


def test_text_outside_tables_drops_table_lines_and_keeps_the_rest():
    table_line = Line("13,065", [60, 40, 90, 50])
    title = Line("Results of operations", [10, 0, 120, 8])
    footnote = Line("N/M – Not meaningful", [10, 70, 100, 78])
    page = Page("db", 44, 595, 842, blocks=[
        Block("Results of operations", [10, 0, 120, 8], [title]),
        Block("13,065\nN/M – Not meaningful", [10, 40, 100, 78], [table_line, footnote]),
    ])
    kept = text_outside_tables(page, [make_table()])
    assert [b.text for b in kept] == ["Results of operations", "N/M – Not meaningful"]
    assert kept[1].bbox == footnote.bbox  # block box shrunk to the lines that remain


def test_docling_bottom_left_box_is_converted_to_top_left():
    pytest.importorskip("docling_core")
    from docling_core.types.doc import BoundingBox, CoordOrigin

    from finsight.tables import _box

    # Docling gave this table box for CBK 2024 p.494 (page height 842).
    b = BoundingBox(l=41.47, t=707.02, r=541.42, b=273.91, coord_origin=CoordOrigin.BOTTOMLEFT)
    assert _box(b, 842) == [41.47, 134.98, 541.42, 568.09]
