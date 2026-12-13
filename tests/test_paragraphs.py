"""Tests for finsight.paragraphs on small hand-built pages (shapes copied from real report pages)."""

from finsight.extract import Block, Line, Page
from finsight.paragraphs import lines_text, merge_line_blocks, report_paragraphs

H = 842.0  # A4 height in points


def line(text, x0, y0, x1=298.0, h=8.0):
    return Line(text=text, bbox=[x0, y0, x1, y0 + h])


def block(*lines):
    return Block(text="\n".join(ln.text for ln in lines), bbox=[
        min(ln.bbox[0] for ln in lines), min(ln.bbox[1] for ln in lines),
        max(ln.bbox[2] for ln in lines), max(ln.bbox[3] for ln in lines)], lines=list(lines))


def page(doc_id, number, blocks):
    return Page(doc_id=doc_id, page=number, width=595.0, height=H, blocks=blocks)


# --- repeated text and running headers (D3) ---------------------------------------------------

def test_repeated_footer_is_removed_but_repeated_number_mid_page_is_kept():
    pages = []
    for n in range(1, 11):
        pages.append(page("ing_2024_annual_report", n, [
            block(line("Contents", 40, 23), line("Risk management", 200, 23)),  # menu, top strip
            block(line(f"Body text of page {n}.", 57, 300)),
            block(line("2024", 57, 400, 80)),  # chart axis label: repeats, but mid-page
            block(line("ING Group Annual Report 2024", 38, 800), line(str(n), 500, 800)),  # footer
        ]))
    removed = []
    paras = report_paragraphs(pages, removed)
    texts = [p.text for p in paras]
    assert "Contents Risk management" not in texts
    assert not any("ING Group Annual Report" in t for t in texts)
    assert texts.count("2024") == 10  # kept on every page
    assert {r.reason for r in removed} <= {"repeated", "header"}
    assert all(r.bbox[1] < 0.1 * H or r.bbox[1] > 0.9 * H for r in removed)


def test_running_header_becomes_section_without_bank_name():
    sections = ["Consolidated Statement of Cash Flows"] * 3 + ["Risks and Opportunities"] * 3
    pages = [
        page("deutsche_bank_2024_annual_report", n + 1, [
            block(line("Deutsche Bank", 64, 28), line(s, 64, 34), line("Annual Report 2024", 64, 40)),
            block(line("Net cash provided by operating activities", 64, 300)),
        ])
        for n, s in enumerate(sections)
    ]
    removed = []
    paras = report_paragraphs(pages, removed)
    assert [p.section for p in paras] == sections
    assert all("Deutsche Bank" not in p.text and "Annual Report" not in p.text for p in paras)
    assert [r.reason for r in removed] == ["header"] * 6


def test_ing_breadcrumb_becomes_section():
    p = page("ing_2024_annual_report", 28, [
        block(line("> Our financial performance", 40, 48)),
        block(line("Total income increased.", 57, 300)),
    ])
    paras = report_paragraphs([p])
    assert [(x.section, x.text) for x in paras] == [("Our financial performance", "Total income increased.")]


def test_commerzbank_chapter_menu_is_removed():
    p = page("commerzbank_2024_annual_report", 319, [
        block(line("302 Basis of the Commerzbank Group", 56, 32), line("309 Economic report", 56, 41)),
        block(line("In the 2024 financial year, our income grew.", 68, 140)),
    ])
    removed = []
    paras = report_paragraphs([p], removed)
    assert [x.text for x in paras] == ["In the 2024 financial year, our income grew."]
    assert [r.reason for r in removed] == ["menu"]


# --- paragraph rebuilding (D5) ------------------------------------------------------------------

def texts(groups):
    return [lines_text(g) for g in groups]


def test_one_line_blocks_merge_and_indent_or_gap_starts_a_new_paragraph():
    # CBK 2024 p.319: first line indented (x=68), body lines at x=57, ~13 pt line pitch.
    blocks = [
        block(line("In the 2024 financial year, our income", 68, 140)),
        block(line("grew by around 6% to €11.1bn.", 57, 153)),
        block(line("It is encouraging that the risk result", 68, 166)),  # indented -> new
        block(line("remained moderate.", 57, 179)),
        block(line("After a big gap a new paragraph", 57, 260)),  # gap -> new
    ]
    assert texts(merge_line_blocks(blocks)) == [
        "In the 2024 financial year, our income\ngrew by around 6% to €11.1bn.",
        "It is encouraging that the risk result\nremained moderate.",
        "After a big gap a new paragraph",
    ]


def test_heading_with_other_font_size_is_not_merged():
    blocks = [
        block(line("as a whole.", 57, 300)),
        block(line("Anticipated liquidity trends", 57, 312, 194, h=10)),
        block(line("The Bank's liquidity position remains strong", 57, 326)),
    ]
    assert len(merge_line_blocks(blocks)) == 3


def test_unfinished_paragraph_continues_at_top_of_next_column():
    blocks = [
        block(line("Top of left column.", 57, 140)),
        block(line("In the segment, we also selectively", 68, 153)),
        block(line("transaction options. We also selectively", 57, 166)),
        block(line("expanded our asset management services", 313, 140, 555)),  # top of right column
        block(line("and extended our offering.", 313, 153, 555)),
    ]
    groups = texts(merge_line_blocks(blocks))
    assert groups[-1].endswith("We also selectively\nexpanded our asset management services\nand extended our offering.")


def test_finished_paragraph_or_pull_quote_does_not_continue():
    finished = [
        block(line("Top of left column", 68, 140)),
        block(line("ends with a full stop.", 57, 153)),
        block(line("New paragraph at top of the right column", 313, 140, 555)),
        block(line("continues here.", 313, 153, 555)),
    ]
    assert len(merge_line_blocks(finished)) == 2

    pull_quote = [
        block(line("Top of left column", 68, 140)),
        block(line("ends without a stop and", 57, 153)),
        block(line("All our targets have been exceeded", 124, 253, 232)),  # quote, mid-page
    ]
    assert len(merge_line_blocks(pull_quote)) == 2


def test_multi_line_blocks_are_kept_as_they_are():
    table = block(line("Cost/income ratio (%)", 47, 548), line("65.4", 300, 556, 320), line("44.5", 350, 556, 370))
    blocks = [block(line("Text before the table", 57, 500)), table]
    groups = merge_line_blocks(blocks)
    assert len(groups) == 2 and groups[1] == table.lines


def test_words_split_into_lines_on_the_same_height_are_joined_and_boxes_kept():
    words = [line(w, 57 + 40 * i, 447, 57 + 40 * i + 35) for i, w in enumerate(["secondary", "effects", "resulting"])]
    p = page("commerzbank_2024_annual_report", 319, [block(*words), block(line("from crises.", 57, 460))])
    (para,) = report_paragraphs([p])
    assert para.text == "secondary effects resulting\nfrom crises."
    assert para.lines[:3] == words  # original lines and boxes unchanged
