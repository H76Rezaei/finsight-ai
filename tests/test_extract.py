"""Tests for finsight.extract on a small PDF generated in the test, so no report download is needed."""

from pathlib import Path

import pymupdf
import pytest

from finsight.extract import extract_pdf, read_jsonl, write_jsonl


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 100), "Net interest income rose.", fontsize=11)
    p1.insert_text((72, 114), "Second line of the paragraph.", fontsize=11)
    p1.insert_text((72, 400), "Total income 22,615", fontsize=11)
    doc.new_page(width=595, height=842)  # empty page
    p3 = doc.new_page(width=1080, height=607)  # landscape, like ING
    p3.insert_text((600, 300), "Right-hand column", fontsize=11)
    doc.save(path)
    doc.close()
    return path


def test_one_page_per_pdf_page_with_1_based_numbers(sample_pdf):
    pages = list(extract_pdf(sample_pdf))
    assert [p.page for p in pages] == [1, 2, 3]
    assert all(p.doc_id == "sample" for p in pages)
    assert pages[1].blocks == []  # empty page kept, with no blocks


def test_page_size_is_stored(sample_pdf):
    pages = list(extract_pdf(sample_pdf))
    assert (pages[0].width, pages[0].height) == (595, 842)
    assert (pages[2].width, pages[2].height) == (1080, 607)


def test_text_and_line_order(sample_pdf):
    page = next(extract_pdf(sample_pdf))
    lines = [ln.text for b in page.blocks for ln in b.lines]
    assert lines == ["Net interest income rose.", "Second line of the paragraph.", "Total income 22,615"]
    assert "Total income 22,615" in page.text


def test_boxes_are_top_left_origin_and_contain_their_lines(sample_pdf):
    pages = list(extract_pdf(sample_pdf))
    for page in pages:
        for block in page.blocks:
            bx0, by0, bx1, by1 = block.bbox
            assert 0 <= bx0 < bx1 <= page.width and 0 <= by0 < by1 <= page.height
            for line in block.lines:
                x0, y0, x1, y1 = line.bbox
                assert bx0 - 0.01 <= x0 and y0 >= by0 - 0.01 and x1 <= bx1 + 0.01 and y1 <= by1 + 0.01
    # Text inserted at baseline y=400 must have a box around y=400 (y grows downwards).
    total = next(ln for b in pages[0].blocks for ln in b.lines if ln.text.startswith("Total income"))
    assert total.bbox[1] < 400 < total.bbox[3] + 5
    assert total.bbox[0] == pytest.approx(72, abs=1)
    # On the landscape page the text starts at x=600.
    assert pages[2].blocks[0].bbox[0] == pytest.approx(600, abs=1)


def test_jsonl_round_trip(sample_pdf, tmp_path):
    pages = list(extract_pdf(sample_pdf))
    out = tmp_path / "out" / "sample.jsonl"
    assert write_jsonl(iter(pages), out) == 3
    assert list(read_jsonl(out)) == pages
