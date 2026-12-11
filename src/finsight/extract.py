"""Extract text from report PDFs, keeping the page and position of every piece.

For each PDF page we keep the text blocks (roughly paragraphs, or table regions)
in the order they appear in the PDF's content stream, and inside each block its
lines. Every block and line has a bounding box, so a later step can highlight
exactly the lines a chunk came from.

Coordinates
-----------
``bbox`` is ``[x0, y0, x1, y1]`` in PDF points (1/72 inch), with the origin at the
**top-left** of the page and y growing downwards (PyMuPDF's convention, which is
also what browser PDF viewers use). ``width`` and ``height`` of the page are stored
so boxes can be scaled to any rendered size. ``page`` is the 1-based PDF page
index, not the page number printed in the report.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

import pymupdf

BBox = list[float]


def _round_bbox(bbox) -> BBox:
    return [round(v, 2) for v in bbox]


@dataclass
class Line:
    text: str
    bbox: BBox


@dataclass
class Block:
    text: str
    bbox: BBox
    lines: list[Line] = field(default_factory=list)


@dataclass
class Page:
    doc_id: str
    page: int  # 1-based PDF page index
    width: float
    height: float
    blocks: list[Block] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Page":
        blocks = [
            Block(text=b["text"], bbox=b["bbox"], lines=[Line(**ln) for ln in b["lines"]])
            for b in d["blocks"]
        ]
        return cls(doc_id=d["doc_id"], page=d["page"], width=d["width"], height=d["height"], blocks=blocks)


def _line_text(line: dict) -> str:
    # Spans are runs of one font; the spaces between words are inside the span text,
    # so spans are joined without a separator.
    return "".join(span["text"] for span in line["spans"]).strip()


def extract_page(page: pymupdf.Page, doc_id: str) -> Page:
    """Return the text blocks of one page with their line boxes.

    Image blocks are skipped. Blocks and lines that contain only whitespace are dropped.
    The order is the PDF content-stream order (``sort=False``), which for these
    designed reports usually follows the reading order better than sorting by position.
    """
    data = page.get_text("dict", sort=False)
    blocks: list[Block] = []
    for raw in data["blocks"]:
        if raw.get("type") != 0:  # 1 = image
            continue
        lines = [
            Line(text=text, bbox=_round_bbox(ln["bbox"]))
            for ln in raw["lines"]
            if (text := _line_text(ln))
        ]
        if not lines:
            continue
        blocks.append(
            Block(text="\n".join(ln.text for ln in lines), bbox=_round_bbox(raw["bbox"]), lines=lines)
        )
    return Page(
        doc_id=doc_id,
        page=page.number + 1,
        width=round(page.rect.width, 2),
        height=round(page.rect.height, 2),
        blocks=blocks,
    )


def extract_pdf(pdf_path: Path, doc_id: str | None = None) -> Iterator[Page]:
    """Yield one Page per PDF page. ``doc_id`` defaults to the file name without extension."""
    doc_id = doc_id or pdf_path.stem
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            yield extract_page(page, doc_id)


def write_jsonl(pages: Iterator[Page], out_path: Path) -> int:
    """Write one JSON object per page. Returns the number of pages written."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(page.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[Page]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield Page.from_dict(json.loads(line))
