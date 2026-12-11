"""Render a PDF page with the extracted block and line boxes drawn on top, to check extraction by eye.

Blocks are red, lines are blue, and each block is labelled with its index in the extraction order.

Usage:
    python scripts/preview_boxes.py commerzbank_2024_annual_report.pdf 319
    -> data/processed/preview/commerzbank_2024_annual_report_p319.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pymupdf  # noqa: E402

from finsight.config import PROCESSED_DIR, RAW_DIR  # noqa: E402
from finsight.extract import extract_page  # noqa: E402

RED, BLUE = (0.85, 0.1, 0.1), (0.1, 0.3, 0.9)


def render(pdf_path: Path, page_no: int, out_path: Path, zoom: float = 2.0) -> Path:
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_no - 1]
        extracted = extract_page(page, pdf_path.stem)
        for i, block in enumerate(extracted.blocks):
            for line in block.lines:
                page.draw_rect(pymupdf.Rect(line.bbox), color=BLUE, width=0.4)
            rect = pymupdf.Rect(block.bbox)
            page.draw_rect(rect, color=RED, width=0.8)
            page.insert_text((rect.x0, rect.y0 - 1), str(i), fontsize=6, color=RED)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", help="PDF file name in data/raw")
    parser.add_argument("page", type=int, help="1-based PDF page index")
    args = parser.parse_args()
    pdf = RAW_DIR / args.file
    out = PROCESSED_DIR / "preview" / f"{pdf.stem}_p{args.page}.png"
    print(render(pdf, args.page, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
