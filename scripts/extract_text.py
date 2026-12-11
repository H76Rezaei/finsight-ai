"""Extract text with page numbers and bounding boxes from the PDFs in data/raw/.

Writes, per report:
    data/processed/pages/<report>.jsonl  one JSON object per PDF page (blocks, lines, boxes)
    data/processed/text/<report>.txt     plain text with "=== page N ===" separators, for reading

Usage:
    python scripts/extract_text.py                 # all PDFs in data/raw
    python scripts/extract_text.py ing_2024_annual_report.pdf
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from finsight.config import PROCESSED_DIR, RAW_DIR  # noqa: E402
from finsight.extract import extract_pdf, read_jsonl, write_jsonl  # noqa: E402


def write_text(jsonl_path: Path, txt_path: Path) -> None:
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with txt_path.open("w", encoding="utf-8") as f:
        for page in read_jsonl(jsonl_path):
            f.write(f"=== page {page.page} ===\n{page.text}\n\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="PDF file names in data/raw (default: all)")
    args = parser.parse_args()

    pdfs = [RAW_DIR / name for name in args.files] if args.files else sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {RAW_DIR}. Run scripts/download_reports.py first.")
        return 1

    for pdf in pdfs:
        start = time.perf_counter()
        jsonl_path = PROCESSED_DIR / "pages" / f"{pdf.stem}.jsonl"
        n = write_jsonl(extract_pdf(pdf), jsonl_path)
        write_text(jsonl_path, PROCESSED_DIR / "text" / f"{pdf.stem}.txt")
        print(f"{pdf.name:45s} {n:4d} pages  {time.perf_counter() - start:5.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
