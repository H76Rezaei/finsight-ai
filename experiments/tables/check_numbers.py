"""Check that every number Docling put in a table cell really appears on the PDF page.

Catches invented or garbled numbers. It does not check that a number is in the right cell.
"""

import collections
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from cases import CASES  # noqa: E402

NUM = re.compile(r"^[-(]?[\d][\d,.]*\)?%?$")


def norm(tok: str) -> str:
    return tok.replace("–", "-").replace(" ", "")


for case in CASES:
    page_text = pymupdf.open(ROOT / "data/raw" / case["file"])[case["page"] - 1].get_text()
    # numbers on the page; "– 166" is written with a space, so join a lone dash with the next token
    page_text = re.sub(r"[-–] +(?=\d)", "-", page_text)
    page_nums = collections.Counter(norm(t) for t in page_text.split() if NUM.match(norm(t)))
    md = (Path(__file__).parent / "out" / f"docling_{case['id']}.md").read_text(encoding="utf-8")
    cells = [norm(c) for line in md.splitlines() if line.startswith("|") and not line.startswith("|--")
             for c in line.strip().strip("|").split("|")]
    nums = collections.Counter(c for c in cells if NUM.match(c))
    missing = {n: k for n, k in nums.items() if page_nums[n] < k}
    print(f"{case['id']:14s} numeric cells: {sum(nums.values()):3d}  not on page: {missing or 'none'}")
