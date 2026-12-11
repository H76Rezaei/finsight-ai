"""Cheap table-page detector over the task-4 extraction output.

A page is scored by how many of its lines are "number-like" (a figure, %, bracketed or dashed
negative, N/M, or a lone dash). Tables are mostly such lines; prose pages have few.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from finsight.extract import Page, read_jsonl  # noqa: E402

NUMBER_LIKE = re.compile(r"^[-–(]?\s?[€$]?\s?\d[\d,.]*\s?\)?\s?%?$|^[-–]$|^N/M$|^n\.a\.$", re.I)


def numeric_lines(page: Page) -> int:
    return sum(1 for b in page.blocks for ln in b.lines if NUMBER_LIKE.match(ln.text.strip()))


def score_corpus(pages_dir: Path = ROOT / "data/processed/pages") -> dict[tuple[str, int], int]:
    scores = {}
    for path in sorted(pages_dir.glob("*.jsonl")):
        for page in read_jsonl(path):
            scores[(page.doc_id, page.page)] = numeric_lines(page)
    return scores
