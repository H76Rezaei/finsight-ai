"""Build clean paragraphs for every extracted report (tracker task 5, step 1).

Reads  data/processed/pages/<report>.jsonl   (from scripts/extract_text.py)
Writes data/processed/paragraphs/<report>.jsonl   one paragraph per line, with its lines and boxes
       data/processed/removed/<report>.tsv        every block left out of the text, and why

Prints per report: pages, blocks, paragraphs, removed blocks, and how many removed blocks lie
in the body of the page (must be 0: only page edges are cleaned).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.extract import read_jsonl  # noqa: E402
from finsight.paragraphs import EDGE_SHARE, Removed, report_paragraphs, write_paragraphs  # noqa: E402

PAGES = ROOT / "data" / "processed" / "pages"
OUT = ROOT / "data" / "processed" / "paragraphs"
REMOVED = ROOT / "data" / "processed" / "removed"


def main() -> None:
    files = sorted(PAGES.glob("*.jsonl"))
    if not files:
        sys.exit(f"No extracted pages in {PAGES}. Run scripts/extract_text.py first.")
    REMOVED.mkdir(parents=True, exist_ok=True)
    print(f"{'report':32} {'pages':>5} {'blocks':>7} {'paras':>6} {'removed':>7} {'mid-page':>8}")
    for path in files:
        pages = list(read_jsonl(path))
        heights = {p.page: p.height for p in pages}
        removed: list[Removed] = []
        paragraphs = report_paragraphs(pages, removed)
        write_paragraphs(paragraphs, OUT / path.name)
        mid = [r for r in removed if r.reason == "repeated"
               and EDGE_SHARE * heights[r.page] < r.bbox[3] and r.bbox[1] < (1 - EDGE_SHARE) * heights[r.page]]
        with (REMOVED / f"{path.stem}.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["page", "reason", "text"])
            for r in removed:
                w.writerow([r.page, r.reason, " | ".join(r.text.splitlines())])
        n_blocks = sum(len(p.blocks) for p in pages)
        print(f"{path.stem:32} {len(pages):5} {n_blocks:7} {len(paragraphs):6} {len(removed):7} {len(mid):8}")


if __name__ == "__main__":
    main()
