"""Run PyMuPDF's own table finder (page.find_tables) on the test tables.

Not one of the two tools asked for, but it is the cheapest option because PyMuPDF is
already our extractor. Output: experiments/tables/out/pymupdf_<case>_<strategy>.md
"""

import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from cases import CASES  # noqa: E402

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
for case in CASES:
    with pymupdf.open(ROOT / "data/raw" / case["file"]) as doc:
        page = doc[case["page"] - 1]
        for strategy in ("lines", "text"):
            tabs = page.find_tables(strategy=strategy).tables
            text = f"# {case['id']} p.{case['page']} pymupdf find_tables strategy={strategy}: {len(tabs)} table(s)\n\n"
            text += "\n\n".join(t.to_markdown() for t in tabs)
            (OUT / f"pymupdf_{case['id']}_{strategy}.md").write_text(text + "\n", encoding="utf-8")
            print(case["id"], strategy, [(t.row_count, t.col_count) for t in tabs])
