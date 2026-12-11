"""Run pdfplumber table detection on the test tables and print/save what it finds.

Two settings are tried: "lines" (default: cells from drawn ruling lines) and
"text" (cells from how words line up). Output: experiments/tables/out/pdfplumber_<case>_<strategy>.md
"""

import sys
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from cases import CASES  # noqa: E402

OUT = Path(__file__).parent / "out"
STRATEGIES = {
    "lines": {},
    "text": {"vertical_strategy": "text", "horizontal_strategy": "text"},
}


def to_md(table):
    rows = [[(c or "").replace("\n", " ") for c in row] for row in table]
    width = max(len(r) for r in rows)
    lines = []
    for i, r in enumerate(rows):
        r = r + [""] * (width - len(r))
        lines.append("| " + " | ".join(r) + " |")
        if i == 0:
            lines.append("|" + "---|" * width)
    return "\n".join(lines)


OUT.mkdir(exist_ok=True)
for case in CASES:
    with pdfplumber.open(ROOT / "data/raw" / case["file"]) as pdf:
        page = pdf.pages[case["page"] - 1]
        for name, settings in STRATEGIES.items():
            tables = page.extract_tables(settings)
            text = f"# {case['id']} p.{case['page']} pdfplumber strategy={name}: {len(tables)} table(s)\n\n"
            text += "\n\n".join(to_md(t) for t in tables)
            (OUT / f"pdfplumber_{case['id']}_{name}.md").write_text(text + "\n", encoding="utf-8")
            print(case["id"], name, [(len(t), max(len(r) for r in t)) for t in tables])
