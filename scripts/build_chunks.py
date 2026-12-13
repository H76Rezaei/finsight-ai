"""Build chunks for every report from the clean paragraphs (tracker task 5).

Reads  data/processed/paragraphs/<report>.jsonl   (from scripts/build_paragraphs.py)
Writes data/processed/chunks/<variant>/<report>.jsonl

Variants (chosen by the project owner): ~400 tokens per chunk, without and with a ~50-token overlap.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.chunks import count_tokens, report_chunks, write_chunks  # noqa: E402
from finsight.paragraphs import read_paragraphs  # noqa: E402

PARAGRAPHS = ROOT / "data" / "processed" / "paragraphs"
OUT = ROOT / "data" / "processed" / "chunks"

VARIANTS = {"s400_o0": (400, 0), "s400_o50": (400, 50)}


def main() -> None:
    files = sorted(PARAGRAPHS.glob("*.jsonl"))
    if not files:
        sys.exit(f"No paragraphs in {PARAGRAPHS}. Run scripts/build_paragraphs.py first.")
    for name, (size, overlap) in VARIANTS.items():
        sizes: list[int] = []
        total = 0
        for path in files:
            chunks = report_chunks(read_paragraphs(path), size, overlap)
            total += write_chunks(chunks, OUT / name / path.name)
            sizes += [count_tokens(c.text) for c in chunks]
        sizes.sort()
        print(f"{name}: {total} chunks, tokens median {statistics.median(sizes):.0f}, "
              f"p10 {sizes[len(sizes) // 10]}, p90 {sizes[9 * len(sizes) // 10]}, max {sizes[-1]}")


if __name__ == "__main__":
    main()
