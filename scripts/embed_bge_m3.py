"""Embed chunks with bge-m3, dense + sparse in one pass, resumably (tracker task 8).

  python scripts/embed_bge_m3.py --variant s400_o0 --budget-min 25

Re-run the same command to continue after a crash or a time budget stop. Dense vectors go to the same cache
as task 6 (scripts/embed_chunks.py bge-m3), sparse vectors to data/processed/embeddings/BAAI__bge-m3__sparse.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.bge_m3 import SPEC, BgeM3, SparseCache, fill_caches  # noqa: E402
from finsight.chunks import read_chunks  # noqa: E402
from finsight.embed import VectorCache  # noqa: E402

CHUNKS = ROOT / "data" / "processed" / "chunks"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="s400_o0")
    ap.add_argument("--budget-min", type=float, default=None, help="stop cleanly after this many minutes")
    args = ap.parse_args()

    texts = [c.text for p in sorted((CHUNKS / args.variant).glob("*.jsonl")) for c in read_chunks(p)]
    dense, sparse = VectorCache(SPEC), SparseCache()
    left = fill_caches(BgeM3(), dense, sparse, texts,
                       time_budget_s=args.budget_min * 60 if args.budget_min else None)
    print("DONE" if not left else f"STOPPED, {left} left; run again to continue")


if __name__ == "__main__":
    main()
