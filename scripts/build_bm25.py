"""Build the BM25 keyword index for one chunk variant (tracker task 7).

  python scripts/build_bm25.py                 # s400_o0 (chosen chunks, D8)
  python scripts/build_bm25.py --variant s400_o50

Writes data/processed/bm25/<variant>/ (sparse weights, vocabulary, idf, chunk metadata). Takes a few seconds.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.bm25 import BM25Index  # noqa: E402
from finsight.chunks import read_chunks  # noqa: E402
from finsight.config import PROCESSED_DIR  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="s400_o0")
    args = ap.parse_args()
    paths = sorted((PROCESSED_DIR / "chunks" / args.variant).glob("*.jsonl"))
    if not paths:
        sys.exit(f"no chunks for {args.variant}; run scripts/build_chunks.py first")
    t0 = time.time()
    index = BM25Index.build(c for p in paths for c in read_chunks(p))
    out = PROCESSED_DIR / "bm25" / args.variant
    index.save(out)
    print(f"{len(index)} chunks, {len(index.vocab)} terms, {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
