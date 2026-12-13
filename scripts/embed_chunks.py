"""Embed the chunks of both variants with one model, resumably (tracker task 6).

  python scripts/embed_chunks.py qwen3-0.6b                      # both variants
  python scripts/embed_chunks.py bge-m3 --variants s400_o0 --budget-min 9

Re-run the same command to continue after a crash or a time budget stop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.chunks import read_chunks  # noqa: E402
from finsight.embed import MODELS, VectorCache, fill_cache, load_model  # noqa: E402

CHUNKS = ROOT / "data" / "processed" / "chunks"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--variants", nargs="+", default=["s400_o0", "s400_o50"])
    ap.add_argument("--budget-min", type=float, default=None, help="stop cleanly after this many minutes")
    args = ap.parse_args()

    texts = [c.text for v in args.variants for p in sorted((CHUNKS / v).glob("*.jsonl")) for c in read_chunks(p)]
    spec = MODELS[args.model]
    cache = VectorCache(spec)
    todo = len(cache.missing(texts))
    print(f"{spec.name}: {len(texts)} chunks, {todo} unique texts still to embed")
    if not todo:
        return
    left = fill_cache(load_model(spec), cache, texts,
                      time_budget_s=args.budget_min * 60 if args.budget_min else None)
    print("DONE" if not left else f"STOPPED, {left} left; run again to continue")


if __name__ == "__main__":
    main()
