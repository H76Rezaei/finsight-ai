"""Load cached chunk vectors into Qdrant (tracker task 6).

  python scripts/build_index.py qwen3-0.6b --variant s400_o0
Needs the vectors from scripts/embed_chunks.py for the same model and variant.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.chunks import read_chunks  # noqa: E402
from finsight.embed import MODELS, VectorCache  # noqa: E402
from finsight.vector_store import build_collection, collection_name, open_client  # noqa: E402

CHUNKS = ROOT / "data" / "processed" / "chunks"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--variant", default="s400_o0")
    args = ap.parse_args()

    chunks = [c for p in sorted((CHUNKS / args.variant).glob("*.jsonl")) for c in read_chunks(p)]
    cache = VectorCache(MODELS[args.model])
    missing = cache.missing([c.text for c in chunks])
    if missing:
        sys.exit(f"{len(missing)} chunks have no vector yet. Run scripts/embed_chunks.py {args.model} first.")
    name = collection_name(args.variant, args.model)
    t0 = time.time()
    client = open_client()
    build_collection(client, name, chunks, cache.matrix([c.text for c in chunks]))
    print(f"{name}: {client.count(name).count} points in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
