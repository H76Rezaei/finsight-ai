"""Check that Qdrant returns the same top 10 as exact numpy search, with and without a report filter.

  python experiments/vector_search/check_qdrant.py bge-small-en --variant s400_o0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "chunking"))

from compare import load_evidence, load_questions, load_variant  # noqa: E402
from finsight.embed import MODELS, VectorCache, encode_queries, load_model  # noqa: E402
from finsight.vector_store import collection_name, open_client, search  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--variant", default="s400_o0")
    args = ap.parse_args()
    spec = MODELS[args.model]
    chunks = load_variant(args.variant)
    matrix = VectorCache(spec).matrix([c.text for c in chunks])
    model = load_model(spec)
    de = {q: t for q, t in json.loads((ROOT / "eval" / "questions_de.json").read_text()).items() if q[0] != "_"}
    evidence = load_evidence()
    client = open_client()
    name = collection_name(args.variant, args.model)
    same = total = 0
    for lang, qs in (("en", load_questions()), ("de", de)):
        qv = encode_queries(model, spec, list(qs.values()))
        for j, q in enumerate(qs):
            docs = sorted({d for d, _ in evidence[q]})
            for flt in (None, docs):
                sims = matrix @ qv[j]
                idx = [i for i in np.argsort(-sims, kind="stable") if flt is None or chunks[i].doc_id in flt][:10]
                exact = [chunks[i].chunk_id for i in idx]
                got = [p.payload["chunk_id"] for p in search(client, name, qv[j], 10, flt)]
                total += 1
                same += exact == got
                if exact != got:
                    print(f"DIFF {lang} q{q} filter={bool(flt)}: {len(set(exact) & set(got))}/10 shared")
    print(f"{same}/{total} queries: Qdrant top 10 identical to exact search")


if __name__ == "__main__":
    main()
