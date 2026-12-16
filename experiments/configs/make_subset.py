"""Pick the 55 golden items for the judged task-13 runs (half of 110, chosen by the project owner).

Stratified and seeded: half of the English items of every question type (96 -> 48) and half of the German
versions (14 -> 7). Writes eval/subset_55.json as [id, lang] pairs.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from finsight.golden import load_golden  # noqa: E402

SEED = 13


def main() -> None:
    rng = random.Random(SEED)
    items = load_golden()
    by_type = defaultdict(list)
    for it in items:
        by_type[it.type].append(it.id)
    picked = []
    for t in sorted(by_type):
        ids = sorted(by_type[t])
        picked += [[i, "en"] for i in sorted(rng.sample(ids, len(ids) // 2))]
    de = sorted(it.id for it in items if it.question_de)
    picked += [[i, "de"] for i in sorted(rng.sample(de, len(de) // 2))]
    out = ROOT / "eval" / "subset_55.json"
    out.write_text(json.dumps(picked, indent=0) + "\n")
    print(f"{len(picked)} items -> {out}")


if __name__ == "__main__":
    main()
