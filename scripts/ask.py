"""Ask one question from the command line (tracker task 9).

  python scripts/ask.py "What was Commerzbank's CET1 ratio at the end of 2024?" --bank Commerzbank --year 2024
  python scripts/ask.py "Wie hoch war die CET1-Quote der Commerzbank Ende 2024?" --bank Commerzbank --no-bm25

Needs FINSIGHT_ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY) and the indexes from build_bm25.py / build_index.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.generate import format_answer  # noqa: E402
from finsight.rag import RagPipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--bank", action="append", help="limit to a bank (repeatable)")
    ap.add_argument("--year", action="append", type=int, help="limit to a fiscal year (repeatable)")
    ap.add_argument("--no-bm25", action="store_true", help="dense search only (question not in English, D11)")
    ap.add_argument("-k", type=int, default=10, help="chunks given to the LLM")
    ap.add_argument("--no-rerank", action="store_true", help="skip the reranker (hybrid order, as in task 9)")
    args = ap.parse_args()
    rag = RagPipeline.open_default(k=args.k, reranker=None if args.no_rerank else "bge")
    ans = rag.answer(args.question, banks=args.bank, years=args.year, use_bm25=not args.no_bm25)
    print(format_answer(ans))
    print(f"\n{ans.model}, {ans.input_tokens} in / {ans.output_tokens} out tokens, {ans.seconds} s")


if __name__ == "__main__":
    main()
