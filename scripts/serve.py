"""Start the HTTP API (tracker task 20).

  python scripts/serve.py --bank Commerzbank        # or set FINSIGHT_BANK in the environment / .env
  curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "What was the CET1 ratio at the end of 2024?"}'

Then open http://127.0.0.1:8000/docs. Needs FINSIGHT_ANTHROPIC_API_KEY and the indexes from build_bm25.py /
build_index.py (variant s400_o0_tables_nolabel).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", help="bank whose reports are searched (default: FINSIGHT_BANK)")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.bank:
        os.environ["FINSIGHT_BANK"] = args.bank
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import uvicorn
    # One worker: the in-process Qdrant folder can only be opened by one process.
    uvicorn.run("finsight.api:app", host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
