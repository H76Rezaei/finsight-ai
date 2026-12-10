"""Download the annual report PDFs listed in data/reports.json into data/raw/.

Each file is checked against the SHA-256 in the manifest, so every run uses
exactly the same documents. Files that are already present and valid are skipped.

Usage:
    python scripts/download_reports.py          # download missing reports
    python scripts/download_reports.py --check  # only verify files already in data/raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "data" / "reports.json"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
USER_AGENT = "Mozilla/5.0 (finsight-ai report downloader)"


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_valid(path: Path, expected_sha256: str) -> bool:
    return path.is_file() and sha256_of(path) == expected_sha256


def download(url: str, dest: Path) -> None:
    """Download to a temporary file first, so a failed download leaves no partial PDF."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    tmp.replace(dest)


def fetch_report(report: dict, raw_dir: Path = RAW_DIR, check_only: bool = False) -> str:
    """Return a status: 'ok', 'downloaded', 'missing' or 'checksum mismatch'."""
    dest = raw_dir / report["file"]
    if is_valid(dest, report["sha256"]):
        return "ok"
    if check_only:
        return "missing" if not dest.exists() else "checksum mismatch"
    download(report["url"], dest)
    if not is_valid(dest, report["sha256"]):
        return "checksum mismatch"
    return "downloaded"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify only, do not download")
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for report in load_manifest():
        try:
            status = fetch_report(report, check_only=args.check)
        except OSError as exc:  # network errors, HTTP errors
            status = f"failed ({exc})"
        if status not in ("ok", "downloaded"):
            failures += 1
        print(f"{status:>18}  {report['file']}")

    if failures:
        print(f"\n{failures} report(s) not OK. A checksum mismatch means the bank changed the file.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
