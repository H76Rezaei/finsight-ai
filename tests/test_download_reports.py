import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_reports", ROOT / "scripts" / "download_reports.py")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def test_manifest_is_complete():
    reports = dl.load_manifest()
    assert len(reports) == 8
    files = [r["file"] for r in reports]
    assert len(set(files)) == len(files)
    for r in reports:
        assert r["url"].startswith("https://")
        assert r["file"].endswith(".pdf")
        assert len(r["sha256"]) == 64


def test_valid_file_is_not_downloaded(tmp_path, monkeypatch):
    content = b"%PDF-1.7 test"
    (tmp_path / "a.pdf").write_bytes(content)
    report = {"file": "a.pdf", "url": "https://example.invalid/a.pdf",
              "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setattr(dl, "download", lambda *a: (_ for _ in ()).throw(AssertionError("no download")))
    assert dl.fetch_report(report, raw_dir=tmp_path) == "ok"


def test_changed_file_is_reported(tmp_path, monkeypatch):
    report = {"file": "a.pdf", "url": "https://example.invalid/a.pdf",
              "sha256": hashlib.sha256(b"original").hexdigest()}
    monkeypatch.setattr(dl, "download", lambda url, dest: dest.write_bytes(b"changed"))
    assert dl.fetch_report(report, raw_dir=tmp_path) == "checksum mismatch"


def test_check_only_reports_missing(tmp_path):
    report = {"file": "a.pdf", "url": "https://example.invalid/a.pdf", "sha256": "0" * 64}
    assert dl.fetch_report(report, raw_dir=tmp_path, check_only=True) == "missing"
