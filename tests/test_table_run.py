"""Resume behaviour of the table batch run, with a stand-in for Docling."""

import json
from pathlib import Path

from finsight.table_run import load_progress, run_report
from finsight.tables import Cell, Table, read_tables


def fake_table(doc_id: str, page: int) -> Table:
    return Table(doc_id, page, 0, [0, 0, 10, 10], 1, 1, [Cell(0, 0, 1, 1, f"p{page}", [0, 0, 10, 10])])


class FakeDocling:
    """Returns one table per even page; can be told to crash at a page, or fail once on a page."""

    def __init__(self, crash_at=None, fail_once=()):
        self.crash_at, self.fail_once, self.calls = crash_at, set(fail_once), []

    def __call__(self, pdf_path: Path, page: int):
        self.calls.append(page)
        if page == self.crash_at:
            raise KeyboardInterrupt  # like Ctrl+C or a killed process: not caught by the runner
        if page in self.fail_once:
            self.fail_once.discard(page)
            raise RuntimeError("model error")
        return [fake_table(pdf_path.stem, page)] if page % 2 == 0 else []


PDF = Path("report.pdf")


def test_resume_after_crash_skips_finished_pages(tmp_path):
    first = FakeDocling(crash_at=4)
    try:
        run_report(PDF, 6, tmp_path, first, log=lambda m: None)
    except KeyboardInterrupt:
        pass
    assert set(load_progress(tmp_path / "report.progress.jsonl")) == {1, 2, 3}
    assert not (tmp_path / "report.jsonl").exists()  # no final file while incomplete

    second = FakeDocling()
    summary = run_report(PDF, 6, tmp_path, second, log=lambda m: None)
    assert second.calls == [4, 5, 6]  # pages 1-3 were not redone
    assert summary["complete"] and summary["tables"] == 3
    assert [t.page for t in read_tables(tmp_path / "report.jsonl")] == [2, 4, 6]  # no duplicates


def test_half_written_last_line_is_redone(tmp_path):
    progress = tmp_path / "report.progress.jsonl"
    good = json.dumps({"page": 1, "tables": []})
    progress.write_text(good + "\n" + '{"page": 2, "tab', encoding="utf-8")  # crash mid-write

    fake = FakeDocling()
    summary = run_report(PDF, 3, tmp_path, fake, log=lambda m: None)
    assert fake.calls == [2, 3]
    assert summary["complete"]
    assert all(json.loads(line) for line in progress.read_text().splitlines())  # file is clean again


def test_failed_page_is_recorded_then_retried(tmp_path):
    first = FakeDocling(fail_once={2})
    summary = run_report(PDF, 3, tmp_path, first, log=lambda m: None)
    assert summary["errors"] == [2] and not summary["complete"]

    second = FakeDocling()
    summary = run_report(PDF, 3, tmp_path, second, log=lambda m: None)
    assert second.calls == [2]
    assert summary["complete"] and summary["errors"] == []
