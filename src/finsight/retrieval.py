"""Shared result type and report filters for all search methods (BM25, vector search, later hybrid).

Every search method returns a list of ``Hit`` (best first) so the hybrid step (task 8) and the RAG pipeline
(task 9) do not need to know which method found a chunk.

Report filters: a question about "Deutsche Bank 2024" should only search that report. Callers name banks and/or
years; ``doc_ids_for`` turns them into report ids (doc_id = PDF file name without ``.pdf``) using
data/reports.json, and every search method filters by doc_id.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from finsight.config import DATA_DIR


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    page: int
    section: str | None
    text: str
    score: float
    method: str  # "bm25", "vector", later "hybrid"

    @property
    def ref(self) -> tuple[str, int]:
        return (self.doc_id, self.page)


@dataclass(frozen=True)
class Report:
    doc_id: str
    bank: str
    year: int


@lru_cache(maxsize=None)
def load_reports(path: Path = DATA_DIR / "reports.json") -> tuple[Report, ...]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(Report(Path(r["file"]).stem, r["company"], int(r["fiscal_year"])) for r in raw)


def doc_ids_for(banks: list[str] | None = None, years: list[int] | None = None,
                reports: tuple[Report, ...] | None = None) -> list[str] | None:
    """Report ids matching all given conditions, or None when no condition is given (= search everything).

    Bank names are matched case-insensitively ("deutsche bank", "DZ BANK"). An unknown bank or year gives an
    empty list, so the search returns nothing instead of silently searching every report.
    """
    if not banks and not years:
        return None
    reports = reports if reports is not None else load_reports()
    want_banks = {b.casefold() for b in banks} if banks else None
    return [r.doc_id for r in reports
            if (want_banks is None or r.bank.casefold() in want_banks) and (not years or r.year in years)]
