"""Load the benchmark questions and their evidence pages (eval/).

English questions come from the question tables in eval/questions.md; German versions from
eval/questions_de.json. Only the tables before "## Changes from the first draft" hold questions: that later
table also has rows numbered 4, 7 and 10 and must not be read as questions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from finsight.config import PROJECT_ROOT

EVAL = PROJECT_ROOT / "eval"
_END_SECTIONS = ("## changes", "## terminology")
_ROW = re.compile(r"\|\s*(\d+)\s*\|[^|]*\|([^|]*)\|")

Page = tuple[str, int]  # (doc_id, page)


def parse_questions_md(text: str) -> dict[str, str]:
    """Question number -> question text, from the tables up to the first non-question section."""
    qs: dict[str, str] = {}
    for line in text.splitlines():
        if line.lower().startswith(_END_SECTIONS):
            break
        m = _ROW.match(line)
        if m:
            if m.group(1) in qs:
                raise ValueError(f"question {m.group(1)} appears twice in the question tables")
            qs[m.group(1)] = m.group(2).strip()
    return qs


def load_questions(lang: str = "en", eval_dir: Path = EVAL) -> dict[str, str]:
    if lang == "en":
        return parse_questions_md((eval_dir / "questions.md").read_text(encoding="utf-8"))
    if lang == "de":
        raw = json.loads((eval_dir / "questions_de.json").read_text(encoding="utf-8"))
        return {q: t for q, t in raw.items() if not q.startswith("_")}
    raise ValueError(f"unknown language {lang!r}")


def load_evidence(eval_dir: Path = EVAL) -> dict[str, set[Page]]:
    raw = json.loads((eval_dir / "evidence_pages.json").read_text(encoding="utf-8"))
    return {q: {(doc, p) for doc, pages in v.items() for p in pages} for q, v in raw.items() if not q.startswith("_")}
