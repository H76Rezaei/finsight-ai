"""Golden set (tracker task 11): load eval/golden.jsonl and score answers and retrieval against it.

One JSON object per line:
  id           e.g. "ING24-03", "X-01" (cross-bank / cross-year), "U-05" (unanswerable)
  type         table_fact | comparison | text | two_places | definition | cross_comparison | unanswerable
  question_en  question text (written with an external bot, chosen by the project owner)
  question_de  German version or null
  answer       reference answer; for unanswerable questions: "not in the reports" + the closest available info
  key_facts    strings the answer must contain; an item that is a list means "any of these" (alternatives)
  evidence     list of groups {doc_id: [PDF pages]}: each group is one fact, every listed page states it.
               Retrieval counts as a hit only if every group is found (all facts of a comparison).
               Empty for unanswerable questions.
  closest      unanswerable only: evidence groups for the closest available info
  answerable   false for unanswerable questions
  note         check notes (what was fixed against the PDFs), or null
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from finsight.config import PROJECT_ROOT

GOLDEN = PROJECT_ROOT / "eval" / "golden.jsonl"
TYPES = {"table_fact", "comparison", "text", "two_places", "definition", "cross_comparison", "unanswerable"}

Page = tuple[str, int]


@dataclass(frozen=True)
class GoldenItem:
    id: str
    type: str
    question_en: str
    question_de: str | None
    answer: str
    key_facts: list[str | list[str]]
    evidence: list[dict[str, list[int]]]
    closest: list[dict[str, list[int]]]
    answerable: bool
    note: str | None

    def evidence_groups(self) -> list[set[Page]]:
        return [{(doc, p) for doc, pages in g.items() for p in pages} for g in self.evidence]

    def evidence_pages(self) -> set[Page]:
        return set().union(*self.evidence_groups()) if self.evidence else set()


def load_golden(path: Path = GOLDEN) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        item = GoldenItem(
            id=d["id"], type=d["type"], question_en=d["question_en"], question_de=d.get("question_de"),
            answer=d["answer"], key_facts=d.get("key_facts", []), evidence=d.get("evidence", []),
            closest=d.get("closest", []), answerable=d["answerable"], note=d.get("note"),
        )
        if item.id in seen:
            raise ValueError(f"line {n}: duplicate id {item.id}")
        if item.type not in TYPES:
            raise ValueError(f"line {n}: unknown type {item.type!r}")
        if item.answerable != (item.type != "unanswerable"):
            raise ValueError(f"line {n}: answerable does not match type")
        if item.answerable and not item.evidence:
            raise ValueError(f"line {n}: answerable question without evidence")
        seen.add(item.id)
        items.append(item)
    return items


# --- answer scoring: key facts ---------------------------------------------------------------

_NUM = re.compile(r"\d[\d.,]*\d|\d")


def _readings(token: str) -> set[float]:
    """All plausible values of a number token, in English (1,234.5) and German (1.234,5) notation."""
    out: set[float] = set()
    for thousands, decimal in ((",", "."), (".", ",")):
        t = token
        parts = t.split(thousands)
        # thousands separators must group by 3 digits
        if len(parts) > 1 and not all(len(p.split(decimal)[0]) == 3 for p in parts[1:]):
            continue
        t = t.replace(thousands, "").replace(decimal, ".")
        try:
            out.add(round(float(t), 6))
        except ValueError:
            pass
    return out


def _numbers(text: str) -> set[float]:
    vals: set[float] = set()
    for tok in _NUM.findall(text):
        vals |= _readings(tok)
    return vals


def fact_found(fact: str | list[str], answer: str) -> bool:
    """A fact with digits matches by value (any notation); a text fact matches case-insensitively."""
    if isinstance(fact, list):
        return any(fact_found(f, answer) for f in fact)
    if any(c.isdigit() for c in fact):
        want = [_readings(t) for t in _NUM.findall(fact)]
        have = _numbers(answer)
        return all(w & have for w in want)
    return fact.lower() in answer.lower()


def key_fact_score(item: GoldenItem, answer: str) -> float | None:
    """Share of key facts present in the answer; None if the item has no key facts."""
    if not item.key_facts:
        return None
    return sum(fact_found(f, answer) for f in item.key_facts) / len(item.key_facts)


# --- retrieval scoring: evidence pages -------------------------------------------------------

def evidence_hit(item: GoldenItem, retrieved: Iterable[Page]) -> bool | None:
    """True if every evidence group has at least one retrieved page; None for unanswerable items."""
    if not item.evidence:
        return None
    got = set(retrieved)
    return all(g & got for g in item.evidence_groups())
