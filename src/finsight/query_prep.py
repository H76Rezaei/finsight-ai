"""Query preparation: the first step of the graph (tracker task 15, decisions D9 and D17).

Before searching, one short LLM call reads the user's question and returns:

- ``question_language``: the language the question is written in (ISO 639-1, e.g. "de").
- ``search_query``: the question in the reports' language. If the question is already in that language it is
  returned unchanged; otherwise it is translated, keeping bank names, figures, years and report terms
  (e.g. "harte Kernkapitalquote" -> "CET1 ratio"). BM25 searches with this text, so German questions can use BM25
  again (D11 switched it off for them), and the answer step sees it next to the original question.
- ``data_years``: the years whose figures the question asks about (e.g. [2022] for "net result in 2022").
  These are *data* years, not report years: 2022 figures appear as prior-year comparatives in the FY2023 report.
  They are recorded and passed to the answer step; the search does NOT filter on them (D17: the app searches all
  reports of its bank, and a year filter on report year was exactly the bug that made "2022" find nothing).

Which bank the question is about is not this step's job: the app is deployed for one bank, so the bank is a
setting (D17).

The call uses Claude Sonnet 5.5 (owner's choice, 2026-12-21: same model as the answers) with low effort and a
JSON schema, so the reply is always valid JSON with these three fields. About 400 input and 100 output tokens,
~$0.002 per question.

    from finsight.query_prep import ClaudeQueryPreparer
    p = ClaudeQueryPreparer().prepare("Wie hoch war die harte Kernkapitalquote der Commerzbank Ende 2024?")
    p.search_query  # "What was Commerzbank's CET1 ratio at the end of 2024?"
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from finsight.generate import MODEL, PRICES, make_client

EFFORT = "low"  # a translation + extraction task; low effort keeps thinking (billed as output) small
MAX_TOKENS = 2000

LANGUAGE_NAMES = {"en": "English", "de": "German"}

SYSTEM_PROMPT = """You prepare a user's question for searching bank annual reports. The reports are written in \
{doc_language}. Return JSON with:

- question_language: ISO 639-1 code of the language the question is written in.
- search_query: the question in {doc_language}. If the question is already in {doc_language}, copy it exactly, \
unchanged. Otherwise translate it faithfully: keep bank names, numbers, years and dates; use the standard \
{doc_language} terms that annual reports use (for German to English, e.g. "harte Kernkapitalquote" -> "CET1 ratio", \
"Aufwand-Ertrag-Relation" -> "cost/income ratio", "Zinsüberschuss" -> "net interest income", \
"Ergebnis vor Steuern" -> "profit before tax"). Do not add facts, answers or extra words.
- data_years: the calendar or fiscal years whose figures the question asks about, as integers, in ascending order \
(e.g. "2023 compared with 2022" -> [2022, 2023]; "at the end of 2024" -> [2024]; "target for 2025" -> [2025]). \
Empty list if the question names no year."""

SCHEMA = {
    "type": "object",
    "properties": {
        "question_language": {"type": "string"},
        "search_query": {"type": "string"},
        "data_years": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["question_language", "search_query", "data_years"],
    "additionalProperties": False,
}


@dataclass
class PreparedQuery:
    question: str            # as asked
    question_language: str   # ISO 639-1
    search_query: str        # the question in the reports' language
    data_years: list[int] = field(default_factory=list)
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    @property
    def translated(self) -> bool:
        return self.search_query.strip() != self.question.strip()

    def to_dict(self) -> dict:
        return asdict(self)


class QueryPreparer(Protocol):
    """Anything that prepares a question for search (the LLM is swappable, like the answerer)."""

    def prepare(self, question: str) -> PreparedQuery: ...


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def parse_reply(question: str, reply: Any, model: str, seconds: float) -> PreparedQuery:
    """Read the JSON reply. Raises ValueError on a refusal or an unusable reply, so a failure is never silently
    turned into "search with the raw question" (the caller decides what to do)."""
    if _get(reply, "stop_reason") == "refusal":
        raise ValueError(f"query preparation refused for question: {question!r}")
    text = next((_get(b, "text") for b in _get(reply, "content", []) if _get(b, "type") == "text"), None)
    if not text:
        raise ValueError(f"query preparation returned no text (stop_reason={_get(reply, 'stop_reason')})")
    data = json.loads(text)
    query = (data.get("search_query") or "").strip()
    if not query:
        raise ValueError("query preparation returned an empty search_query")
    usage = _get(reply, "usage")
    years = sorted({int(y) for y in data.get("data_years") or []})
    return PreparedQuery(question, str(data.get("question_language", "")).lower(), query, years,
                         _get(reply, "model", model), _get(usage, "input_tokens", 0) or 0,
                         _get(usage, "output_tokens", 0) or 0, round(seconds, 2))


@dataclass
class ClaudeQueryPreparer:
    client: Any = None
    model: str = MODEL
    effort: str = EFFORT
    doc_language: str = "en"  # language of the reports in the index
    fallbacks: bool = True

    def prepare(self, question: str) -> PreparedQuery:
        if self.client is None:
            self.client = make_client()
        request: dict[str, Any] = dict(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT.format(doc_language=LANGUAGE_NAMES.get(self.doc_language, self.doc_language)),
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": question}],
        )
        t0 = time.perf_counter()
        if self.fallbacks:
            reply = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                                     **request)
        else:
            reply = self.client.messages.create(**request)
        return parse_reply(question, reply, self.model, time.perf_counter() - t0)


def cost_usd(p: PreparedQuery) -> float:
    p_in, p_out = PRICES.get(p.model or MODEL, PRICES[MODEL])
    return (p.input_tokens * p_in + p.output_tokens * p_out) / 1e6


def answer_question(p: PreparedQuery | None) -> str:
    """The question text given to the answer step: the user's question, plus the reports'-language version when
    it differs (so the model sees the reports' own terms; it still answers in the user's language)."""
    if p is None or not p.translated:
        return p.question if p else ""
    return f"{p.question}\n\n(Same question in the reports' language: {p.search_query})"
