"""Answer generation with citations (tracker task 9, decision D12).

The retriever (D11) returns the top chunks for a question. This module gives those chunks to Claude as
*search results* (the Messages API's ``search_result`` content blocks) with citations switched on, and turns the
reply into an ``Answer``: the answer text with numbered markers, plus one ``Citation`` per marker that names the
chunk, report, bank, year, PDF page and the exact text the claim rests on.

Why search-result blocks instead of asking the model to type "[1]" markers itself: with citations enabled the API
returns, for each part of the answer, which search result and which of its text blocks support it, and the quoted
text is copied from our input, not written by the model. So a citation can only point to text that is really in a
retrieved chunk. Each chunk is split into small units (a sentence of running text, or one row of a table chunk), so
a citation points to the sentence or table row, not only to the 400-token chunk. That is what later lets the UI
highlight the exact passage (the chunk's line boxes are looked up by ``chunk_id``).

Provider independence: the pipeline, evaluation, API and UI only use ``Answer`` / ``Citation`` and the ``Answerer``
interface. ``ClaudeCitationsAnswerer`` is the one that uses Claude-specific features. Another LLM gets its own
answerer (planned for task 13: the model returns JSON with quotes, and the quotes are checked against the chunks),
selected by name with ``make_answerer``.

"Not found": the system prompt tells the model to start its reply with ``NOT FOUND`` when the search results do not
contain the answer. ``Answer.found`` is False then, and also when the model answered without citing anything
(an uncited answer is treated as unsupported, not as an answer).
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Protocol

from finsight.retrieval import Hit, load_reports

MODEL = "claude-sonnet-5-5"  # chosen by the project owner on 2026-12-14
EFFORT = "medium"
MAX_TOKENS = 4000
# USD per 1M input / output tokens (Claude API, standard rate; thinking is billed as output). Used for cost caps
# in evaluation runs (task 13). Checked 2026-12-16.
PRICES = {"claude-sonnet-5-5": (2.00, 10.00)}
NOT_FOUND = "NOT FOUND"

SYSTEM_PROMPT = f"""You answer questions about bank annual reports. You are given search results: passages from the \
reports, each titled with the bank, the fiscal year and the PDF page.

Rules:
- Use only the search results. Do not use your own knowledge of these banks, even if you are sure of a figure.
- Support every statement of fact, especially every number, with a citation to the search result it comes from.
- Give numbers exactly as written in the search results, with their unit and period (e.g. "€m", "31 Dec 2024").
  If a figure needs a calculation, show the figures you used.
- Banks use different terms for similar figures (e.g. "total net revenues", "total income", "operating income").
  Name the term the report uses; do not silently treat different terms as the same thing.
- If the search results do not contain the information needed to answer, reply with "{NOT_FOUND}" followed by one
  short sentence saying what is missing. Do not guess. If only part of the question can be answered, answer that
  part and say clearly which part is not in the search results.
- Answer in the language of the question, even though the reports are in English. Keep quoted figures and report
  terms as they are.
- Be brief: a direct answer first, then only the details needed to support it."""


# --- turning chunks into search-result blocks -------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“(€$])")


def split_units(text: str, kind: str) -> list[str]:
    """Split a chunk's text into the units a citation can point to.

    Table chunks: one unit per line (title, column header, then one row per line).
    Text chunks: paragraphs (separated by blank lines) split into sentences. The rule is deliberately simple
    (end punctuation + space + capital/digit); a wrong split only makes a cited unit shorter or longer, it never
    changes the text given to the model, because the units are joined back exactly.
    """
    if kind == "table":
        units = [ln for ln in text.split("\n") if ln.strip()]
    else:
        units = []
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if para:
                units.extend(s for s in _SENTENCE_END.split(para) if s.strip())
    return units or [text]


def source_title(hit: Hit) -> str:
    bank, year = report_label(hit.doc_id)
    title = f"{bank} annual report {year}, PDF page {hit.page}"
    if hit.section:
        title += f", section: {hit.section}"
    return title


def report_label(doc_id: str) -> tuple[str, int | None]:
    for r in load_reports():
        if r.doc_id == doc_id:
            return r.bank, r.year
    return doc_id, None


def search_result_blocks(hits: list[Hit], kinds: dict[str, str] | None = None) -> tuple[list[dict], list[list[str]]]:
    """Build the ``search_result`` content blocks for the hits, best first.

    ``kinds`` maps chunk_id -> "text" | "table" (from the chunk files); a chunk id containing ":t" is a table
    chunk otherwise. Returns the blocks and, per hit, the list of unit texts (to resolve citation block indexes).
    """
    blocks, units_per_hit = [], []
    for h in hits:
        kind = (kinds or {}).get(h.chunk_id) or ("table" if ":t" in h.chunk_id.split(":", 1)[-1] else "text")
        units = split_units(h.text, kind)
        units_per_hit.append(units)
        blocks.append({
            "type": "search_result",
            "source": h.chunk_id,
            "title": source_title(h),
            "content": [{"type": "text", "text": u} for u in units],
            "citations": {"enabled": True},
        })
    return blocks, units_per_hit


# --- result types -------------------------------------------------------------------------------------------------

@dataclass
class Citation:
    marker: int  # the [n] in the answer text; one number per cited chunk, in order of first use
    chunk_id: str
    doc_id: str
    bank: str
    year: int | None
    page: int
    quote: str  # the cited unit(s), copied by the API from our search result
    first_unit: int  # index of the first / last cited unit within the chunk's units
    last_unit: int


@dataclass
class Answer:
    question: str
    text: str  # answer with [n] markers
    found: bool
    citations: list[Citation]
    hits: list[Hit]
    model: str
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    raw_text: str = ""  # answer without markers
    notes: list[str] = field(default_factory=list)

    def sources(self) -> list[Citation]:
        """One citation per marker (the first quote of each cited chunk), in marker order."""
        seen, out = set(), []
        for c in self.citations:
            if c.marker not in seen:
                seen.add(c.marker)
                out.append(c)
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hits"] = [{"chunk_id": h.chunk_id, "doc_id": h.doc_id, "page": h.page, "score": h.score} for h in self.hits]
        return d


# --- parsing the reply --------------------------------------------------------------------------------------------

def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def parse_reply(content: Iterable[Any], hits: list[Hit], units_per_hit: list[list[str]]) -> tuple[
        str, str, list[Citation], list[str]]:
    """Turn the reply's text blocks (some carrying citations) into (marked text, plain text, citations, notes)."""
    marker_of: dict[int, int] = {}  # search_result_index -> marker number
    citations: list[Citation] = []
    notes: list[str] = []
    marked, plain = [], []
    for block in content:
        if _get(block, "type") != "text":
            continue
        text = _get(block, "text", "")
        plain.append(text)
        marks = []
        for cit in _get(block, "citations") or []:
            if _get(cit, "type") != "search_result_location":
                notes.append(f"ignored citation of type {_get(cit, 'type')}")
                continue
            i = _get(cit, "search_result_index")
            if i is None or not 0 <= i < len(hits):
                notes.append(f"citation to unknown search result {i}")
                continue
            if i not in marker_of:
                marker_of[i] = len(marker_of) + 1
            h = hits[i]
            bank, year = report_label(h.doc_id)
            first = _get(cit, "start_block_index", 0)
            last = max(first, _get(cit, "end_block_index", first + 1) - 1)  # end index is exclusive
            if last >= len(units_per_hit[i]):
                notes.append(f"citation to unit {last} of {h.chunk_id}, which has {len(units_per_hit[i])} units")
            citations.append(Citation(marker_of[i], h.chunk_id, h.doc_id, bank, year, h.page,
                                      _get(cit, "cited_text", ""), first, last))
            if marker_of[i] not in marks:
                marks.append(marker_of[i])
        body = text.rstrip()
        marked.append(body + "".join(f" [{m}]" for m in marks) + text[len(body):])
    return "".join(marked).strip(), "".join(plain).strip(), citations, notes


# --- answerers: one per LLM provider, all returning our own Answer type -------------------------------------------

class Answerer(Protocol):
    """Anything that answers a question from retrieved chunks. The rest of the app (pipeline, evaluation, API, UI)
    only uses this interface and the ``Answer`` / ``Citation`` types, so the LLM provider can be swapped."""

    name: str

    def answer(self, question: str, hits: list[Hit]) -> Answer: ...


def make_client() -> Any:
    """Create the Anthropic client from the environment.

    Reads FINSIGHT_ANTHROPIC_API_KEY first, then ANTHROPIC_API_KEY. Our own name exists because
    hosted Claude Code sessions reserve ANTHROPIC_* names for their own login (ANTHROPIC_API_KEY
    did not reach the session; ANTHROPIC_BASE_URL points at the session's proxy). The base URL is
    therefore set explicitly (FINSIGHT_ANTHROPIC_BASE_URL, default the public API).
    """
    import anthropic

    key = os.environ.get("FINSIGHT_ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("Set FINSIGHT_ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY) to call the Claude API.")
    base_url = os.environ.get("FINSIGHT_ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    return anthropic.Anthropic(api_key=key, base_url=base_url)


@dataclass
class ClaudeCitationsAnswerer:
    """Claude with the Messages API's built-in search-result citations (D12).

    ``client`` is an ``anthropic.Anthropic`` (created from the environment on first use if None; tests pass a fake).
    ``fallbacks``: if the model declines a request (a safety refusal, not expected for annual reports), the API
    retries it on a fallback model it picks; ``Answer.model`` says which model actually answered.
    """

    client: Any = None
    model: str = MODEL
    effort: str = EFFORT
    max_tokens: int = MAX_TOKENS
    fallbacks: bool = True
    kinds: dict[str, str] | None = None
    name: str = "claude-citations"

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return not_found_without_llm(question, self.model)
        if self.client is None:
            self.client = make_client()

        blocks, units_per_hit = search_result_blocks(hits, self.kinds)
        request: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": [*blocks, {"type": "text", "text": question}]}],
        )
        t0 = time.perf_counter()
        if self.fallbacks:
            reply = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                                     **request)
        else:
            reply = self.client.messages.create(**request)
        seconds = time.perf_counter() - t0

        marked, plain, citations, notes = parse_reply(_get(reply, "content", []), hits, units_per_hit)
        stop = _get(reply, "stop_reason")
        usage = _get(reply, "usage")
        return finish(question, marked, plain, citations, notes, hits, _get(reply, "model", self.model), stop,
                      _get(usage, "input_tokens", 0) or 0, _get(usage, "output_tokens", 0) or 0, seconds)


def not_found_without_llm(question: str, model: str) -> Answer:
    msg = f"{NOT_FOUND}: no passages were retrieved."
    return Answer(question, msg, False, [], [], model, None, raw_text=msg, notes=["no hits"])


def finish(question: str, marked: str, plain: str, citations: list[Citation], notes: list[str], hits: list[Hit],
           model: str, stop: str | None, input_tokens: int, output_tokens: int, seconds: float) -> Answer:
    """Shared "found or not" rule for every answerer: NOT FOUND, a refusal or an uncited answer is not found."""
    said_not_found = plain.lstrip().upper().startswith(NOT_FOUND)
    found = not said_not_found and bool(citations) and stop != "refusal"
    if stop == "refusal":
        notes.append("model refused")
    elif not said_not_found and not citations:
        notes.append("answer has no citations: treated as not found")
    if stop == "max_tokens":
        notes.append("answer cut off at max_tokens")
    return Answer(question, marked, found, citations, hits, model, stop, input_tokens, output_tokens,
                  round(seconds, 2), plain, notes)


ANSWERERS = {"claude-citations": ClaudeCitationsAnswerer}


def make_answerer(name: str = "claude-citations", **kw) -> Answerer:
    """Create an answerer by name (the one setting to change to switch LLM provider)."""
    return ANSWERERS[name](**kw)


def generate(question: str, hits: list[Hit], client: Any = None, **kw) -> Answer:
    """Shortcut: answer with the default (Claude) answerer."""
    return ClaudeCitationsAnswerer(client=client, **kw).answer(question, hits)


def format_answer(ans: Answer) -> str:
    """Plain-text rendering for the command line: answer, then one source line per marker."""
    lines = [ans.text, ""]
    if not ans.found:
        lines.append("(not found / unsupported)")
    for c in ans.sources():
        lines.append(f"[{c.marker}] {c.bank} {c.year}, PDF page {c.page}  ({c.chunk_id})")
        lines.append(f"    \"{c.quote.strip()[:200]}\"")
    for n in ans.notes:
        lines.append(f"note: {n}")
    return "\n".join(lines).rstrip()
