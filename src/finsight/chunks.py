"""Pack paragraphs into chunks for search (tracker task 5).

A chunk is a run of whole paragraphs from **one page**, up to ``max_tokens`` tokens. A paragraph longer
than that (large table blocks) is split between lines, never inside a line. Each chunk keeps the
original PDF lines it covers, with their boxes, so it can be highlighted later.

Two variants are compared (decided by the project owner):

- no overlap: consecutive chunks of a page share nothing;
- overlap: a chunk starts with the last lines of the previous chunk on the same page, up to
  ``overlap_tokens`` tokens (whole lines only, taken from its last paragraph).

Text cleanup at this stage (D4 in docs/decisions.md): a line ending in ``letter-`` followed by a line
starting in lower case is joined without the hyphen only if the joined word appears elsewhere in the same
report without a hyphen. Only the chunk text changes; lines and boxes are untouched.

Token counts are an approximation: words, numbers and punctuation marks each count as one token
(``count_tokens``). The embedding model is not chosen yet (task 6); real subword counts are usually
somewhat higher for numbers and rare words.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from finsight.extract import Line
from finsight.paragraphs import Paragraph, visual_lines

_TOKEN = re.compile(r"\w+|[^\w\s]")
_WORD = re.compile(r"[^\W\d_]+")
_HYPHEN_END = re.compile(r"([^\W\d_]+)-$")
_LOWER_START = re.compile(r"([^\W\d_A-Z]+)")


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


@dataclass
class Chunk:
    chunk_id: str  # "<doc_id>:p<page>:c<n>"
    doc_id: str
    page: int
    section: str | None
    kind: str  # "text" for now; "table" once Docling tables are integrated
    text: str
    lines: list[Line] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**{**d, "lines": [Line(**ln) for ln in d["lines"]]})


def report_vocabulary(paragraphs: Iterable[Paragraph]) -> set[str]:
    """Lower-case words of a report, for checking whether a hyphen-joined word really exists (D4)."""
    vocab: set[str] = set()
    for p in paragraphs:
        vocab.update(w.lower() for w in _WORD.findall(p.text))
    return vocab


def join_lines(lines: list[Line], vocab: set[str]) -> str:
    """Text of a run of lines: same-height pieces joined by a space, visual lines by a space,
    and a line-end hyphen removed only when the report confirms the joined word (D4)."""
    out = ""
    for group in visual_lines(lines):
        text = " ".join(ln.text for ln in group)
        if not out:
            out = text
            continue
        m, n = _HYPHEN_END.search(out), _LOWER_START.match(text)
        if m and n and (m.group(1) + n.group(1)).lower() in vocab:
            out = out[:-1] + text  # "sustain-" + "ability" -> "sustainability"
        elif m and n:
            out = out + text  # real compound: "stronger-than-" + "expected" -> "stronger-than-expected"
        else:
            out = out + " " + text
    return out


def _split_long(lines: list[Line], max_tokens: int) -> list[list[Line]]:
    """Split a paragraph's lines into runs of at most ``max_tokens`` (a single longer line stays whole)."""
    runs: list[list[Line]] = [[]]
    size = 0
    for group in visual_lines(lines):
        n = count_tokens(" ".join(ln.text for ln in group))
        if runs[-1] and size + n > max_tokens:
            runs.append([])
            size = 0
        runs[-1].extend(group)
        size += n
    return runs


def _tail(lines: list[Line], max_tokens: int) -> list[Line]:
    """Last whole visual lines of ``lines`` with at most ``max_tokens`` tokens."""
    out: list[Line] = []
    size = 0
    for group in reversed(visual_lines(lines)):
        n = count_tokens(" ".join(ln.text for ln in group))
        if size + n > max_tokens:
            break
        out = group + out
        size += n
    return out


def page_chunks(paragraphs: list[Paragraph], vocab: set[str], max_tokens: int = 400,
                overlap_tokens: int = 0) -> list[Chunk]:
    """Chunks of one page. ``paragraphs`` must all come from the same page, in reading order."""
    if not paragraphs:
        return []
    first = paragraphs[0]
    pieces: list[list[Line]] = []  # paragraphs, with over-long ones split
    for p in paragraphs:
        pieces.extend(_split_long(p.lines, max_tokens))

    groups: list[list[list[Line]]] = []  # each chunk = list of paragraph pieces
    current: list[list[Line]] = []
    size = 0
    for piece in pieces:
        n = count_tokens(join_lines(piece, vocab))
        if current and size + n > max_tokens:
            groups.append(current)
            carried = _tail(current[-1], overlap_tokens) if overlap_tokens else []
            current = [carried] if carried else []
            size = count_tokens(join_lines(carried, vocab)) if carried else 0
        current.append(piece)
        size += n
    if current:
        groups.append(current)

    chunks = []
    for i, group in enumerate(groups):
        text = "\n\n".join(join_lines(piece, vocab) for piece in group)
        chunks.append(Chunk(
            chunk_id=f"{first.doc_id}:p{first.page}:c{i}", doc_id=first.doc_id, page=first.page,
            section=first.section, kind="text", text=text, lines=[ln for piece in group for ln in piece],
        ))
    return chunks


def report_chunks(paragraphs: Iterable[Paragraph], max_tokens: int = 400, overlap_tokens: int = 0) -> list[Chunk]:
    """Chunks of one report, page by page."""
    paragraphs = list(paragraphs)
    vocab = report_vocabulary(paragraphs)
    by_page: dict[int, list[Paragraph]] = {}
    for p in paragraphs:
        by_page.setdefault(p.page, []).append(p)
    out: list[Chunk] = []
    for page in sorted(by_page):
        out.extend(page_chunks(by_page[page], vocab, max_tokens, overlap_tokens))
    return out


def write_chunks(chunks: Iterable[Chunk], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_chunks(path: Path) -> Iterator[Chunk]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield Chunk.from_dict(json.loads(line))
