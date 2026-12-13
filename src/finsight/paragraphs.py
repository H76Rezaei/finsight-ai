"""Turn extracted pages into clean paragraphs, the units that chunks are built from.

Three steps, all decided in ``docs/decisions.md``:

1. Repeated page furniture (D3). A block whose text (digits ignored) repeats on more than
   ``REPEAT_SHARE`` of a report's pages **and** sits in the top or bottom ``EDGE_SHARE`` of the
   page is navigation, a footer or a page number. It is left out of the paragraphs. Blocks in the
   body of the page are never removed by this rule, however often they repeat: chart labels such
   as ``2024`` are real content.
2. Running header (D3). Deutsche Bank and DZ BANK print the section name at the top of each page
   (``Deutsche Bank / Consolidated Statement of Cash Flows / Annual Report 2024``). A block in the
   top strip that contains "Annual Report" is removed from the text and its remaining lines become
   the ``section`` of every paragraph on the page. Lines that repeat in such headers on many pages
   (the bank's name) are not part of the section.
3. Paragraph rebuilding (D5). In Commerzbank reports every line is its own block. Consecutive
   one-line blocks are merged into a paragraph; a new paragraph starts at an indented first line,
   a gap larger than a line, or a change of column. A paragraph that ends unfinished (no ``. ! ? :``)
   at the bottom of a column continues at the top of the next column if that block is not indented.
   No merging across pages. Other banks keep PyMuPDF's blocks as paragraphs.

Nothing is deleted from the extraction output: paragraphs keep the original ``Line`` objects
(text and box), so a chunk can still be highlighted in the PDF. Only the paragraph *text* is
cleaned. Removed blocks are returned so they can be logged and checked.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from finsight.extract import Block, Line, Page

REPEAT_SHARE = 0.30  # block on more than 30% of a report's pages counts as repeated
EDGE_SHARE = 0.10  # ... but is only removed in the top or bottom 10% of the page
HEADER_SHARE = 0.10  # running header must start in the top 10% of the page

# Reports whose blocks are single lines and need paragraph rebuilding (D5).
MERGE_LINE_BLOCKS = ("commerzbank",)

SENTENCE_END = (".", "!", "?", ":")


@dataclass
class Paragraph:
    doc_id: str
    page: int
    section: str | None
    text: str
    lines: list[Line] = field(default_factory=list)

    @property
    def bbox(self) -> list[float]:
        return _union([ln.bbox for ln in self.lines])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = self.bbox
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Paragraph":
        return cls(doc_id=d["doc_id"], page=d["page"], section=d["section"], text=d["text"],
                   lines=[Line(**ln) for ln in d["lines"]])


@dataclass
class Removed:
    """A block left out of the paragraphs, with the reason. For logging and tests."""
    doc_id: str
    page: int
    reason: str  # "repeated", "header" or "menu"
    text: str
    bbox: list[float]


def _union(boxes: list[list[float]]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def normalize(text: str) -> str:
    """Key for comparing blocks across pages: lower case, single spaces, every number -> '#'."""
    return re.sub(r"\d+", "#", " ".join(text.split()).lower())


def in_edge(block: Block, page: Page, share: float = EDGE_SHARE) -> bool:
    """True if the block lies entirely in the top or bottom strip of the page."""
    return block.bbox[3] <= share * page.height or block.bbox[1] >= (1 - share) * page.height


def is_header_block(block: Block, page: Page) -> bool:
    """Running header with the section name: DB/DZ "... Annual Report ..." block, or ING's
    breadcrumb line "> Credit risk"; both in the top strip of the page."""
    if block.bbox[1] > HEADER_SHARE * page.height:
        return False
    if any("annual report" in ln.text.lower() for ln in block.lines):
        return True
    return len(block.lines) == 1 and block.lines[0].text.startswith("> ")


_MENU_LINE = re.compile(r"\d+ \S")


def is_chapter_menu(block: Block, page: Page) -> bool:
    """Commerzbank's per-chapter contents list in the top strip ("302 Basis of the Commerzbank Group",
    "309 Economic report", ...): every line is a page number followed by a title. It changes per
    chapter, so it can stay under the repeat threshold, but it is navigation, not content."""
    return (block.bbox[1] <= HEADER_SHARE * page.height and len(block.lines) >= 2
            and all(_MENU_LINE.match(ln.text) for ln in block.lines))


def repeated_keys(pages: list[Page]) -> set[str]:
    """Normalized texts of edge blocks that appear on more than REPEAT_SHARE of the pages."""
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({normalize(b.text) for b in page.blocks if in_edge(b, page)})
    limit = REPEAT_SHARE * len(pages)
    return {k for k, n in counts.items() if n > limit}


def header_stop_lines(pages: list[Page]) -> set[str]:
    """Header lines found in at least 80% of a report's running headers (bank name, report
    title): they are not part of a section name. ING breadcrumbs ("> ...") are never stop lines."""
    counts: Counter[str] = Counter()
    n_headers = 0
    for page in pages:
        lines = {ln.text for b in page.blocks if is_header_block(b, page) for ln in b.lines}
        n_headers += bool(lines)
        counts.update(t for t in lines if not t.startswith("> "))
    return {t for t, n in counts.items() if n >= 0.8 * n_headers}


def section_name(block: Block, stop_lines: set[str]) -> str | None:
    parts = [ln.text.removeprefix("> ") for ln in block.lines
             if "annual report" not in ln.text.lower() and ln.text not in stop_lines and not ln.text.isdigit()]
    return " / ".join(parts) or None


def visual_lines(lines: list[Line], tol: float = 2.0) -> list[list[Line]]:
    """Group consecutive lines that sit at the same height.

    In some justified lines PyMuPDF returns every word as its own line
    (CBK 2024 p.319: ``secondary / effects / resulting / ...``); those belong together.
    """
    groups: list[list[Line]] = []
    for ln in lines:
        if groups and abs(ln.bbox[1] - groups[-1][-1].bbox[1]) <= tol and ln.bbox[0] >= groups[-1][-1].bbox[0]:
            groups[-1].append(ln)
        else:
            groups.append([ln])
    return groups


def lines_text(lines: list[Line]) -> str:
    """Paragraph text: words on the same visual line joined by a space, visual lines by a newline."""
    return "\n".join(" ".join(ln.text for ln in g) for g in visual_lines(lines))


def _is_single_line(block: Block) -> bool:
    return len(visual_lines(block.lines)) == 1


def merge_line_blocks(blocks: list[Block]) -> list[list[Line]]:
    """Rebuild paragraphs from one-line blocks (D5). Returns the lines of each paragraph.

    Blocks are taken in extraction order (not re-sorted), which keeps columns apart.
    Multi-line blocks (headings over two lines, tables, lists in one block) are never merged.
    """
    if not blocks:
        return []
    text_lines = [b for b in blocks if _is_single_line(b)] or blocks
    body_top = min(b.bbox[1] for b in text_lines)
    body_bottom = max(b.bbox[3] for b in text_lines)

    paragraphs: list[list[Line]] = []
    current: list[Block] = []

    def flush():
        if current:
            paragraphs.append([ln for b in current for ln in b.lines])
            current.clear()

    for i, block in enumerate(blocks):
        if not _is_single_line(block):
            flush()
            paragraphs.append(list(block.lines))
            continue
        if not current:
            current.append(block)
            continue

        prev = current[-1]
        line_h = prev.bbox[3] - prev.bbox[1]
        # Left edge of the paragraph in the current column (its first line may be indented;
        # after a continuation into the next column only that column's lines count).
        left = min(b.bbox[0] for b in current if abs(b.bbox[0] - prev.bbox[0]) <= 50)
        gap = block.bbox[1] - prev.bbox[3]
        same_column = abs(block.bbox[0] - left) <= 50 and gap >= -1

        if same_column:
            # If the paragraph so far is only its (indented) first line, ``left`` is that indent and
            # the following body line, further left, simply continues it.
            indented = block.bbox[0] > left + 5
            other_size = abs((block.bbox[3] - block.bbox[1]) - line_h) > 1.5  # heading vs body text
            new_paragraph = indented or gap > line_h or other_size
        else:
            # Column change: continue only from the bottom of one column to the top of the next,
            # when the sentence is unfinished and the new block is not an indented first line.
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            next_left = nxt.bbox[0] if nxt is not None and _is_single_line(nxt) else block.bbox[0]
            not_indented = block.bbox[0] <= next_left + 1
            at_bottom = prev.bbox[3] >= body_bottom - 2 * line_h
            at_top = block.bbox[1] <= body_top + 2 * line_h
            unfinished = not prev.text.rstrip().endswith(SENTENCE_END)
            new_paragraph = not (unfinished and not_indented and at_bottom and at_top)

        if new_paragraph:
            flush()
        current.append(block)
    flush()
    return paragraphs


def page_paragraphs(page: Page, repeated: set[str], stop_lines: set[str], merge: bool,
                    removed: list[Removed] | None = None) -> list[Paragraph]:
    section = None
    body: list[Block] = []
    for block in page.blocks:
        if is_header_block(block, page):
            section = section or section_name(block, stop_lines)
            if removed is not None:
                removed.append(Removed(page.doc_id, page.page, "header", block.text, block.bbox))
        elif is_chapter_menu(block, page):
            if removed is not None:
                removed.append(Removed(page.doc_id, page.page, "menu", block.text, block.bbox))
        elif in_edge(block, page) and normalize(block.text) in repeated:
            if removed is not None:
                removed.append(Removed(page.doc_id, page.page, "repeated", block.text, block.bbox))
        else:
            body.append(block)

    groups = merge_line_blocks(body) if merge else [list(b.lines) for b in body]
    return [Paragraph(page.doc_id, page.page, section, lines_text(g), g) for g in groups if g]


def report_paragraphs(pages: Iterable[Page], removed: list[Removed] | None = None) -> list[Paragraph]:
    """All paragraphs of one report (all pages must belong to the same report)."""
    pages = list(pages)
    if not pages:
        return []
    repeated = repeated_keys(pages)
    stop_lines = header_stop_lines(pages)
    merge = pages[0].doc_id.startswith(MERGE_LINE_BLOCKS)
    out: list[Paragraph] = []
    for page in pages:
        out.extend(page_paragraphs(page, repeated, stop_lines, merge, removed))
    return out


def write_paragraphs(paragraphs: Iterable[Paragraph], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for p in paragraphs:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_paragraphs(path: Path) -> Iterator[Paragraph]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield Paragraph.from_dict(json.loads(line))
