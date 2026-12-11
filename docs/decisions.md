# Design decisions

Decisions made by the project owner, with the reason. "Planned" means agreed but not implemented yet.

## D1. Tables: PyMuPDF for ordinary text, Docling for tables (in evaluation)

PyMuPDF loses table structure (`docs/extraction.md`, weak spot 1). In a comparison on four report tables, Docling was
the only tool that kept column headers, empty cells, negatives and footnote columns correct; pdfplumber and PyMuPDF's
own table finder failed some checks. Docling is slow (estimated ~8 h for all 4,267 pages on a 4-core CPU), so it runs
once as a resumable batch job. It runs on all pages, not only detected table pages: completeness over ~2 h saved.

Status: code and measurements on branch `claude/project-thread-mu8uh8` (`experiments/tables/RESULTS.md`,
`experiments/docling_fit/RESULTS.md`). Not merged until the full run is done and it is clear how it fits the pipeline.

## D2. Footnote markers glued to words (planned, task 5, only if needed)

Example: `Common Equity Tier 1 ratio2 (%)`. Leave the extracted text unchanged at first. In task 5, test whether
retrieval misses such passages (e.g. a search for "CET1 ratio"). Only if it does: detect markers from span font size
and vertical position, and keep them as `ratio[2]` rather than deleting them; then compare retrieval before and after.
Rules based on word endings are ruled out: they would damage terms like `CET1` and `Tier 1`.

## D3. Repeated text on many pages: remove navigation, keep section names (planned, task 5)

Find blocks that repeat on more than 30% of a report's pages. Treat them in two ways:

| Repeated text | Example | Treatment |
|---|---|---|
| Navigation | ING `Contents / ING at a glance / ...`, CBK `To our Shareholders / ... / Risk Report` | Removed from searchable text |
| Section heading in the running header | DB `Consolidated Statement of Cash Flows` | Kept as section metadata of the page/chunk |

Page number and document stay on every chunk, so citations are unaffected. Keep the cleanup conservative.
Test: run the benchmark questions before and after the cleanup and compare retrieval, especially for questions about
risk, strategy and the financial statements.

## D4. Hyphens at line ends: join only when the report confirms the word (planned, task 5)

Example: `sustain-` / `ability` (DZ 2024 p.234). When chunking joins lines, a line ending in `letter-` followed by a
line starting in lowercase is joined without the hyphen only if the joined word (`sustainability`) appears elsewhere
in the same report without a hyphen. Otherwise the hyphen stays, so real compounds such as `stronger-than-` /
`expected` (CBK 2024 p.319) are not damaged. The extracted lines and their boxes are not changed, so highlighting
still matches the PDF. PyMuPDF's own de-hyphenation flag was not chosen because it changes text without changing boxes.

## D5. Rebuild paragraphs from line-blocks for Commerzbank (planned, task 5)

In Commerzbank reports every justified line is its own PyMuPDF block (69% one-line blocks; CBK 2024 p.319: one
paragraph = 7 blocks). During chunking, consecutive blocks are merged into one paragraph when their left edges are
about aligned and the vertical gap is normal line spacing; a larger gap or an indented first line starts a new
paragraph. Blocks are taken in extraction order (which keeps the two columns apart, see `docs/extraction.md`), not
re-sorted by position across the whole page. No merging across pages at first. Headings, bullet points and table
text must not be pulled into a paragraph. Deutsche Bank, DZ BANK and ING keep their block grouping unless tests show
the same problem.

Validation: CBK 2024 p.319 should give one paragraph instead of seven blocks; also check pages with headings, lists
and tables; then compare chunk quality and retrieval.
