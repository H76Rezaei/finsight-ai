# Text extraction (tracker task 4)

## What it does

`scripts/extract_text.py` reads every PDF in `data/raw/` with PyMuPDF (`page.get_text("dict")`) and writes:

- `data/processed/pages/<report>.jsonl`: one JSON object per PDF page.
- `data/processed/text/<report>.txt`: the same text with `=== page N ===` separators, for reading by eye.

`scripts/preview_boxes.py <file> <page>` renders a page with the extracted boxes drawn on it
(blocks red and numbered in extraction order, lines blue), to check extraction visually.

Both outputs are generated files and stay out of git (`data/processed/` is ignored).

## Output format

```json
{
  "doc_id": "ing_2024_annual_report",
  "page": 28,
  "width": 1080.0, "height": 609.0,
  "blocks": [
    {"text": "Net interest income\n15,023\n15,976\n-6%",
     "bbox": [x0, y0, x1, y1],
     "lines": [{"text": "Net interest income", "bbox": [x0, y0, x1, y1]}, ...]}
  ],
  "text": "all block texts joined by blank lines"
}
```

- `page` is the 1-based PDF page index, the same numbering as `eval/questions.md`. It is not the page number printed in the
  report (DB 2024: PDF page 422 is printed page 390).
- `bbox` is in PDF points, origin at the top-left, y growing downwards. `width`/`height` let a UI scale boxes to any render size.
- Blocks are in PDF content-stream order (`sort=False`). Image blocks are dropped. Nothing is cleaned or removed:
  headers, footers and navigation menus are still in the output (see below).
- Line boxes are kept so a later chunk that starts or ends inside a block can still be highlighted line by line.

## Run on the corpus

All 8 reports: 4,267 pages, 122,559 blocks, 484,271 lines, about 14.9 M characters. About 43 s in total on the
development sandbox. Every page has a text layer: no rotated pages, no crop-box offsets, no U+FFFD replacement
characters. Near-empty pages are covers or back pages (e.g. DZ 2023 p. 1, ING 2024 p. 7, 153, 158, 446). No OCR is needed.

Checked by eye with `preview_boxes.py`: CBK 2024 p. 319, ING 2024 p. 28, DZ 2024 p. 520. Boxes sit on the text in all three.

## Where extraction is weak

These are observed in the output, not guessed.

**1. Tables lose their structure.** Each cell becomes its own line, so a row reads as label then numbers, and the column
headers are only at the top of the table.
- CBK 2024 p. 494: `Income before risk result / 6,142 / 4,724 / 240 / 11,106`. Which number is the group total
  (11,106) is only clear from the header row of segment names, far away in the text.
- DZ 2024 p. 520: `Net interest income / (33) / 4,670 / 4,333`. `(33)` is a note reference, but in the DB statements
  brackets mean negative numbers (DB 2024 p. 422: `Restructuring activities / (3) / 220 / (118)`).
- DZ 2024 p. 520: rows with an empty note column have one value fewer (`Interest income / 15,716 / 13,733`), so
  values cannot be matched to columns by position.
- Long row labels wrap onto two lines, splitting the label from itself (DB 2024 p. 422: `...equity / method investments and other / (76)`).
- Wide tables are worse: DB 2024 p. 421 (statement of changes in equity) breaks multi-line column headers into
  fragments like `compre- / hensive / income,`.

**2. Footnote markers stick to the text.** `Total net revenues²` (DB 2024 p. 44), `Net result1` (ING 2024 p. 28),
`Common Equity Tier 1 ratio2 (%)` (CBK 2024 p. 2). A plain `1` or `2` glued to a word can be misread as part of a number.

**3. "Block" is not always a paragraph.** In Commerzbank reports every justified line is its own block
(69% of CBK blocks have one line, vs 26–39% for the other banks). On CBK 2024 p. 319 one paragraph is 7 blocks.
Lines and boxes are still correct; only the grouping is finer. Chunking must group by position, not trust blocks.

**4. Headers, footers and navigation menus repeat on every page.**
- ING: the section navigation bar (`Contents / ING at a glance / ...`) is on every page: 6–8% of all ING characters.
- CBK: a side navigation list (`To our Shareholders / Corporate Responsibility / ...`) and `Commerzbank Annual Report`.
- DB and DZ: running header (`Deutsche Bank / Consolidated Statement of Cash Flows / Annual Report 2024`) and page number.
This text would add noise to keyword search (BM25) and to chunks.

**5. Hyphenation at line ends.** Words split across lines keep the hyphen: `invest- / ing`, `sustain- / ability`
(DZ 2024, about 3,300 lines end in letter + hyphen). Not every such hyphen is a split word: `stronger-than- / expected`
(CBK 2024 p. 319) is a real compound.

**6. Reading order.** Content-stream order is right for the two-column pages checked (ING 2024 p. 12 and p. 28 read the
left column, then the right). Pull quotes and navigation come at the end of the page (CBK 2024 p. 319, ING 2024 p. 28),
not where they sit visually. DB 2024 has 57 double-width pages (p. 309, 310, 421, 672–725: wide tables), not checked
in detail.

**7. Charts and images.** Image blocks are dropped, so anything shown only in a picture is lost. 168 of 4,267 pages
have an image covering more than 5% of the page (ING 2023: 42, DB 2024: 41, DZ 2024: 5); how many are charts rather
than photos is not checked yet. Charts drawn as vector graphics do have their labels and values extracted, but as loose
text without the link between a value and its bar or year.

Not checked: every page. The notes above come from the pages listed and from counts over the whole corpus.

## Left for chunking (task 5)

Removing repeated headers/footers, joining hyphenated words, merging CBK line-blocks into paragraphs, and how to keep
table rows with their column headers. Extraction keeps the raw text and boxes so these choices can be made and
measured there.
