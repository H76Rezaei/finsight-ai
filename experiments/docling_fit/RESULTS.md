# Fitting Docling into the pipeline (tracker task 4b)

Decision (project owner): **PyMuPDF for ordinary text, Docling for tables.** This folder checks what that costs and
how the two outputs fit together. Side branch only; not merged into main.

Install: `pip install -r experiments/tables/requirements.txt`. Run from the repo root after `scripts/extract_text.py`.

## 1. How many pages contain tables?

Running Docling on 4,267 pages just to find tables would cost most of the time we want to save, so pages are first
scored cheaply from the PyMuPDF output (`detect.py`): the number of lines that are only a number, percentage,
bracketed/dashed negative, `N/M` or a lone dash.

The scores split cleanly: 4,162 pages have at least 1 such line, but only 2,134 have 4 or more, and 2,041 have 8 or more.
Threshold used: **4 or more → table page.**

| Report | Pages | Pages with score ≥ 4 | Share |
|---|---|---|---|
| Commerzbank 2023 | 428 | 245 | 57% |
| Commerzbank 2024 | 548 | 313 | 57% |
| Deutsche Bank 2023 | 515 | 249 | 48% |
| Deutsche Bank 2024 | 737 | 350 | 47% |
| DZ BANK 2023 | 430 | 177 | 41% |
| DZ BANK 2024 | 762 | 407 | 53% |
| ING 2023 | 401 | 172 | 43% |
| ING 2024 | 446 | 221 | 50% |
| **Total** | **4,267** | **2,134** | **50%** |

### Is the detector right? (`sample_docling.py`, out/sample.jsonl)

Docling was run on a random sample of 75 pages (seed 42), 25 per score band, as the reference:

| Score | Pages in corpus | Sampled | Docling found a table | Mean time | Median time |
|---|---|---|---|---|---|
| 0–3 | 2,133 | 25 | 1 (4%) | 3.3 s | 1.3 s |
| 4–11 | 174 | 25 | 17 (68%) | 2.4 s | 2.2 s |
| 12+ | 1,960 | 25 | 25 (100%) | 10.7 s | 7.4 s |

- Missed by the detector: DZ 2023 p.74, a table made only of words (risk types and definitions), no numbers.
  The detector cannot see word-only tables.
- False alarms: pages in the 4–11 band with a few numbers but no table (8 of 25).
- Rough estimate of table pages in the corpus: 1,960 + 68% × 174 + 4% × 2,133 ≈ **2,160 pages (about half)**.
  The 4% comes from 1 page in 25, so it is very uncertain (anything from roughly 0% to 20% would fit).

## 2. How long would Docling take?

Using the sample means on this sandbox (4 CPU cores, no GPU):

| What Docling runs on | Pages | Estimated time |
|---|---|---|
| Pages with score ≥ 4 | 2,134 | 1,960 × 10.7 s + 174 × 2.4 s ≈ **5.9 h** |
| All pages | 4,267 | the above + 2,133 × 3.3 s ≈ **7.9 h** |

Table pages are where the time goes (the table model runs only when a table is found), so the detector saves only about
a quarter of the time. The model load (about 25 s) happens once per run. These are estimates from 75 pages, not a full run.

## 3. Page numbers and cell positions

Docling gives every table a page number (`prov.page_no`, 1-based, same as ours) and a box, and every cell a box.
Checked on the four test tables (`check_cases.py`): every cell has a box (125/125, 108/108, 195/195, 73/73).

**Trap found:** Docling gives the *table* box with a **bottom-left** origin (y counted from the bottom of the page) but the
*cell* boxes with a **top-left** origin. `finsight/tables.py` converts both to our convention (top-left, PDF points).
Example, CBK 2024 p.494: Docling `t=707.02, b=273.91` (bottom-left) becomes `y0=134.98, y1=568.09`.
A unit test pins this conversion.

The converted boxes were drawn on the pages (`out/*_cells.png`): table box green, cell boxes blue. They sit on the
right cells on all four pages.

## 4. Storing and reading tables back

`src/finsight/tables.py` stores one JSON line per table: `doc_id`, `page`, `index` (n-th table on the page), `bbox`,
`n_rows`, `n_cols`, and every cell with `row`, `col`, spans, `text`, `bbox`, and whether it is a column or row header.

- Save → load gives back exactly the same tables (checked on the four test tables and in unit tests).
- From the stored cells we can rebuild the grid, the markdown, and one **self-contained line per row**:

  `Income before risk result | Private and Small Business Customers: 6,142; Corporate Clients: 4,724; Others and Consolidation: 240; Group: 11,106`

  `Net interest income | (Note): (33); 2024: 4,670; 2023: 4,333`

  Each number keeps its row and column name even if the row ends up alone in a chunk. Two-level headers become one name,
  e.g. `2024 increase (decrease) from 2023 - in %`.

## 5. How the two outputs fit together

```
PDF ──► PyMuPDF (all pages, 45 s) ──► pages/<report>.jsonl   text blocks + line boxes
  └──► Docling (table pages, ~6 h) ─► tables/<report>.jsonl  table + cell boxes

chunking (task 5):
  ordinary text = PyMuPDF blocks minus lines inside a Docling table box   (text_outside_tables)
  table chunks  = Docling rows (row_texts), with the table's page and cell boxes for highlighting
```

Removing the table region from the PyMuPDF text means a table is stored once, not twice. On the test pages this kept
exactly the non-table text: e.g. ING p.28 keeps the six paragraphs beside the table, the footnotes, the menu and the
footer (60 of 133 lines); CBK p.494 keeps only the header and the footnote (3 of 137 lines).

## Decision and full run

Docling runs on **all pages** (~8 h): completeness over the ~2 h saved, and it also catches word-only tables.

`scripts/extract_tables.py` does the run and can be stopped and restarted (`src/finsight/table_run.py`):
each finished page is written as one line to `data/processed/tables/<report>.progress.jsonl` and flushed to disk;
a restart skips those pages, redoes a page whose line was cut off mid-write, and retries pages that raised an error.
The final `<report>.jsonl` (one table per line) is written only when every page is done.

Tested: unit tests simulate a crash, a half-written line and a failing page (`tests/test_table_run.py`).
Real test on ING 2024: killed with `kill -9` after 40 pages, restarted, it continued at page 41 and was killed again
at page 73; the progress file then held 73 pages with no duplicates.

## Open decisions

1. **Where Docling runs:** it is a one-off batch job; the output is a generated file like the PyMuPDF output.
2. **Table captions:** the title above a table ("Condensed consolidated statement of income") is ordinary text, not
   part of the Docling table. Chunking should attach it to the table's rows.

## Not tested

- Docling on the wide DB tables (e.g. p.421) and on word-only tables.
- A full run; times are estimates from 75 pages.
- Whether every Docling cell box is right; four tables were checked by eye.
