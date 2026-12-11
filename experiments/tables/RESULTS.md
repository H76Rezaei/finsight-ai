# Table extraction comparison (tracker task 4a)

Experiment branch only; nothing here is used by the main pipeline yet.

## Setup

Four tables, chosen because the plain PyMuPDF text showed problems on them:

| Case | Table | Why it is hard |
|---|---|---|
| CBK 2024 p.494 | Segment table, 4 columns + group total | Group total is the last column; negatives as `– 166`; nil as `–`; 3-line column headers; wrapped row labels |
| DZ 2024 p.520 | Income statement | `(Note)` column with `(33)` that looks like a negative; empty note cells; negatives as `-842` |
| DB 2024 p.44 | Condensed income statement | Negatives as `(536)`; two-level headers (`2024 increase (decrease) from 2023` → `in € m.` / `in %`); footnotes `¹ ²`; `N/M` |
| ING 2024 p.28 | Consolidated results | Landscape page with a text column beside the table; footnote markers `Net result1` |

Tools (scripts in this folder, raw outputs in `out/`):

- **PyMuPDF text** – what task 4 does now (`get_text("dict")`), for reference.
- **pdfplumber** `extract_tables`, two settings: `lines` (cells from drawn lines, the default) and `text` (cells from how words line up).
- **PyMuPDF `find_tables`** (`lines` and `text`). Not in the original request; added because it costs nothing extra.
- **Docling 2.158** with TableFormer in ACCURATE mode, OCR off, PDF text used for cell content.

Install with `pip install -r experiments/tables/requirements.txt`, then run each `run_*.py` from the repo root.
Run on the cloud sandbox CPU (4 cores), one run each.

## Results

✅ correct on all 4 tables · ⚠️ partly · ❌ fails

| Check | PyMuPDF text | pdfplumber lines | pdfplumber text | PyMuPDF find_tables (lines) | Docling |
|---|---|---|---|---|---|
| Column headers matched to values | ❌ | ❌ | ⚠️ | ⚠️ | ✅ |
| Empty cells kept | ❌ | ⚠️ | ✅ | ⚠️ | ✅ |
| Negative numbers intact | ✅ | ✅ | ⚠️ | ✅ | ✅ |
| Footnote marker vs negative distinguishable | ❌ | ❌ | ⚠️ | ⚠️ | ✅ (see note) |
| Group total identifiable (CBK) | ❌ | ⚠️ | ✅ | ⚠️ | ✅ |
| No wrong values | ✅ | ✅ | ✅ | ❌ | ✅ |
| Time | 43 s for all 4,267 pages | <1 s/page | <1 s/page | <1 s/page | 5–10 s/page + ~25 s model load |

### Evidence

**pdfplumber `lines`** finds tables only where cells are drawn with lines.
CBK: the value columns are right, but the **row-label column is missing** (shaded, no lines), so `11,106` has no label.
DZ and ING: only a single column of numbers. DB: no table found.

**pdfplumber `text`** gets the value columns right on CBK, DZ and DB, and keeps DZ's empty note cells
(`| Interest income | | 15,716 | 13,733 |`). But:
- row labels are cut into pieces across columns: `| Net interest inc | ome | ... |`
- it takes the whole page as one table: on ING the paragraph text next to the table is mixed into the rows
- DB's last column loses its closing bracket: `(0`, `(3`, `(100` instead of `(0)`, `(3)`, `(100)`

**PyMuPDF `find_tables` (`lines`)**:
- DZ: note numbers merged into the label (`Net interest income<br>(33)`), and **wrong values** on wrapped rows:
  `Gains and losses on investments held by insurance companies ... (39) | 5,094 | 5,094` – the 2023 value should be
  `2,998`, which ends up on a separate row with an empty 2024 cell.
- DB: the `in € m.` and `in %` sub-columns are merged into one cell: `(536)<br>(4)`.
- ING: `2023` and `Change` merged: `15,976<br>-6%`.
- CBK: same as pdfplumber `lines` (row labels missing).

**Docling**: one clean table per page; all four compared with the page images.
- CBK: `| Income before risk result | 6,142 | 4,724 | 240 | 11,106 |` under the header
  `| 2024 Ι €m | Private and Small Business Customers | Corporate Clients | Others and Consolidation | Group |`.
  Multi-line headers and wrapped labels are joined.
- DZ: `(Note)` is its own column, `(33)` sits under it, and rows without a note have an empty cell.
  Net profit attributable to shareholders: `| Shareholders of DZ BANK | | 2,221 | 2,130 |`.
- DB: two-level headers are flattened into one name per column, e.g. `2024 increase (decrease) from 2023 - in %`.
  Brackets kept: `(536)`, `(1,514)`.
- ING: the table is separated from the text column beside it; footnotes come out below the table.
- `check_numbers.py`: every one of the 368 numeric cells Docling produced appears on the PDF page
  (no invented or garbled numbers). This does not prove each number is in the right cell; that was checked by eye.

Note on footnotes in Docling: DB keeps the superscript (`income¹`), but ING and CBK come out as
`Net result 1` and `Average capital employed 1`. The digit is in the label cell, not a value cell, so it no longer
looks like part of a number, but it is still a plain digit.

Docling also turns `– 166` (en dash) into `- 166`, and nil `–` into `-`. A lone `-` means nil, `- 166` means −166.

## Costs of Docling

- Install: PyTorch (1.2 GB) + models from Hugging Face (about 0.5 GB); `huggingface.co` must be reachable.
- Speed on this CPU: 5–10 s per page after loading. All 4,267 pages would take roughly 6–12 hours; how many pages
  actually contain tables has not been counted yet.

## Limits of this test

- Only 4 tables, all income-statement style. The wide DB tables (e.g. statement of changes in equity, p.421)
  and tables without any lines were not tested.
- One Docling setting (ACCURATE), one run.
- Docling's cell positions (bounding boxes, needed for highlighting) were not checked.

## Takeaway

On these four tables Docling is the only tool that passes every check. pdfplumber and PyMuPDF `find_tables` each
fail at least one check on most tables, and `find_tables` produced a wrong value. Docling's cost is speed and install
size, so a realistic use is to run it only on pages that contain tables and keep PyMuPDF for the rest.
