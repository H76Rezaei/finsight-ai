# Full Docling table run: validation (2026-12-13)

The full run of `scripts/extract_tables.py` (runner commit 459f660) was done on the project owner's laptop and
uploaded as `tables.zip` (output of `data/processed/tables/`). CBK 2024 and DZ 2024 were split into page ranges
that ran in parallel and were merged afterwards; the parts are kept in `tables/parts_merged/`.

Checked with `python scripts/validate_tables.py` (needs the PDFs in `data/raw/` and the unzipped output in
`data/processed/tables/`).

## Coverage and consistency

| Report | PDF pages | Pages with tables | Tables | Cells | Cell text matches PDF | Pages recorded twice |
|---|---:|---:|---:|---:|---:|---:|
| commerzbank_2023 | 428 | 247 | 326 | 24,035 | 98.0% | 0 |
| commerzbank_2024 | 548 | 317 | 422 | 51,956 | 96.8% | 17 |
| deutsche_bank_2023 | 515 | 257 | 399 | 34,729 | 98.4% | 0 |
| deutsche_bank_2024 | 737 | 368 | 556 | 52,547 | 96.4% | 0 |
| dz_bank_2023 | 430 | 190 | 291 | 19,843 | 98.8% | 0 |
| dz_bank_2024 | 762 | 420 | 553 | 41,672 | 96.9% | 15 |
| ing_2023 | 401 | 180 | 291 | 18,495 | 99.0% | 0 |
| ing_2024 | 446 | 224 | 340 | 21,381 | 96.8% | 0 |
| **Total** | **4,267** | **2,203** | **3,178** | **264,658** | | |

- Every PDF page has exactly one finished record; no page has an error; no page numbers outside the PDF.
- The 32 pages recorded twice (CBK 2024, DZ 2024: overlap between the parallel parts) hold identical tables both
  times, so the merge lost or changed nothing.
- Each final `<report>.jsonl` is identical to what its progress file gives (same tables, page order).
- Every page in the 7 part files matches the merged file. The DZ 2024 merge log ends in a Windows
  "file in use" error while moving part A3 into `parts_merged/`; the content check above shows the merged file
  is complete anyway.
- Table numbering per page is 0..k, every cell lies inside its table's grid, every table box lies inside its page.
- Table count matches the run summary (3,178).

## Do the boxes point at the right text?

For each cell with a box, the PDF words under that box (PyMuPDF) were compared to the cell text, ignoring
spaces and punctuation. 96-99% match per report. Numbers only (2024 reports): CBK 97.8%, DB 94.3%, DZ 96.6%,
ING 98.5% exact. The rest are mostly:

- two cells merged into one by Docling, e.g. `33,867.2 73,234.1` (CBK 2024 p.110);
- tables of contents detected as tables (DZ 2023/2024 p.8-9, DB 2024 p.91), where text and page numbers get mixed;
- rotated column headers (no horizontal PDF words under the box);
- the check itself: long cells whose box is slightly tighter than the text, or PDF words that PyMuPDF glues together.

Cell boxes outside their table box (> 5 pt): mostly DZ 2024 p.382-403 and ING 2024 p.394, a few hundred cells
in total. Not investigated further; they do not affect text, only highlighting.

## Benchmark tables (by eye)

- CBK 2024 p.494 (Q2, Q10): segment table, 25 x 5, all rows and the "Income before risk result" Group value
  11,106 correct.
- DZ 2024 p.520 (Q3): income statement, 31 x 4, "Attributable to: Shareholders of DZ BANK 2,221 / 2,130" correct.
- DB 2024 p.422 (Q6): cash flow statement, 65 x 4, "Net cash provided by (used in) operating activities
  (28,584) / 5,606 / (2,113)" correct.

## Weak spots (seen, not measured)

- Multi-level column headers are often mangled. DB 2024 p.196: the header "Dec 31, 2023 / Gross Carrying
  Amount / Allowance for Credit Losses" ends up joined into every column name, with "31, 2023" only in the last
  column. DB p.422: the first body row "Profit (loss) 3,505 4,892 5,659" was taken as a second header row.
- Row labels that wrap over two lines are sometimes split into two rows, the first one empty
  (DB p.422 "Gain on sale of financial assets ... equity / method investments and other").
- Some rows merged: DB p.422 "Net cash received in (paid for) business combinations/divestitures Other, net |
  3 (1,375)" holds two rows.
- Table of contents pages are detected as tables (see above). They should not become table chunks.
