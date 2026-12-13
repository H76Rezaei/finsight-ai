# Docling tables as chunks: retrieval before/after (D10, 2026-12-13)

Code: `src/finsight/table_chunks.py`, `scripts/build_chunks.py`, `experiments/tables_in_chunks/compare.py`.
Raw numbers and top-10 lists: `out/results_bm25.json`, `out/results_bge_m3.json` (all four chunk sets, both methods),
printed tables in `out/run_log_bge_m3.txt`.

## Chunk sets

| Name | What | Chunks | of which table chunks |
|---|---|---:|---:|
| `s400_o0` | text chunks only (before; D8) | 9,708 | 0 |
| `s400_o0_tables` | text chunks + table chunks with a first line "<bank> <year> Annual Report, p.N" | 16,438 | 6,730 |
| `s400_o0_tables_replace` | as above, PyMuPDF lines inside table boxes removed from the text chunks | 14,120 | 6,730 |
| `s400_o0_tables_nolabel` | text chunks + table chunks without that line (**chosen**) | 16,280 | 6,572 |

3,178 tables; 33 tables of contents / disclosure indexes skipped. Tables with more than 6 columns write rows as
`label | v1 | v2 ...` (a first version that repeated every column name per value turned DB 2024 p.421, 17 columns,
into 49 chunks and pushed such tables into unrelated BM25 results; that version was only measured with BM25 and is
not in the tables below).

Setup as in `experiments/bm25/RESULTS.md`: 10 benchmark questions in English and German, page-level relevance
(`eval/evidence_pages.json`), *corpus* = all 8 reports, *report* = only the evidence report(s). bge-m3 exact cosine
search (same as Qdrant, task 6). 10 questions: a difference of one question is noise.

## hit@10 (recall@10 in brackets)

| Search in | Method | Questions | before | tables (label) | replace (label) | tables, no label |
|---|---|---|---|---|---|---|
| corpus | BM25 | en | 0.70 (0.24) | 0.70 (0.23) | 0.70 (0.24) | **0.80 (0.34)** |
| corpus | BM25 | de→en (MT) | 0.60 (0.11) | 0.60 (0.20) | 0.60 (0.22) | 0.60 (0.11) |
| corpus | bge-m3 | en | 0.80 (0.21) | 0.70 (0.24) | 0.70 (0.24) | **0.90 (0.31)** |
| corpus | bge-m3 | de | 0.80 (0.22) | 0.70 (0.25) | 0.70 (0.25) | **0.90 (0.29)** |
| report | BM25 | en | 0.80 (0.42) | 0.80 (0.44) | 0.80 (0.44) | 0.80 (0.42) |
| report | BM25 | de→en (MT) | 0.70 (0.31) | 0.70 (0.41) | 0.70 (0.43) | 0.80 (0.39) |
| report | bge-m3 | en | 0.80 (0.28) | 0.70 (0.26) | 0.70 (0.26) | **0.90 (0.38)** |
| report | bge-m3 | de | 0.80 (0.31) | 0.70 (0.27) | 0.70 (0.27) | **0.90 (0.37)** |

German questions as asked with BM25 stay at 0.10 / 0.10-0.20 in every set (D9: an LLM rewrite fixes that in task 15).

## First relevant rank, English, all reports (— = not in top 50)

| Q | BM25 before | BM25 tables | BM25 no label | bge-m3 before | bge-m3 tables | bge-m3 no label |
|---|---|---|---|---|---|---|
| 1 | 2 | 1 | 2 | 3 | 1 | 3 |
| 2 | 2 | 2 | 2 | 3 | 32 | 8 |
| 3 | 43 | 11 | 7 | 19 | 47 | 19 |
| 4 | 1 | 1 | 1 | 3 | 13 | 3 |
| 5 | 3 | 4 | 3 | 2 | 2 | 2 |
| 6 | 9 | 3 | 6 | — | 1 | 6 |
| 7 | — | — | — | 2 | 6 | 2 |
| 8 | — | 47 | — | 2 | 2 | 2 |
| 9 | 5 | 6 | 5 | 3 | 1 | 2 |
| 10 | 8 | 10 | 8 | 5 | 4 | 1 |

## What this shows

- **The report line hurt bge-m3.** With "Commerzbank 2024 Annual Report, p.314" as first line, bge-m3 ranked
  nearly every table chunk of the asked-for bank and year above the right page: for Q2 the whole top 8 (report scope)
  were Commerzbank 2024 table chunks, none the right page. Text chunks carry no such line, so it was an unfair
  advantage. Bank, year and page stay in the chunk metadata (report filter, citations).
- **Without it, tables help both methods.** bge-m3 hit@10 0.80 → 0.90 in English and German; Q6 (cash flow) goes
  from not found to rank 6, Q10 (cross-bank) from 5 to 1. BM25 over all reports 0.70 → 0.80; Q3 (DZ net profit)
  43 → 7.
- **Still weak:** Q2 with bge-m3 drops 3 → 8 (still in the top 10). Q3 with bge-m3 stays at 19. With the label,
  bge-m3 found Q6 at rank 1, so the table chunk itself is good; only the competition changed.
- **Keep both vs replace:** identical for bge-m3, within one question for BM25. Kept "keep both" (D10); replace was
  only measured with the report line and should be re-checked on the golden set.
- Not measured: answer correctness and citation accuracy (need tasks 9 and 11).
