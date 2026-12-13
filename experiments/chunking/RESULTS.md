# Chunking: no overlap vs overlap (tracker task 5)

Chosen by the project owner: structure-aware chunks of whole paragraphs from one page, ~400 tokens, built twice:
without overlap (`s400_o0`) and with ~50 tokens of overlap (`s400_o50`, the last lines of the previous chunk on the
same page are repeated). Code: `src/finsight/paragraphs.py`, `src/finsight/chunks.py`; build with
`scripts/build_paragraphs.py` then `scripts/build_chunks.py`; compare with `python experiments/chunking/compare.py`.

## The chunks

| Variant | Chunks | Tokens per chunk (median / p10 / p90 / max) |
|---|---|---|
| s400_o0 | 9,708 | 318 / 104 / 393 / 400 |
| s400_o50 | 10,006 (+3%) | 322 / 126 / 395 / 448 |

Tokens are approximate (words, numbers and punctuation marks count one each); the embedding model is not chosen yet.
An overlap chunk can exceed 400 by up to the 50 carried tokens. Overlap adds only 3% chunks because most pages hold
one or two chunks and overlap only happens between chunks of the same page.

## How it was measured

- **Search:** BM25 (`rank_bm25.BM25Okapi`, default parameters), lower-cased word tokens, a small stop-word list.
  This is a stand-in until vector search (task 6) and the real BM25 step (task 7).
- **Questions:** the 10 benchmark questions in `eval/questions.md`, as written.
- **Relevant = right page:** a retrieved chunk counts as relevant if its report and PDF page are listed in
  `eval/evidence_pages.json` (copied from "Where the answer is"). These pages were found by text search and have
  **not been checked by hand** yet.
- **Two search scopes:** *corpus* searches all 8 reports; *report* searches only the report(s) that hold the evidence,
  as if a bank/year filter had picked the right report. The second isolates chunking from the separate problem of
  finding the right report.
- **Baseline `raw_s400_o0`:** the same packing on the blocks exactly as extracted (no menu/header removal, no
  Commerzbank paragraph rebuilding, no hyphen joining): "before cleanup".
- **`+section`:** same chunks, but BM25 also indexes the chunk's section name (running header) in front of its text.

Metrics (mean over the 10 questions): **hit@K** = at least one relevant chunk in the top K; **recall@K** = share of
the question's evidence pages found in the top K; **precision@K** = share of the top K that is relevant.

## Results

| Search in | Variant | hit@5 | hit@10 | recall@5 | recall@10 | precision@5 | precision@10 |
|---|---|---|---|---|---|---|---|
| corpus | raw (before cleanup) | 0.10 | 0.30 | 0.10 | 0.30 | 0.02 | 0.03 |
| corpus | s400_o0 | 0.10 | 0.20 | 0.10 | 0.20 | 0.02 | 0.02 |
| corpus | s400_o50 | 0.00 | 0.20 | 0.00 | 0.20 | 0.00 | 0.02 |
| corpus | s400_o0+section | 0.10 | 0.20 | 0.10 | 0.20 | 0.02 | 0.02 |
| corpus | s400_o50+section | 0.00 | 0.20 | 0.00 | 0.20 | 0.00 | 0.02 |
| report | raw (before cleanup) | 0.30 | 0.40 | 0.30 | 0.40 | 0.08 | 0.06 |
| report | s400_o0 | 0.20 | 0.40 | 0.20 | 0.40 | 0.06 | 0.06 |
| report | s400_o50 | 0.30 | 0.50 | 0.30 | 0.45 | 0.08 | 0.07 |
| report | s400_o0+section | 0.20 | 0.40 | 0.20 | 0.40 | 0.06 | 0.05 |
| report | s400_o50+section | 0.30 | 0.50 | 0.30 | 0.45 | 0.08 | 0.06 |

Rank of the first relevant chunk, report scope (— = not in the top 50):

| Q | raw | s400_o0 | s400_o50 |
|---|---|---|---|
| 1 DB total net revenues | 17 | 13 | 9 |
| 2 CBK total income | — | — | — |
| 3 DZ net profit attributable | 7 | 6 | 7 |
| 4 ING operating expenses | — | — | — |
| 5 CBK CET1 ratio | 1 | 2 | 2 |
| 6 DB operating cash flow | 1 | 7 | 2 |
| 7 DB risks | 31 | — | — |
| 8 CBK strategy 2025 | 16 | 46 | — |
| 9 DB revenues/profit 2022–24 | 2 | 2 | 3 |
| 10 cross-bank income | — | — | — |

Full top-10 lists per question: `out/results.json`.

## What this shows, and what it does not

- **No winner between overlap and no overlap.** With 10 questions one question is 0.10 of a score. Overlap is ahead
  by one question in the report scope (hit@10 0.50 vs 0.40: Q6 moves from rank 7 to 2) and behind by one in the
  corpus scope at K=5. That is within noise. The choice should be made again with vector search (task 6), hybrid
  search (task 8) and the golden set (task 11).
- **BM25 on the questions as written is weak here.** 4 of 10 questions (2, 4, 7, 10) find no evidence page in the top
  50 even inside the right report. Most answers sit in tables (key figures, income statements, segment tables) where
  the text is a run of numbers and the question's wording ("total income", "operating expenses") is not used. Searching
  all 8 reports also mixes up years: FY2023 reports compete for FY2024 questions.
- **Cleanup did not improve BM25 on these questions, and partly hurt.** The raw text keeps the running header
  ("Consolidated Statement of Cash Flows", "Risks and Opportunities / Risks") inside the chunk, which helped Q6 (rank 1
  vs 7) and Q7 (rank 31 vs not found). Indexing the section name again (`+section`) gave back little (Q7 rank 27;
  Q6 rank 9). Cleanup is still needed for what BM25 does not measure here: ING's menu was 7.8% of its text, CBK
  sentences were split over blocks, and hyphenated words were broken.
- **Page-level relevance is lenient.** For Q5 the chunk at rank 2 is the CBK p.2 footnote that *defines* the CET1
  ratio; the chunk with the actual figure (`Common Equity Tier 1 ratio2 (%) 15.1`) is rank 5. It counts as a hit
  because both are on p.2.
- **Footnote marker check (D2), one question only:** writing `ratio2` as `ratio[2]` in that chunk moves it from rank
  5 to 4. A small effect on one question; not enough to justify the fix yet.

**Not measured:** answer correctness and citation accuracy. Both need generated answers (task 9) and reference
answers (task 11). Tables from Docling are not in these chunks yet (full run pending); table questions should be
re-measured once they are.
