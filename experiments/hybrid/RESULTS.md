# Hybrid search: BM25 + bge-m3 fused with Reciprocal Rank Fusion (tracker task 8)

Code: `src/finsight/hybrid.py` (`rrf_fuse`, `SparseIndex`, `HybridSearcher`, `open_default`),
`src/finsight/bge_m3.py` (bge-m3 dense + sparse vectors in one pass), `scripts/embed_bge_m3.py`,
`experiments/hybrid/compare.py`, `experiments/hybrid/check_qdrant_fusion.py`. Tests: `tests/test_hybrid.py`.
Raw numbers and top-10 lists: `out/results_<chunk set>.json`.

**Decision (D11, project owner, 2026-12-13): BM25 + dense with RRF, k = 60, top 50 from each.** Chosen after the
first run (text chunks only, section "First run" below) and confirmed by the re-run on the current chunk set.

The experiment ran twice:
1. **Current chunk set `s400_o0_tables_nolabel`** (text chunks + Docling table chunks, D10; 16,280 chunks).
   Re-run after D10 was merged to main. Section "Re-run" below.
2. **First run on `s400_o0`** (text chunks only, 9,708 chunks), the basis of the decision. Kept below for the record.

## Re-run on text + table chunks (`s400_o0_tables_nolabel`)

Same setup as the first run. Only the 6,454 new chunk texts were embedded (16 min); dense results equal the bge-m3
numbers in `experiments/tables_in_chunks/RESULTS.md` (e.g. English corpus hit@10 0.90, Q6 rank 6).

### English

| Search in | Method | hit@5 | hit@10 | recall@5 | recall@10 | precision@5 | precision@10 |
|---|---|---|---|---|---|---|---|
| corpus | BM25 | 0.50 | 0.80 | 0.08 | 0.34 | 0.12 | 0.14 |
| corpus | dense | 0.70 | 0.90 | 0.12 | 0.31 | 0.22 | 0.22 |
| corpus | sparse | 0.80 | 0.80 | 0.32 | 0.39 | 0.34 | 0.29 |
| corpus | RRF BM25+dense | 0.70 | 0.90 | 0.29 | 0.34 | 0.20 | 0.17 |
| corpus | RRF sparse+dense | 0.70 | 0.80 | 0.22 | 0.29 | 0.26 | 0.21 |
| corpus | RRF BM25+sparse+dense | 0.90 | 1.00 | 0.31 | 0.36 | 0.26 | 0.23 |
| corpus | RRF BM25+dense k=10 | 0.90 | 1.00 | 0.31 | 0.37 | 0.24 | 0.17 |
| report | BM25 | 0.80 | 0.80 | 0.37 | 0.42 | 0.40 | 0.28 |
| report | dense | 0.80 | 0.90 | 0.27 | 0.38 | 0.36 | 0.33 |
| report | sparse | 0.80 | 0.80 | 0.35 | 0.44 | 0.44 | 0.36 |
| report | RRF BM25+dense | 0.70 | 1.00 | 0.23 | 0.45 | 0.30 | 0.34 |
| report | RRF sparse+dense | 0.70 | 1.00 | 0.24 | 0.48 | 0.34 | 0.35 |
| report | RRF BM25+sparse+dense | 0.80 | 1.00 | 0.25 | 0.43 | 0.34 | 0.34 |
| report | RRF BM25+dense k=10 | 0.90 | 1.00 | 0.28 | 0.45 | 0.40 | 0.34 |

First relevant rank, English, report scope (— = not in top 50):

| Q | BM25 | dense | sparse | RRF BM25+dense | RRF sparse+dense | RRF BM25+sparse+dense |
|---|---|---|---|---|---|---|
| 1 DB total net revenues | 1 | 2 | 1 | 1 | 1 | 1 |
| 2 CBK total income | 2 | 7 | 12 | 2 | 3 | 2 |
| 3 DZ net profit attributable | 4 | 13 | 5 | 6 | 10 | 6 |
| 4 ING operating expenses | 1 | 3 | 16 | 1 | 6 | 4 |
| 5 CBK CET1 ratio | 1 | 1 | 1 | 1 | 1 | 1 |
| 6 DB operating cash flow | 1 | 5 | 2 | 1 | 2 | 1 |
| 7 DB risks | 41 | 1 | 1 | 6 | 1 | 5 |
| 8 CBK strategy 2025 | 40 | 1 | 1 | 7 | 1 | 9 |
| 9 DB revenues/profit 2022–24 | 2 | 1 | 1 | 3 | 1 | 2 |
| 10 cross-bank income | 5 | 1 | 3 | 1 | 7 | 3 |

Corpus scope:

| Q | BM25 | dense | sparse | RRF BM25+dense | RRF sparse+dense | RRF BM25+sparse+dense |
|---|---|---|---|---|---|---|
| 1 DB total net revenues | 2 | 3 | 1 | 2 | 2 | 2 |
| 2 CBK total income | 2 | 8 | 14 | 2 | 3 | 2 |
| 3 DZ net profit attributable | 7 | 19 | 5 | 3 | 11 | 3 |
| 4 ING operating expenses | 1 | 3 | 18 | 1 | 6 | 3 |
| 5 CBK CET1 ratio | 3 | 2 | 2 | 2 | 2 | 2 |
| 6 DB operating cash flow | 6 | 6 | 2 | 1 | 3 | 1 |
| 7 DB risks | — | 2 | 2 | 6 | 2 | 3 |
| 8 CBK strategy 2025 | — | 2 | 1 | 11 | 2 | 8 |
| 9 DB revenues/profit 2022–24 | 5 | 2 | 1 | 8 | 2 | 5 |
| 10 cross-bank income | 8 | 1 | 3 | 1 | 12 | 3 |

### German as asked (BM25 gets German text)

| Search in | Method | hit@5 | hit@10 | recall@5 | recall@10 | precision@5 | precision@10 |
|---|---|---|---|---|---|---|---|
| corpus | BM25 | 0.10 | 0.10 | 0.01 | 0.01 | 0.02 | 0.01 |
| corpus | dense | 0.80 | 0.90 | 0.24 | 0.29 | 0.32 | 0.30 |
| corpus | RRF BM25+dense | 0.80 | 0.80 | 0.20 | 0.25 | 0.24 | 0.19 |
| corpus | RRF sparse+dense | 0.70 | 0.80 | 0.24 | 0.28 | 0.28 | 0.22 |
| corpus | RRF BM25+sparse+dense | 0.70 | 0.70 | 0.24 | 0.28 | 0.30 | 0.21 |
| report | BM25 | 0.10 | 0.10 | 0.03 | 0.03 | 0.06 | 0.03 |
| report | dense | 0.90 | 0.90 | 0.28 | 0.35 | 0.48 | 0.40 |
| report | RRF BM25+dense | 0.80 | 0.90 | 0.25 | 0.35 | 0.34 | 0.32 |
| report | RRF sparse+dense | 0.70 | 0.80 | 0.28 | 0.31 | 0.34 | 0.27 |
| report | RRF BM25+sparse+dense | 0.60 | 0.70 | 0.22 | 0.31 | 0.28 | 0.26 |

First relevant rank, German, report scope:

| Q | dense | RRF BM25+dense |
|---|---|---|
| 1 DB total net revenues | 2 | 1 |
| 2 CBK total income | 5 | 3 |
| 3 DZ net profit attributable | 26 | — |
| 4 ING operating expenses | 2 | 3 |
| 5 CBK CET1 ratio | 1 | 1 |
| 6 DB operating cash flow | 1 | 3 |
| 7 DB risks | 2 | 7 |
| 8 CBK strategy 2025 | 1 | 1 |
| 9 DB revenues/profit 2022–24 | 1 | 1 |
| 10 cross-bank income | 2 | 5 |

### German, BM25 on the machine translation (stand-in for the task-15 rewrite)

| Search in | Method | hit@5 | hit@10 | recall@5 | recall@10 | precision@5 | precision@10 |
|---|---|---|---|---|---|---|---|
| corpus | BM25 | 0.40 | 0.60 | 0.08 | 0.11 | 0.10 | 0.09 |
| corpus | dense | 0.80 | 0.90 | 0.24 | 0.29 | 0.32 | 0.30 |
| corpus | RRF BM25+dense | 0.80 | 1.00 | 0.30 | 0.37 | 0.18 | 0.20 |
| corpus | RRF BM25+sparse+dense | 0.80 | 0.90 | 0.29 | 0.38 | 0.26 | 0.24 |
| report | BM25 | 0.70 | 0.80 | 0.22 | 0.39 | 0.26 | 0.26 |
| report | dense | 0.90 | 0.90 | 0.28 | 0.35 | 0.48 | 0.40 |
| report | RRF BM25+dense | 0.70 | 1.00 | 0.25 | 0.48 | 0.34 | 0.33 |
| report | RRF BM25+sparse+dense | 0.80 | 0.90 | 0.26 | 0.42 | 0.38 | 0.34 |

### Evidence pages

Checked every page in the top 10 of any row of the re-run that is in an evidence report, not an evidence page, and
not judged before (38 question/page pairs), with the same rule and figure search as below. **None added.** Examples:
ING 2024 p.252 for Q4 has "12,121" but as the 2023 value of "Trading assets, loans and receivables", not operating
expenses. CBK 2024 p.544 for Q8 is the five-year income statement, no strategy. New Q7 pages (DB p.52, 418, 512, 735)
are outside the "Risks" part (p.76–87).

### Qdrant's built-in fusion (dense + sparse)

Same top 10 as `rrf_fuse` for 19 of 20 questions (same order for 18; EN Q6 swaps two chunks with equal score);
German Q1 differs in one chunk at the end of the top 10.

### What changed with table chunks

- **Dense alone got better** (English report hit@10 0.80 → 0.90; Q6 cash flow table now rank 5 instead of missing),
  so hybrid's margin is smaller.
- **BM25 + dense still has the best top 10 within the right report:** English hit@10 1.00 vs 0.90 (dense), recall@10
  0.45 vs 0.38. Q2 (CBK income) 7 → 2, Q3 13 → 6, Q6 5 → 1, Q10 1 → 1.
- **Same cost as before:** Q7 and Q8 move from rank 1 to 6–7; English report hit@5 0.80 → 0.70. Reranker: task 10.
- **Over all reports** BM25 + dense equals dense on hit@10 (0.90) and has more relevant pages in the top 5
  (recall@5 0.29 vs 0.12). BM25 + sparse + dense now reaches 1.00, and sparse + dense ties BM25 + dense within the
  right report (1.00, recall@10 0.48 vs 0.45). These differences are one question or less: noise at this size. The
  chosen setup stays; task 13 can re-test sparse on the golden set.
- **German as asked: BM25 must stay off.** BM25 + dense vs dense: corpus hit@10 0.90 → 0.80, report hit@5
  0.90 → 0.80, Q3 drops out of the top 50. With the translated BM25 query, hybrid beats dense (report hit@10
  1.00 vs 0.90, recall@10 0.48 vs 0.35), as in the first run.
- Speed: bge-m3 query encoding 48 ms; BM25 0.9 ms; dense 2.0 ms; RRF
  0.6 ms (median per query).

## First run on text chunks only (`s400_o0`)

Raw numbers: `out/results_s400_o0.json`.

### Setup

- **Chunks:** `s400_o0` (9,708 chunks, D8). **Questions:** the 10 benchmark questions, English and German.
- **Single methods**, top 50 each: BM25 (task 7); bge-m3 **dense** (exact cosine; same ranking as Qdrant, task 6);
  bge-m3 **sparse** (the model's learned per-token weights, score = sum of query weight × chunk weight over shared
  tokens; same as FlagEmbedding's `BGEM3FlagModel`, computed here from `sparse_linear.pt` without that library).
- **Fusion:** RRF, `score = Σ 1/(k + rank)`, k = 60, over the top 50 of each method; each chunk appears once.
  One extra row uses k = 10 to see how sensitive the result is to k.
- **German:** BM25 gets the German question as asked (today's behaviour), and in a second set the opus-mt-de-en
  translation from task 7 as a stand-in for the planned LLM rewrite (D9, task 15). Dense and sparse always get the
  original question.
- **Scopes:** *corpus* = all 8 reports; *report* = every method searches only the report(s) holding the evidence (as
  the bank/year filter will), then fusion. **Relevance:** page-level, `eval/evidence_pages.json`.
- bge-m3 re-embedded in this sandbox in one pass for dense + sparse (25 min, 9,498 unique chunk texts, bf16 CPU).
  Dense vectors from this pass match the sentence-transformers vectors of task 6 (cosine 1.0000 on a check).

### English questions

| Search in | Method | hit@5 | hit@10 | recall@5 | recall@10 | precision@5 | precision@10 |
|---|---|---|---|---|---|---|---|
| corpus | BM25 | 0.50 | 0.70 | 0.11 | 0.24 | 0.16 | 0.13 |
| corpus | dense | 0.80 | 0.80 | 0.15 | 0.21 | 0.28 | 0.20 |
| corpus | sparse | 0.70 | 0.70 | 0.23 | 0.27 | 0.32 | 0.24 |
| corpus | RRF BM25+dense | 0.60 | 0.80 | 0.13 | 0.25 | 0.22 | 0.17 |
| corpus | RRF sparse+dense | 0.60 | 0.80 | 0.12 | 0.26 | 0.26 | 0.21 |
| corpus | RRF BM25+sparse+dense | 0.70 | 0.90 | 0.13 | 0.28 | 0.26 | 0.22 |
| corpus | RRF BM25+dense k=10 | 0.70 | 0.80 | 0.14 | 0.18 | 0.24 | 0.17 |
| report | BM25 | 0.60 | 0.80 | 0.26 | 0.42 | 0.32 | 0.27 |
| report | dense | 0.80 | 0.80 | 0.20 | 0.28 | 0.38 | 0.30 |
| report | sparse | 0.70 | 0.80 | 0.24 | 0.34 | 0.40 | 0.31 |
| report | RRF BM25+dense | 0.60 | 1.00 | 0.15 | 0.46 | 0.34 | 0.31 |
| report | RRF sparse+dense | 0.70 | 0.80 | 0.16 | 0.35 | 0.36 | 0.32 |
| report | RRF BM25+sparse+dense | 0.60 | 1.00 | 0.13 | 0.45 | 0.34 | 0.31 |
| report | RRF BM25+dense k=10 | 0.90 | 1.00 | 0.29 | 0.46 | 0.42 | 0.30 |

Rank of the first relevant chunk (— = not in top 50), English, **report** scope:

| Q | BM25 | dense | sparse | RRF BM25+dense | RRF sparse+dense | RRF BM25+sparse+dense |
|---|---|---|---|---|---|---|
| 1 DB total net revenues | 1 | 2 | 1 | 1 | 1 | 1 |
| 2 CBK total income | 2 | 3 | 10 | 2 | 3 | 2 |
| 3 DZ net profit attributable | 10 | 12 | 5 | 7 | 8 | 7 |
| 4 ING operating expenses | 1 | 3 | — | 1 | 23 | 8 |
| 5 CBK CET1 ratio | 1 | 1 | 1 | 1 | 1 | 1 |
| 6 DB operating cash flow | 1 | — | 20 | 7 | 40 | 10 |
| 7 DB risks | 47 | 1 | 1 | 7 | 1 | 5 |
| 8 CBK strategy 2025 | 35 | 1 | 1 | 7 | 1 | 8 |
| 9 DB revenues/profit 2022–24 | 2 | 2 | 1 | 2 | 1 | 2 |
| 10 cross-bank income | 6 | 5 | 3 | 1 | 5 | 2 |

Same, **corpus** scope:

| Q | BM25 | dense | sparse | RRF BM25+dense | RRF sparse+dense | RRF BM25+sparse+dense |
|---|---|---|---|---|---|---|
| 1 DB total net revenues | 2 | 3 | 1 | 2 | 2 | 2 |
| 2 CBK total income | 2 | 3 | 12 | 2 | 3 | 2 |
| 3 DZ net profit attributable | 43 | 19 | 5 | 9 | 9 | 7 |
| 4 ING operating expenses | 1 | 3 | — | 1 | 15 | 4 |
| 5 CBK CET1 ratio | 3 | 2 | 2 | 2 | 2 | 2 |
| 6 DB operating cash flow | 9 | — | 31 | 21 | — | 12 |
| 7 DB risks | — | 2 | 2 | 7 | 2 | 4 |
| 8 CBK strategy 2025 | — | 2 | 1 | 11 | 2 | 8 |
| 9 DB revenues/profit 2022–24 | 5 | 3 | 1 | 5 | 1 | 4 |
| 10 cross-bank income | 8 | 5 | 3 | 1 | 6 | 3 |

### German questions as asked (BM25 gets German text)

| Search in | Method | hit@5 | hit@10 | recall@5 | recall@10 | precision@5 | precision@10 |
|---|---|---|---|---|---|---|---|
| corpus | BM25 | 0.10 | 0.10 | 0.01 | 0.01 | 0.02 | 0.01 |
| corpus | dense | 0.80 | 0.80 | 0.16 | 0.20 | 0.30 | 0.20 |
| corpus | sparse | 0.20 | 0.60 | 0.11 | 0.17 | 0.04 | 0.08 |
| corpus | RRF BM25+dense | 0.60 | 0.80 | 0.09 | 0.16 | 0.20 | 0.17 |
| corpus | RRF sparse+dense | 0.60 | 0.70 | 0.12 | 0.26 | 0.24 | 0.20 |
| corpus | RRF BM25+sparse+dense | 0.50 | 0.70 | 0.11 | 0.26 | 0.24 | 0.20 |
| report | BM25 | 0.10 | 0.20 | 0.03 | 0.05 | 0.06 | 0.04 |
| report | dense | 0.80 | 0.80 | 0.19 | 0.31 | 0.38 | 0.34 |
| report | sparse | 0.20 | 0.80 | 0.12 | 0.22 | 0.06 | 0.15 |
| report | RRF BM25+dense | 0.70 | 0.80 | 0.17 | 0.25 | 0.36 | 0.26 |
| report | RRF sparse+dense | 0.70 | 0.80 | 0.15 | 0.30 | 0.34 | 0.26 |
| report | RRF BM25+sparse+dense | 0.60 | 0.70 | 0.14 | 0.21 | 0.26 | 0.24 |

First relevant rank, German, report scope:

| Q | BM25 | dense | RRF BM25+dense | RRF sparse+dense |
|---|---|---|---|---|
| 1 DB total net revenues | 17 | 2 | 1 | 1 |
| 2 CBK total income | 17 | 2 | 1 | 2 |
| 3 DZ net profit attributable | — | 17 | 45 | 6 |
| 4 ING operating expenses | 7 | 2 | 1 | 28 |
| 5 CBK CET1 ratio | 1 | 1 | 1 | 1 |
| 6 DB operating cash flow | — | — | — | — |
| 7 DB risks | 29 | 2 | 8 | 3 |
| 8 CBK strategy 2025 | 12 | 1 | 1 | 1 |
| 9 DB revenues/profit 2022–24 | — | 1 | 3 | 2 |
| 10 cross-bank income | — | 1 | 4 | 4 |

### German questions, BM25 on the machine translation (stand-in for the task-15 rewrite)

| Search in | Method | hit@5 | hit@10 | recall@5 | recall@10 | precision@5 | precision@10 |
|---|---|---|---|---|---|---|---|
| corpus | BM25 | 0.40 | 0.60 | 0.08 | 0.11 | 0.10 | 0.09 |
| corpus | dense | 0.80 | 0.80 | 0.16 | 0.20 | 0.30 | 0.20 |
| corpus | RRF BM25+dense | 0.50 | 0.80 | 0.10 | 0.24 | 0.14 | 0.13 |
| corpus | RRF BM25+sparse+dense | 0.70 | 0.80 | 0.21 | 0.33 | 0.22 | 0.23 |
| report | BM25 | 0.60 | 0.70 | 0.24 | 0.31 | 0.26 | 0.22 |
| report | dense | 0.80 | 0.80 | 0.19 | 0.31 | 0.38 | 0.34 |
| report | RRF BM25+dense | 0.70 | 0.90 | 0.17 | 0.38 | 0.30 | 0.31 |
| report | RRF BM25+sparse+dense | 0.80 | 0.90 | 0.24 | 0.35 | 0.34 | 0.30 |

### Evidence pages checked again

Fusion and sparse search put new pages into the top 10. Every page in the top 10 of any row above (both scopes, all
question sets) that lies in an evidence report, is not an evidence page and was not judged in task 7 was checked:
136 question/page pairs. Same rule as before: a page counts if it states an asked figure with its label for the asked
year. Figure questions: searched each page for the asked figures (Q1 `30,092` / `30.1 billion`; Q2 `11,106` /
`11.1bn`; Q3 `2,221`; Q4 `12,121`; Q5 `15.1`; Q6 `28,584`; Q9 also `28,879`, `27,210`, `2,698`, `4,212`, `5,025`;
Q10 per bank incl. DZ `8,700`, ING `22,615`) and read the hits. Q7: only the "Risks" part (p.76–87) counts; no new
page is in it. Q8: read the 2025/strategy passages of the 9 new pages.

| Q | Added | Why |
|---|---|---|
| 10 | ING 2024 p.279 | country table, column "Total income", row "Total ... 22,615" (2024), same figure as p.28 and p.274 |

Not added (examples): CBK 2024 p.11 for Q8 (Supervisory Board report: "progress report on its upgrade of the strategy
for 2025 to 2030", no priorities named). CBK 2024 p.329 for Q8 (2025 funding plan of ~€10bn, not a strategic priority).
CBK 2024 p.327 for Q8 (economic outlook). All other new figure-question pages contain none of the asked figures.
The numbers above already use the updated evidence (it changed only Q10 ranks in some rows).

### Qdrant's built-in fusion

Qdrant can fuse dense + sparse itself (prefetch both, `RrfQuery`). Its formula is `1/(rank + k − 1)`, so Qdrant k = 61
equals our k = 60. On the 20 questions (EN + DE) it returns the same 10 chunks as `rrf_fuse` for all 20, in the same
order for 18; for Q6 (EN and DE) two chunks with equal fused score swap places (different tie-break). BM25 is our own
index, not in Qdrant, so BM25 + dense is fused in Python (`rrf_fuse`). Putting the BM25 weights into Qdrant as a
sparse vector would let Qdrant do it server-side; not needed now (fusion takes < 1 ms).

### Speed (median per query, sandbox CPU)

bge-m3 query encoding 63 ms (dense + sparse in one pass); BM25 0.8 ms; dense search
1.4 ms (numpy; Qdrant in-process ~ the same order); sparse search 3.9 ms; RRF 0.7 ms.
Hybrid adds a few milliseconds to vector search. The query encoding dominates.

### What this shows, and what it does not

- **BM25 + dense finds what each misses, within the right report.** English, report scope: hit@10 1.00 vs 0.80
  (dense) and 0.80 (BM25); recall@10 0.46 vs 0.28 / 0.42. Q6 (cash flow table), which dense never finds, comes in at
  rank 7; Q3 12 → 7; Q10 5 → 1.
- **The price is the top 5.** Dense puts Q7 and Q8 at rank 1; after fusion they are at rank 7, because BM25's list for
  those questions is unrelated text that still earns RRF points. hit@5 drops from 0.80 to 0.60. With 10 chunks given
  to the LLM they are still in context; the reranker (task 10) is the step meant to fix the order.
- **Over all 8 reports, hybrid gains less.** English corpus hit@10 stays 0.80 for BM25 + dense (Q6 at rank 21).
  BM25 + sparse + dense reaches 0.90. This is why the bank/year filter (D9, task 15) matters.
- **bge-m3 sparse does not replace BM25.** It never finds Q4 (ING operating expenses) in the top 50 and puts Q6 at
  rank 20–31, so sparse + dense keeps dense's gaps (report hit@10 0.80). It is good at Q3 (rank 5) and descriptive
  questions, and adding it as a third list is within one question of BM25 + dense.
- **German noise does hurt a little.** German questions as asked, BM25 + dense vs dense: hit@10 equal (0.80 / 0.80),
  but hit@5 0.80 → 0.60 (corpus) / 0.70 (report), report recall@10 0.31 → 0.25, Q3 rank 17 → 45. So until the
  task-15 rewrite exists, BM25 should be switched off for a question that is not in the reports' language
  (`HybridSearcher.search(..., use_bm25=False)`).
- **With a translated BM25 query, hybrid helps German too:** report scope hit@10 0.90 vs 0.80, recall@10 0.38 vs 0.31.
  This supports D9 (rewrite the BM25 query, keep the original question for vectors).
- **k = 10 looks best (report hit@5 0.90) but is not trusted.** It was picked after seeing these same 10 questions;
  k = 60 is the standard value. Re-test k on the golden set (task 11/13).
- **Small sample.** 10 questions, one wording each; one question = 0.10. Table answers (Q3, Q6) still depend on how
  tables are chunked (Docling, task 4b).
