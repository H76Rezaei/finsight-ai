# Vector search: embedding models vs BM25, English and German questions (tracker task 6)

Code: `src/finsight/embed.py` (models, resumable vector cache), `src/finsight/vector_store.py` (Qdrant),
`scripts/embed_chunks.py`, `scripts/build_index.py`, `experiments/vector_search/compare.py`,
`experiments/vector_search/check_qdrant.py`. Raw numbers and top-10 lists: `out/results_<variant>.json`.

> **Correction (2026-12-13, task 7):** the English rows below used wrong texts for Q4, Q7 and Q10 (a loader bug read
> the "Changes from the first draft" table; see `experiments/bm25/RESULTS.md`). German rows are not affected.
> Corrected bge-m3 English, corpus scope: hit@5 0.80, hit@10 0.80, recall@10 0.21, precision@10 0.20 (was 0.60 / 0.60 /
> 0.18 / 0.18); report scope: hit@10 0.80, recall@10 0.28, precision@10 0.30. Q4 rank 3 (was —), Q7 rank 2 (was 42).
> Qwen3 and bge-small-en were not re-run. The D8 choice (bge-m3) is unchanged: the fix raises bge-m3, it does not
> reverse a comparison.

## Setup

- **Requirement (project owner):** questions in English **or German** over the English reports (decision D7).
- **Models:** `Qwen/Qwen3-Embedding-0.6B` (chosen by the project owner to test), `BAAI/bge-m3` (multilingual BGE),
  `BAAI/bge-small-en-v1.5` (English-only baseline). Query prompts as on the model cards (Qwen3 `query` prompt,
  bge-small instruction prefix, none for bge-m3); chunks embedded without a prompt; vectors L2-normalised.
  Qwen3 and bge-m3 ran in bfloat16 (2.6x faster on the sandbox CPU; cosine to float32 vectors >= 0.998 on 40 chunks).
- **Questions:** the 10 benchmark questions (`eval/questions.md`) and their German versions
  (`eval/questions_de.json`, approved by the project owner). Same evidence pages for both languages.
- **Search:** exact cosine similarity over all chunks. Qdrant (D6) returned the identical top 10 on all
  40 checked queries (10 questions x 2 languages x with/without report filter) for each of the three models.
  At first bge-m3 matched only 8/40 (same chunks, a few swapped near-ties): bfloat16 output left vector lengths
  off by up to ~0.3%, so Qdrant's cosine and the plain dot product differed by up to 0.003. Vectors are now
  re-normalised in float32; after that 40/40 for all models.
- **BM25:** as in task 5 (rank_bm25, English stop words). It is the task-5 stand-in, not the task-7 BM25.
- **Metrics, scopes:** as in `experiments/chunking/RESULTS.md` (page-level relevance; *corpus* = all 8 reports,
  *report* = only the report(s) that hold the evidence).

## Evidence pages extended (pooling)

Before the final numbers, every page in the top 10 of any method (4 methods x 2 languages x 2 scopes, 711
page/question pairs) that was not yet an evidence page was checked: for figure questions by searching the page for
the asked figure (e.g. `30,092` / `€ 30.1 billion` for Q1) and reading the hits, for Q7/Q8 by reading the pages.
The project owner asked Claude to make these judgements. Rule as before: a page counts if it states an asked figure
with its label for the asked year (partial answers count).

| Q | Added | Why |
|---|---|---|
| 1 | DB 2024 p.5, 36, 594, 729 | "revenues were up 4% to € 30.1 billion" (p.5), "Net revenues were € 30.1 billion in 2024" (p.36, 594), segment table "Total consolidated Revenues 30,092" (p.729) |
| 4 | ING 2024 p.276 | country table, "Operating expenses ... 12,121" (group total 2024) |
| 5 | CBK 2024 p.4, 25, 47, 306, 313, 317, 501 | each states the CET1 / Core Tier 1 ratio of 15.1% at end-2024 |
| 9 | DB 2024 p.2, 5, 25, 36, 52, 454, 462, 594, 727, 728, 729, 735 | all Q1 pages (2024 revenues); p.462 and p.735 give revenues for 2024, 2023, 2022; p.727/728 segment tables with profit attributable to shareholders (2,698 / 4,212 / 5,025) |
| 10 | DB: all Q1 pages; CBK 2024 p.47, 313 | same figures as Q1; "Revenues ... to €11.1bn" (p.47), "Income grew ... to €11.1bn" (p.313) |

Not added (examples): DB 2024 p.135 for Q7 (says the Top Risk process was decommissioned, outside the asked
"Risks" part); CBK 2024 p.8 for Q8 (one sentence that the Momentum strategy is "geared towards growth and
profitability", no priorities listed); CBK 2024 p.335 for Q8 (risk factors, as decided in task 5); DB 2024 p.36 for
Q6 (no cash flow figure). Q3 and Q6: no top-10 page states the figure.

Caveat: pooling only judges pages that some method retrieved. Pages no method found stay unjudged, and the added
pages favour the methods in the pool (BM25 is in it too). BM25's task-5 numbers are lower now only because the
evidence lists grew.

## Results: no overlap (`s400_o0`, 9,708 chunks)

| Search in | Method | Lang | hit@5 | hit@10 | recall@5 | recall@10 | precision@5 | precision@10 |
|---|---|---|---|---|---|---|---|---|
| corpus | BM25 | en | 0.10 | 0.40 | 0.02 | 0.06 | 0.04 | 0.06 |
| corpus | bge-small-en | en | 0.40 | 0.40 | 0.06 | 0.13 | 0.16 | 0.16 |
| corpus | Qwen3-0.6B | en | 0.50 | 0.50 | 0.12 | 0.20 | 0.26 | 0.22 |
| corpus | bge-m3 | en | 0.60 | 0.60 | 0.12 | 0.18 | 0.24 | 0.18 |
| corpus | BM25 | de | 0.10 | 0.10 | 0.01 | 0.02 | 0.02 | 0.02 |
| corpus | bge-small-en | de | 0.10 | 0.30 | 0.01 | 0.05 | 0.02 | 0.05 |
| corpus | Qwen3-0.6B | de | 0.70 | 0.80 | 0.12 | 0.20 | 0.20 | 0.21 |
| corpus | bge-m3 | de | 0.80 | 0.80 | 0.16 | 0.22 | 0.30 | 0.22 |
| report | BM25 | en | 0.40 | 0.60 | 0.09 | 0.36 | 0.22 | 0.24 |
| report | bge-small-en | en | 0.40 | 0.60 | 0.12 | 0.21 | 0.28 | 0.26 |
| report | Qwen3-0.6B | en | 0.50 | 0.50 | 0.16 | 0.26 | 0.34 | 0.29 |
| report | bge-m3 | en | 0.60 | 0.60 | 0.16 | 0.24 | 0.34 | 0.29 |
| report | BM25 | de | 0.20 | 0.30 | 0.04 | 0.07 | 0.06 | 0.07 |
| report | bge-small-en | de | 0.50 | 0.70 | 0.08 | 0.11 | 0.14 | 0.11 |
| report | Qwen3-0.6B | de | 0.70 | 0.80 | 0.18 | 0.26 | 0.34 | 0.29 |
| report | bge-m3 | de | 0.80 | 0.80 | 0.19 | 0.31 | 0.38 | 0.34 |

Rank of the first relevant chunk, corpus scope (— = not in top 50):

| Q | BM25 en | BM25 de | bge-small en | bge-small de | Qwen3 en | Qwen3 de | bge-m3 en | bge-m3 de |
|---|---|---|---|---|---|---|---|---|
| 1 DB total net revenues | 7 | — | 1 | 5 | 1 | 2 | 3 | 3 |
| 2 CBK total income | 9 | — | 14 | — | 1 | 1 | 3 | 3 |
| 3 DZ net profit attributable | — | — | — | — | 20 | — | 19 | 22 |
| 4 ING operating expenses | — | — | — | 47 | — | 4 | — | 2 |
| 5 CBK CET1 ratio | 3 | 3 | 1 | 11 | 3 | 3 | 2 | 3 |
| 6 DB operating cash flow | 25 | — | 32 | — | — | — | — | — |
| 7 DB risks | — | — | — | 14 | — | 1 | 42 | 2 |
| 8 CBK strategy 2025 | — | 28 | 3 | 6 | 2 | 2 | 2 | 2 |
| 9 DB revenues/profit 2022–24 | 7 | — | 1 | 6 | 2 | 2 | 3 | 2 |
| 10 cross-bank income | — | — | 13 | 15 | 40 | 7 | 4 | 1 |

## Overlap vs no overlap (bge-m3)

| Search in | Variant | Lang | hit@5 | hit@10 | recall@10 | precision@10 |
|---|---|---|---|---|---|---|
| corpus | s400_o0 | en | 0.60 | 0.60 | 0.18 | 0.18 |
| corpus | s400_o50 | en | 0.50 | 0.60 | 0.16 | 0.19 |
| corpus | s400_o0 | de | 0.80 | 0.80 | 0.22 | 0.22 |
| corpus | s400_o50 | de | 0.80 | 0.80 | 0.24 | 0.23 |
| report | s400_o0 | en | 0.60 | 0.60 | 0.24 | 0.29 |
| report | s400_o50 | en | 0.60 | 0.60 | 0.23 | 0.29 |

Differences are one question or less, as with BM25 in task 5. Overlap adds 3% chunks for no measured gain.
Qwen3 was not run on the overlap variant (another ~1.2 h of embedding for a question the bge-m3 run already
answers the same way as BM25 did).

## Cost

| Model | Vector size | Embedding time, sandbox CPU (4 cores) | Query time | Cache size |
|---|---|---|---|---|
| bge-small-en | 384 | ~0.09 s/chunk (fp32) | ~15–30 ms | 25 MB (both variants) |
| bge-m3 | 1024 | ~0.22 s/chunk (bf16), ~35 min per variant | ~30 ms | 62 MB (both variants) |
| Qwen3-0.6B | 1024 | ~0.92 s/chunk (bf16), ~2.4 h per variant | ~80 ms | 39 MB (one variant) |

## What this shows, and what it does not

- **German needs a multilingual model, and both work.** German questions with BM25 or bge-small-en mostly fail
  (corpus hit@10 0.10 / 0.30). Qwen3 and bge-m3 reach 0.80. Several German questions rank as high as or higher
  than the English ones (Q4, Q7, Q10); with one phrasing per question this may be luck, not a real advantage.
- **bge-m3 vs Qwen3: no clear winner.** bge-m3 is ahead by one question on hit@5/10 in most rows, Qwen3 by
  a little on recall in English corpus scope. That is within noise for 10 questions.
  bge-m3 is ~4x cheaper to embed and ~2.5x faster per query here, and it can also produce sparse (keyword-like)
  vectors, which Qdrant can use for hybrid search in task 8.
- **Vector search beats BM25 at finding a first relevant page** (English corpus hit@5 0.60 vs 0.10). BM25's higher
  mean recall@10 in English report scope (0.36 vs 0.24 for bge-m3) comes almost entirely from Q3 and Q6: each has
  one evidence page, a table that BM25 finds by exact words ("Net cash provided by (used in) operating
  activities", "Shareholders of DZ BANK") and the models miss, so BM25 scores recall 1.0 twice. On Q1, Q2, Q8 and Q9
  bge-m3 has the higher recall. The two methods fail on different questions, which is the case for hybrid search
  (task 8).
- **Still missed by everything:** Q3 (DZ net profit attributable, an income statement table, best rank 19) and Q6
  (DB operating cash flow, a cash flow statement; only BM25 finds it, at rank 25). Both answers sit in number tables
  on one page each. Docling tables (task 4b) and hybrid search are the next levers.
- **Not measured yet:** answer correctness and citation accuracy (need tasks 9 and 11). 10 questions and one
  phrasing each are too few to separate models that differ by one question; the golden set (task 11) should
  decide again, and task 13 compares embedding models.
