# BM25 keyword search: tokeniser, German questions, comparison with bge-m3 (tracker task 7)

Code: `src/finsight/bm25.py` (index, tokeniser, save/load), `src/finsight/retrieval.py` (shared `Hit` result type,
bank/year → report filter), `scripts/build_bm25.py`, `experiments/bm25/compare.py`. Raw numbers and top-10 lists:
`out/results.json`; machine translations: `out/translations_opus-mt-de-en.json`.

## Setup

- **Chunks:** `s400_o0` (9,708 chunks, D8). **Questions:** the 10 benchmark questions in English and German.
- **BM25:** own implementation (Lucene idf, k1 = 1.5, b = 0.75), sparse chunk × term matrix. Index build 4 s,
  20 MB on disk, load 0.15 s, query ~1 ms on the sandbox CPU.
- **bge-m3:** re-embedded in this sandbox (same code and settings as task 6). German results are identical to task 6,
  which confirms the re-embedding.
- **Metrics, scopes:** as in task 5/6 (page-level relevance, `eval/evidence_pages.json`; *corpus* = all 8 reports,
  *report* = only the report(s) holding the evidence, as a bank/year filter would do).

## Bug found and fixed: English Q4, Q7, Q10 had the wrong text in tasks 5 and 6

`load_questions` read every numbered table row in `eval/questions.md`. The table "Changes from the first draft" has
rows 4, 7 and 10, so those rows overwrote the questions. For example, English Q4 became "UniCredit is not in the
corpus. ING is, and no other question used ING." All English results in `experiments/chunking/RESULTS.md` and
`experiments/vector_search/RESULTS.md` used these texts for Q4, Q7 and Q10. German questions were not affected
(separate file). The loader is now `src/finsight/benchmark.py`. It stops at the non-question sections and fails
on duplicate numbers (`tests/test_benchmark.py`). Corrected bge-m3 English numbers are below. Task 6's other models
(Qwen3, bge-small-en) were not re-run.

## Tokeniser steps (English questions)

Each row adds one rule to the row above. Scoring is the same in all rows.

| Search in | Tokeniser | hit@5 | hit@10 | recall@10 | precision@10 |
|---|---|---|---|---|---|
| corpus | task-5 (`\w+`, lower case, stop words) | 0.30 | 0.60 | 0.14 | 0.12 |
| corpus | + numbers kept whole ("30.1", "12,121") | 0.30 | 0.60 | 0.14 | 0.12 |
| corpus | + English stemming | 0.30 | 0.50 | 0.11 | 0.10 |
| corpus | + FY2024 → 2024, possessives (final) | 0.50 | 0.70 | 0.24 | 0.13 |
| report | task-5 | 0.60 | 0.80 | 0.42 | 0.26 |
| report | + numbers kept whole | 0.60 | 0.80 | 0.43 | 0.29 |
| report | + English stemming | 0.60 | 0.80 | 0.43 | 0.29 |
| report | + FY2024 → 2024, possessives (final) | 0.60 | 0.80 | 0.42 | 0.27 |

- The FY rule is the one clear gain. The questions say "FY2024" and the reports say "2024", so before the rule the
  year never matched. Corpus scope: Q2 rank 6 → 2, Q6 19 → 9. Report scope: Q6 4 → 1.
- Stemming moves Q6 (cash flow) from 7 to 4 in report scope and Q4 from 6 to 1 in corpus scope, but Q10 drops (4 → 11).
  Its effect on the means is mixed and within one question.
- Keeping numbers whole changes almost nothing here, because the questions contain no amounts. It matters
  when a question quotes a figure.
- 10 questions, one wording each: differences of one question are noise. The rules are kept because each fixes a
  concrete mismatch seen in the questions or reports, not because of the means.

## German questions

| Search in | Questions | hit@5 | hit@10 | recall@10 | precision@10 |
|---|---|---|---|---|---|
| corpus | English | 0.50 | 0.70 | 0.24 | 0.13 |
| corpus | German as asked | 0.10 | 0.10 | 0.01 | 0.01 |
| corpus | German, machine-translated to English | 0.40 | 0.60 | 0.11 | 0.09 |
| report | English | 0.60 | 0.80 | 0.42 | 0.27 |
| report | German as asked | 0.10 | 0.20 | 0.05 | 0.04 |
| report | German, machine-translated to English | 0.60 | 0.70 | 0.31 | 0.22 |

Translation: Helsinki-NLP/opus-mt-de-en (local, ~300 MB, ~0.7 s per question on CPU when nothing else runs).
Nine of ten translations are good; Q7 lost its second sentence ("name three risks"). Translated questions score
slightly below the English originals because their wording differs ("total income" instead of "total net revenues").
**Decision (D9, project owner):** no local translation model; an LLM query-rewriting step in task 15 writes the BM25
query in the reports' language (any language pair). These translation numbers are the baseline it should beat.

## BM25 vs bge-m3 (final tokeniser; corrected English questions)

| Search in | Method | Questions | hit@5 | hit@10 | recall@5 | recall@10 | precision@5 | precision@10 |
|---|---|---|---|---|---|---|---|---|
| corpus | BM25 | en | 0.50 | 0.70 | 0.11 | 0.24 | 0.16 | 0.13 |
| corpus | bge-m3 | en | 0.80 | 0.80 | 0.15 | 0.21 | 0.28 | 0.20 |
| corpus | BM25 | de | 0.10 | 0.10 | 0.01 | 0.01 | 0.02 | 0.01 |
| corpus | bge-m3 | de | 0.80 | 0.80 | 0.16 | 0.22 | 0.30 | 0.22 |
| report | BM25 | en | 0.60 | 0.80 | 0.26 | 0.42 | 0.32 | 0.27 |
| report | bge-m3 | en | 0.80 | 0.80 | 0.20 | 0.28 | 0.38 | 0.30 |
| report | BM25 | de | 0.10 | 0.20 | 0.03 | 0.05 | 0.06 | 0.04 |
| report | bge-m3 | de | 0.80 | 0.80 | 0.19 | 0.31 | 0.38 | 0.34 |

Rank of the first relevant chunk (— = not in top 50):

| Q | BM25 en corpus | bge-m3 en corpus | BM25 en report | bge-m3 en report |
|---|---|---|---|---|
| 1 DB total net revenues | 2 | 3 | 1 | 2 |
| 2 CBK total income | 2 | 3 | 2 | 3 |
| 3 DZ net profit attributable | 43 | 19 | 10 | 12 |
| 4 ING operating expenses | 1 | 3 | 1 | 3 |
| 5 CBK CET1 ratio | 3 | 2 | 1 | 1 |
| 6 DB operating cash flow | 9 | — | 1 | — |
| 7 DB risks | — | 2 | 47 | 1 |
| 8 CBK strategy 2025 | — | 2 | 35 | 1 |
| 9 DB revenues/profit 2022–24 | 5 | 3 | 2 | 2 |
| 10 cross-bank income | 8 | 5 | 6 | 5 |

## Evidence pages checked again

The question fix and the new BM25 retrieve pages that task 6's pooling never judged. I checked every page in the top 10
of BM25 (final tokeniser: EN, DE, DE translated) and bge-m3 (EN, DE), corpus and report scope, that lies in an evidence
report and was not yet an evidence page. That was 242 question/page pairs. Same rule as before: a page counts if it
states an asked figure with its label for the asked year. Figure questions (Q1–Q6, Q9, Q10): searched each page for
the asked figures (e.g. `30,092` / `30.1 billion`, `28,584`, `2,221`, `22,615`) and read the hits.
Q7: only the "Risks" part (p.76–87) counts, as the question asks, so no page outside it was added. Q8: read the
pages' passages about 2025 and strategy.

| Q | Added | Why |
|---|---|---|
| 10 | ING 2024 p.274 | segment table, "Total income ... 22,615" (ING group 2024), the figure on p.28 |

Not added (examples): DZ 2024 p.39 for Q10 (the figure search hit "€128.7 billion", a different number). CBK 2024
p.524 for Q8 (Momentum restructuring and headcount up to 2028, no 2025 priorities). CBK 2024 p.4 for Q8 (dividend and
buyback, not strategy priorities). Pages of the intermediate tokeniser rows were not judged. Their numbers may be
slightly low if they found unjudged evidence pages.

## What this shows, and what it does not

- **bge-m3 is the stronger single method** (corpus hit@5 0.80 vs 0.50 in English) and works in German. BM25 fails on
  the two descriptive questions (Q7 risks, Q8 strategy), where the answer uses different words than the question.
- **BM25 wins on exact table labels.** Q6 (DB cash flow statement) is rank 1 with BM25 in report scope, and bge-m3 does
  not find it in the top 50. Q4 (ING operating expenses) is rank 1 vs 3. BM25 has the higher recall@10 in English
  report scope (0.42 vs 0.28), mainly from Q6 and Q3, where one evidence page counts as recall 1.0.
- **The two methods fail on different questions,** which is the case for hybrid search (task 8). Q3 (DZ income
  statement) is still weak for both (rank 10–12 in report scope, 19–43 in corpus).
- **Report filters matter a lot for BM25.** Corpus scope loses Q3, Q6 and Q10 to other banks and years.
  The filter (`doc_ids_for(banks, years)`) is in place; getting bank and year out of the question is task 15.
- **German BM25 is useless without rewriting** (hit@10 0.10). This is accepted until task 15 (D9). Task 8 must check that
  the German BM25 list does not drag hybrid results below bge-m3 alone.
- **Not measured:** answer correctness and citation accuracy (tasks 9, 11). 10 questions are too few to separate
  methods that differ by one question.
