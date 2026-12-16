# Task 12: golden-set evaluation with an LLM judge (DeepEval + Gemini)

Run: `eval/runs/2026-12-16_baseline/` (answers.jsonl, scores.jsonl, summary.json, judge_cost.json).
Decision record: D14 in `docs/decisions.md`.

## Setup

| | |
|---|---|
| Golden set | `eval/golden.jsonl`: 96 questions + 14 German versions = 110 items |
| Pipeline | hybrid BM25 + bge-m3 (RRF, D11) → bge-reranker-v2-m3, top 10 of 50 (D13) → Claude Sonnet 5.5 with citations (D12) |
| Chunks | `s400_o0_tables_nolabel` (16,280 chunks) |
| Judge | **Gemini 3.8 Flash** (`gemini-3.8-flash`, paid tier), through DeepEval 4.3.7 |
| Scores | faithfulness, answer_relevancy, contextual_precision, contextual_recall (DeepEval built-ins) + answer_correctness (GEval with our steps, vs the reference answer) |
| Rule scores (task 11) | key_fact_score (reference numbers found in the answer), evidence_hit (evidence page among the 10 retrieved chunks) |

Judge choice: the user chose Gemini (not Claude, to avoid a model grading its own answers). Gemini 3.1 Pro was the
first pick, but the free tier allows 0 Pro calls; the user chose Flash on paid billing with a $15 cap. The cap is in the code
(`CostLedger` in `src/finsight/judge.py`, `--budget 15`): it counts input, output and thinking tokens from every
Gemini reply and stops before a call that could cross the cap.

Cost and time, measured: **$7.50 in total** (1,888 Gemini calls, 3.30 M input tokens, 1.34 M output + thinking
tokens). That covers the 110 items, retries of failed calls, and the noise re-runs (40 item judgings). About $0.05
and 80 s per item; 6 to 10 items were judged in parallel. Answer generation: 1.11 M input and 39 k output tokens
(Claude Sonnet 5.5).

## Results (110 items)

Means; each score is in [0, 1]. "-" = not defined for this group (unanswerable items have no key facts or evidence pages).

| group | n | answer_correctness | faithfulness | answer_relevancy | contextual_precision | contextual_recall | key_fact_score | evidence_hit |
|---|---|---|---|---|---|---|---|---|
| **all** | 110 | 0.95 | 1.00 | 0.89 | 0.77 | 0.88 | 0.92 | 0.86 |
| single-company (no cross-bank, no unanswerable) | 90 | 0.98 | 1.00 | 0.89 | 0.81 | 0.97 | - | 0.90 |
| English | 96 | 0.96 | 1.00 | 0.89 | 0.77 | 0.89 | 0.93 | 0.88 |
| German | 14 | 0.90 | 0.98 | 0.89 | 0.79 | 0.79 | 0.88 | 0.75 |
| table_fact | 35 | 1.00 | 1.00 | 0.92 | 0.74 | 1.00 | 0.94 | 0.89 |
| text | 18 | 1.00 | 1.00 | 0.89 | 0.87 | 1.00 | 1.00 | 0.89 |
| comparison | 18 | 0.92 | 1.00 | 0.92 | 0.75 | 0.89 | 0.86 | 0.94 |
| two_places | 10 | 0.98 | 1.00 | 0.87 | 0.93 | 0.95 | 1.00 | 0.80 |
| definition | 9 | 1.00 | 0.98 | 0.74 | 0.91 | 1.00 | 1.00 | 1.00 |
| cross_comparison | 10 | 0.73 | 1.00 | 0.95 | 0.56 | 0.50 | 0.65 | 0.50 |
| unanswerable | 10 | 0.89 | 0.97 | 0.78 | 0.63 | 0.40 | - | - |

All 110 items have all 5 judge scores. Items where a Gemini call failed (503 "high demand") were judged again; the
later row replaces the earlier one.

German vs English on the same 14 questions: answer_correctness 0.90 (DE) vs 0.99 (EN), contextual_recall 0.79 vs
0.82. The gap comes from one item (DZ23-06 German: answered "not found", the English version was answered).
14 items are too few to say more.

## What the numbers say

The intended use is one company's employees asking about that company's own reports (user, 2026-12-16), so the
**single-company row (90 items) is the headline: correctness 0.98, faithfulness 1.00, recall 0.97.** Only 3 of these 90
items score below 0.9: CBK23-06 (0.6), DZ23-06 German (0.0) and DZ23-09 German (0.8).

- **Answers that were found are right.** answer_correctness is 1.00 on table facts, text and definitions. Faithfulness
  is 0.99: the answerer almost never states something its chunks don't support.
- **Cross-bank questions are the weakest group, but they are a low priority for this use case** (correctness 0.73, recall 0.50, evidence_hit 0.50). Three of
  the 10 cross-bank items ended in a wrong "not found" (X-04, X-10, X-12): the search returned chunks for one bank only, or
  chunks from the right page that held other text. The answerer then refused, correctly given what it saw.
- **Four false "not found" answers in total** (DZ23-06 DE, X-04, X-10, X-12). All 10 unanswerable items were
  correctly answered "not found".
- **contextual_precision (0.77) is the lowest score on single-bank questions.** The chunk with the exact figure is often
  ranked below a related chunk (e.g. "net profit €4.9 bn" above "profit attributable to shareholders €4,212m").
  The answer is still right because all 10 chunks are passed to the answerer.

## Hand check of 15 judge verdicts against the PDFs

I read 15 items against the PDF pages with pdftotext: all 11 where the judge and the rule scores disagreed or a score was
low, plus 4 picked at random (seed 12) from the items with perfect scores.

| item | judge (correctness) | PDF check | agree? |
|---|---|---|---|
| DB23-02 | 1.0 (key_fact 0.0) | €4,212m on p.44 = reference "4.2 billion"; key_fact misses rounding | judge right |
| DB24-02 | 1.0 (key_fact 0.0) | €2,698m p.36/44 = "2.7 billion" | judge right |
| DB23-05 | 1.0 (key_fact 0.5) | 5,678 vs 5,594 = 5.7 vs 5.6 bn | judge right |
| X-06 DE | 1.0 (key_fact 0.5) | DB 5.3 bn, CBK 3.8 bn (= 3,833m) | judge right |
| CBK23-06 | 0.6 | p.196: –618 vs –876; answer missed the 2022 group figure (chunk not retrieved) | judge right |
| DZ23-06 DE | 0.0 | p.32 has 4,333 / 3,322, but the retrieved p.32 chunk is a different paragraph; false "not found" | judge right |
| X-04 | 0.0 | false "not found"; neither total-assets chunk retrieved | judge right |
| X-10 | 0.1 | false "not found"; score right, but the reason says the answer gave a "wrong" CBK figure, while the answer labelled €505.6bn correctly as Commerzbank AG (p.325) | score right, reason partly wrong |
| X-12 | 0.3 | DB p.36 says PBT €5.7bn, but the retrieved p.36 chunk is the net-profit paragraph | judge right |
| DZ23-09 DE | 0.8 | p.56: 2024 PBT "predicted to be within the target range"; the answer said there was no 2024 statement | judge right |
| U-05 DE | 0.8, faithfulness 0.67 | ING23 p.307 lists 2022 CET1 14.47%; the answer claimed only 2023/2024 data exist | judge right |
| CBK23-10 | 1.0, **faithfulness 0.86** | p.189 defines CIR as operating expenses / income before risk result; the answer said exactly that | **judge wrong** (false unfaithful) |
| DZ24-06 | 1.0 | p.32: +€337m to €4,670m (2023: €4,333m) | agree |
| ING24-09 | 1.0 | p.155: ~12.5% target, MDA 10.76%, ~170 bp | agree |
| ING23-03 | 1.0 | p.307: 14.68% | agree |

**answer_correctness: I agree with 15 of 15 scores.** On the other metrics I found 2 wrong verdicts out of the 15
items: CBK23-10 faithfulness (should be 1.0), and X-06 DE contextual_recall 0.0 (the chunks did contain €5.3 bn and
€3.8 bn; the judge wanted the exact 3,833m). One reason text (X-10) misstated the answer, though the score was fine.

**key_fact_score vs judge:** 6 items differ by ≥0.4, all of them rule misses on rounding (4,212m vs "4.2"). The judge was
right every time. Use answer_correctness, not key_fact_score, as the main correctness number.

## Judge noise (same answers judged 3 times)

20 English items (stratified by type, seed 12: 6 table, 3 text, 3 comparison, 2 two-places, 2 definition, 2 cross-bank,
2 unanswerable) were judged twice more (`scores_rep2.jsonl`, `scores_rep3.jsonl`) with the same answers.

| metric | mean, run 1 / 2 / 3 | items whose score changed | mean spread (max - min) | largest spread |
|---|---|---|---|---|
| answer_correctness | 0.945 / 0.945 / 0.945 | 0 of 20 | 0.00 | 0.00 |
| faithfulness | 1.00 / 1.00 / 1.00 | 0 of 20 | 0.00 | 0.00 |
| contextual_recall | 0.85 / 0.85 / 0.85 | 0 of 20 | 0.00 | 0.00 |
| contextual_precision | 0.741 / 0.734 / 0.752 | 3 of 20 | 0.02 | 0.33 |
| answer_relevancy | 0.913 / 0.928 / 0.893 | 7 of 20 | 0.07 | 0.30 |

So with this judge, correctness, faithfulness and recall are stable: a change in those between two runs comes from
the pipeline, not the judge. answer_relevancy moves by up to ±0.02 in the mean (and 0.3 on single items), so treat
differences under about 0.04 as noise. Limits: only 20 items, English only, one day.

## Known weaknesses (measured or seen, not fixed)

- **answer_relevancy penalises supporting detail.** Prior-year figures and the "closest available info" that the user
  asked for on unanswerable questions count as "irrelevant" (U-05 DE 0.60, definition items 0.74). So this score can drop
  for behaviour we want. Read it with care.
- **contextual_recall on unanswerable items (0.36) is not meaningful.** The reference says "not in the reports", which no
  chunk can "support".
- **evidence_hit is page-level.** A chunk from the right page can hold other text (DZ23-06, X-12). Counted as a hit, the
  answer still failed.
- One judge, one run. No human labels beyond the 15 checked above.
