# Task 9: answers with citations, first real run

Run on 2026-12-14 with `python experiments/generation/run.py`. Raw answers: `out/answers_en.json`, `out/answers_de.json`.

## Setup

- Retrieval as decided in D11: chunk set `s400_o0_tables_nolabel`, bge-m3 dense + BM25, RRF k=60, top 10 chunks.
  German questions run dense only (BM25 off for other-language questions until task 15).
- Each question searches only the report(s) that hold its evidence pages (stand-in for the bank/year filter of
  task 15). U1 searches all reports, U2 only the Commerzbank reports.
- Answerer: `ClaudeCitationsAnswerer` (D12), model `claude-sonnet-5-5`, effort `medium`, search-result citations.
- Questions: 10 English + 10 German benchmark questions (`eval/questions.md`, `eval/questions_de.json`) and 2
  unanswerable questions in both languages (`eval/unanswerable.json`). 24 calls in total.

## What was checked, and how

1. **Citations point to real text.** All 98 citations: the quoted text equals the text of the cited sentences or
   table rows that we sent (whitespace aside). This also confirms that the API's `end_block_index` is exclusive, as
   `parse_reply` assumes.
2. **Citations point to the right page.** For all 98 citations, at least 90% of the quote's words are on the cited
   PDF page (checked with `pdftotext` on that page). 0 failures.
3. **Answers are correct.** Read by hand against the cited pages. No reference answers yet (task 11), so this is
   a manual check, not a metric.

## Results

| | EN | DE |
|---|---|---|
| Benchmark questions answered (`found=True`) | 10 / 10 | 7 / 10 |
| Answers with a wrong number | 0 | 0 |
| Answers that are complete | 7 / 10 | 6 / 10 |
| Unanswerable questions answered "NOT FOUND" | 2 / 2 | 2 / 2 |
| Answer in the question's language | 12 / 12 | 12 / 12 |

Cost and speed (measured from the API's token counts): 8,100–11,200 input tokens and 60–1,300 output tokens per
question, about $0.02–0.03 per question, $0.56 for all 24. Model time 0.6–8.5 s per question. D12 estimated
~5,000 input tokens; the real figure is about twice that (system prompt + titles + 10 chunks).

No number in any answer was wrong. Every figure I checked matched the cited page, e.g. EN Q3 DZ BANK profit
attributable to shareholders €2,221m (PDF p.520), EN Q6 Deutsche Bank operating cash flow (28,584) €m (p.422),
EN Q5 Commerzbank CET1 15.1% (p.317).

### Incomplete or "not found" answers, and why

| Question | What happened | Cause |
|---|---|---|
| Q8 EN (CBK priorities 2025) | Gives the overall priority, Momentum strategy and capital return; says the detailed 2025 priorities are not in the passages | **Retrieval.** The German run got p.332 (strategy and 2025 targets) and gave a much fuller answer; the English top 10 did not include it. |
| Q9 EN + DE (DB revenues 2022-2024) | Profit for all three years correct; says 2022 revenues are not in the passages | **Retrieval.** DB 2024 p.462 has 2022 net revenues 27,210 €m, but that chunk was not in the top 10. |
| Q10 EN (highest income) | DB, CBK, DZ figures correct; says ING group total income is missing | **Retrieval.** ING's group total income was not in the top 10. |
| Q10 DE | Same as EN, but also no DZ figure, and marked `NOT FOUND (teilweise)` | Retrieval (dense only) plus the binary found flag, see below. |
| Q3 DE (DZ profit to shareholders) | `NOT FOUND`, gives total net profit 2,390 €m and says plainly it is not the asked figure | **Retrieval.** p.520 was not in the German top 10. The model did not guess, which is the wanted behaviour. |
| Q2 DE (CBK income + % change) | `NOT FOUND`; quotes "Income ... €11.1bn" and the income lines, but refuses to compute the % | **Generation.** Same passages as EN Q2, where the model computed +6.2% from the income statement and said it was its own calculation. The German run was stricter. |

So of the 7 incomplete answers, 6 are retrieval misses and 1 is the model being stricter in German than in English.

### The test question I got wrong (U2)

The first U2 asked for Commerzbank's operating profit in **2019**. I had written it as unanswerable. The model
answered €1,253m in both languages, citing the five-year overview in the 2023 report (PDF p.424). I checked the page:
the figure is there and correct. So that question was answerable and my "not found" expectation was wrong. I
replaced it with **2016**, which no Commerzbank table covers (noted under `_changes` in `eval/unanswerable.json`).
With 2016, both languages answer `NOT FOUND`. The 2019 answers are not in `out/` any more (overwritten by the rerun);
this paragraph is the record.

## Weak points (not fixed in task 9)

- **"Found" is binary.** A partial answer that starts with `NOT FOUND (teilweise)` counts as not found (DE Q10),
  while a partial answer that does not start that way counts as found (EN Q9, EN Q10). Partial answers need their own
  label; to do with the answer-correctness metric in task 11/12.
- **Strictness differs by language** (Q2 EN computed, Q2 DE refused). One pair only, so it may be chance.
- **Glued quotes.** When a citation spans two units, the API joins them with no space ("...2024.This compared").
  Text is correct; display needs a space. Cosmetic.
- **Repeated citations.** The same table row is sometimes cited 2-5 times in one answer (EN Q9, DE Q9). The answer
  shows one `[n]` marker, but the citation list has duplicates. Cosmetic.
- **Coarse units for footnote blocks.** EN Q1 cites a block of 9 footnotes (DB p.72) for one definition, because the
  footnote block is a single sentence-unit. The page is right, the highlight would be too large.
- **German number format.** German answers keep English digit grouping ("12,121 Mio."), which a German reader may
  read as 12.121. The prompt asks to keep figures as written; worth revisiting for the UI.
- **Not measured yet:** answer correctness and citation precision as metrics (need reference answers, task 11);
  any other LLM (task 13); repeat runs (each question ran once, so run-to-run variation is unknown).
