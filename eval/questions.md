# Benchmark questions (initial set)

Ten questions written by the project owner. FinSight AI should be able to answer each of them from the corpus in
[`data/sources.md`](../data/sources.md). Reference answers are not part of this file; they will be written by hand
for the golden set (tracker task 11).

"Where the answer is" gives **PDF page numbers** (1-based, as a PDF viewer counts them), not the page numbers printed
in the report. They were found by searching the extracted text and are a starting point for checking, not a verified
answer key.

## Financial figures

| # | Topic | Question | Where the answer is |
|---|-------|----------|---------------------|
| 1 | Total income | What was Deutsche Bank's total net revenues in FY2024? | DB 2024, p. 2 (key figures), p. 44 (condensed income statement) |
| 2 | Revenue growth | What was Commerzbank's total income in FY2024, and how did it change compared to FY2023 in percentage terms? | CBK 2024, p. 319 (text), p. 494 / p. 495 (segment tables, 2024 / 2023) |
| 3 | Net profit | What was DZ BANK's net profit attributable to shareholders in FY2024? | DZ 2024, p. 520 (income statement) |
| 4 | Operating expenses | What were ING's operating expenses in FY2024, and how did they change compared to FY2023? | ING 2024, p. 28–29 |
| 5 | Capital strength | What was Commerzbank's Common Equity Tier 1 (CET1) ratio at the end of FY2024? | CBK 2024, p. 2 (key figures) |

## Business and risk analysis

| # | Topic | Question | Where the answer is |
|---|-------|----------|---------------------|
| 6 | Cash flow | What was Deutsche Bank's net cash flow from operating activities in FY2024, and was it positive or negative? | DB 2024, p. 422 (cash flow statement) |
| 7 | Business risks | According to Deutsche Bank's FY2024 annual report, what risks are identified in the "Risks" part of its "Risks and Opportunities" section? Identify three risks explicitly listed there. | DB 2024, p. 76–87 |
| 8 | Strategy | What were Commerzbank's main strategic priorities for FY2025, according to its FY2024 annual report? | CBK 2024, p. 304–306 ("Momentum" strategy), p. 331–335 (outlook) |

## Comparisons

| # | Topic | Question | Where the answer is |
|---|-------|----------|---------------------|
| 9 | Multi-year comparison | How did Deutsche Bank's total net revenues and profit attributable to shareholders evolve between FY2022 and FY2024? Provide the figures for all three years. | DB 2024, p. 44 (2024, 2023 and 2022 columns) |
| 10 | Cross-bank comparison | Among Deutsche Bank, Commerzbank, DZ BANK and ING, which bank had the highest total income or net revenues in FY2024? Provide the reported figures and identify the reporting terminology used by each bank. | DB 2024 p. 44; CBK 2024 p. 494; DZ 2024 p. 2, p. 32; ING 2024 p. 28 |

## Changes from the first draft

Only three questions changed. The rest are worded as originally written.

| # | Change | Why |
|---|--------|-----|
| 4 | UniCredit → ING | UniCredit is not in the corpus. ING is, and no other question used ING. |
| 7 | "Top and Emerging Risks" section → "Risks" part of the "Risks and Opportunities" section | The DB FY2024 report has no section with that name. It says the Top Risk Reporting process was decommissioned in 2024 (p. 135). The risk list is under "Risks and Opportunities" → "Risks" (p. 76–87). |
| 10 | UniCredit → ING | Same reason as Q4. |

## Terminology notes

The banks use different names for similar figures. These are notes for writing the reference answers and for
judging the system's answers; they do not change the questions.

- **Q1, Q9, Q10 (DB):** the line is "Total net revenues" (net interest income before provision for credit losses
  plus noninterest income).
- **Q2, Q10 (Commerzbank):** there is no line called "total income". The segment tables call it
  "Income before risk result"; the management report text says "our income grew by around 6% to €11.1bn".
- **Q3 (DZ BANK):** the income statement has "Net profit" for the whole group and, below it, "Attributable to:
  Shareholders of DZ BANK" and "Non-controlling interests". The question asks for the attributable figure, which is
  not the headline net profit.
- **Q4 (ING):** "Operating expenses" in the management report. The consolidated summary also shows "Total expenses",
  which is a larger, different figure.
- **Q6 (DB):** the line is "Net cash provided by (used in) operating activities".
- **Q9 (DB):** the FY2022 figures come from the comparative column of the FY2024 report; the corpus has no FY2022
  report. DB shows both "Profit attributable to Deutsche Bank shareholders" and "... shareholders and additional
  equity components"; the question asks for the first.
- **Q10:** DZ BANK reports "Operating income" (key figures label: "Income"); ING reports "Total income".
- **Q8:** the answer spans two places: the "Momentum" strategy description and the 2025 outlook.
