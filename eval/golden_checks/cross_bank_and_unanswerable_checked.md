# Cross-bank / cross-year + unanswerable batch (checked against all 8 PDFs)

Source: Hadiseh's external-bot xlsx (multi_bank_comparison_qa_eval_benchmark.xlsx), 20 questions (12 comparison + 8 unanswerable). Questions unchanged.
Pages are corrected PDF pages (pdftotext per page). Report codes: DB/CBK/DZ/ING + year.
Removed X-05, X-07, X-08, X-09 (duplicates of per-report questions; Hadiseh 2026-12-15). 16 questions remain.
Result: 3 invented numbers (Q4/Q19 ING total assets, Q15 CBK expenses, Q18 DZ board pay), 1 wrong number in a quote (Q8), 1 apples-to-oranges comparison (Q6). Conclusions of all comparisons still hold.

## Comparisons

| ID | Question | Reference answer | Evidence (report p.) | Check |
|---|---|---|---|---|
| X-01 | Higher CET1 at end-2024, Deutsche Bank or Commerzbank? | Commerzbank 15.1% vs DB 13.8% | DB24 p.2; CBK24 p.2 | pages fixed (bot: 1, 1) |
| X-02 | ING net result change 2023 to 2024? | EUR 7,287 m -> EUR 6,392 m (-12%) | ING24 p.28, 29 | pages fixed (bot: 28, 34) |
| X-03 | DZ CET1 ratio up or down, end-2023 to end-2024? | Up, 15.5% -> 15.8% | DZ24 p.2 | OK |
| X-04 | Larger total assets end-2024, Deutsche Bank or ING? | DB EUR 1,387 bn vs ING EUR 1,020,545 m (~EUR 1,020.5 bn) | DB24 p.2; ING24 p.225 | FIXED: bot's ING "1,038 bn" / "Balance sheet total" row does not exist in the report |
| X-06 | Higher operating profit 2024, Deutsche Bank or Commerzbank? | DB profit before tax EUR 5.3 bn vs CBK pre-tax profit EUR 3,833 m (CBK operating profit EUR 3,837 m). DB higher either way | DB24 p.2, 36; CBK24 p.314, 2 | FIXED: bot compared DB pre-tax profit to CBK operating profit; now like-for-like. DB has no "operating profit" line |
| X-10 | Larger total assets end-2024, DZ or Commerzbank? | DZ EUR 659,638 m vs CBK EUR 554.6 bn | DZ24 p.2; CBK24 p.2 | pages fixed (bot: 1, 1) |
| X-11 | ING CET1 change end-2023 to end-2024? | 14.7% -> 13.6% | ING24 p.155 | page fixed (bot: 158) |
| X-12 | Higher profit before tax 2023, Deutsche Bank or DZ? | DB EUR 5.7 bn vs DZ EUR 3,189 m | DB23 p.2, 36; DZ23 p.2 | pages fixed (bot: 42, 2) |

## Unanswerable (answer = not in reports + closest info)

| ID | Question | Expected answer | Closest-info evidence | Check |
|---|---|---|---|---|
| U-01 | BNP Paribas CET1 at end-2024? | Not in reports (bank not covered). Closest: covered banks' 2024 CET1: DZ 15.8%, CBK 15.1%, DB 13.8%, ING 13.6% | DZ24 p.2; CBK24 p.2; DB24 p.2; ING24 p.155 | pages fixed |
| U-02 | DB actual 2025 net profit attributable to shareholders? | Not in reports (cover up to 2024). Closest: 2024 actual EUR 2.7 bn; 2025 target post-tax RoTE above 10% | DB24 p.2, 25 | pages fixed (bot: 1, 16) |
| U-03 | CBK spend on TV and radio advertising in 2024? | Not disclosed. Closest: "Travel, representation and advertising expenses" EUR 214 m (2023: 197 m), within administrative expenses of EUR 1,827 m (parent company figures) | CBK24 p.412 | FIXED: bot's "admin expenses 6,432 / operating expenses 6,730" do not exist in the report (group operating expenses = 6,244, p.314) |
| U-04 | UBS full-year net income 2023? | Not in reports (bank not covered). Closest: 2023 profit of covered peers, e.g. ING EUR 7,287 m, DB EUR 4.2 bn | ING23 p.208; DB23 p.2 | pages fixed |
| U-05 | ING CET1 at end-2015? | Not in reports (no history that far back). Closest: earliest CET1 in the set = end-2022: 14.47% (ING23); end-2023 14.68% | ING23 p.307 | page fixed (bot: 306) |
| U-06 | Exact salary and bonus of DZ BANK CEO in 2024? | Not disclosed per person. Closest: total Board of Managing Directors remuneration EUR 14.3 m (IAS 24.17; 2023: 13.3 m), or EUR 12.8 m under HGB s.314 | DZ24 p.705 | FIXED: bot's "EUR 13.7 m" does not exist |
| U-07 | Banco Santander total assets end-2024? | Not in reports. Closest: DB EUR 1,387 bn, ING EUR 1,020.5 bn | DB24 p.2; ING24 p.225 | FIXED ING figure (same invented 1,038 as X-04) |
| U-08 | CBK operating profit for 2026? | Not in reports. Closest: 2024 actual EUR 3,837 m; Momentum targets for 2028 (net income EUR 4.2 bn, revenues EUR 14.2 bn) | CBK24 p.2, 304, 5 | pages fixed (bot: 1, 103) |
