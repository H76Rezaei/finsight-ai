# Deutsche Bank 2024 golden-set batch (checked against deutsche_bank_2024_annual_report.pdf, 737 PDF pages)

Source: Hadiseh's external-bot xlsx (deutsche_bank_2024_qa_eval_benchmark.xlsx), 10 questions. Questions unchanged.
Pages below are corrected PDF pages (verified with pdftotext per page). Numbers all correct; 9 of 10 bot pages wrong; Q8 answer wording adjusted.

| ID | Type | Question | Reference answer | PDF page(s) | Check |
|---|---|---|---|---|---|
| DB24-01 | table fact | What was Deutsche Bank's CET1 capital ratio at year-end 2024? | 13.8% | 2 | page fixed (bot: 1) |
| DB24-02 | table fact | What was Deutsche Bank's profit attributable to shareholders for 2024? | EUR 2.7 bn | 2 | page fixed (bot: 1) |
| DB24-03 | table fact | What were the Corporate Bank division's net revenues in 2024? | EUR 7,506 million | 52 | page fixed (bot: 59) |
| DB24-04 | table fact | What were Deutsche Bank's total assets at year-end 2024 (financial summary)? | EUR 1,387 bn | 2 | page fixed (bot: 1) |
| DB24-05 | comparison | How did profit before tax change in 2024 vs 2023? | EUR 5.3 bn in 2024, down 7% from EUR 5.7 bn in 2023 | 36 (5.7 also in p.2 table) | OK |
| DB24-06 | comparison | How did provision for credit losses in 2024 compare to 2023 (amount and bps)? | EUR 1.8 bn (38 bps) in 2024 vs EUR 1.5 bn (31 bps) in 2023 | 36 | page fixed (bot: 39) |
| DB24-07 | text | What are DB's 2025 financial targets and capital objectives, incl. the updated cost/income target? | Post-tax RoTE above 10%; revenue CAGR 2021-2025 of 5.5-6.5%; cost/income below 65% (reset from below 62.5%); CET1 about 13%; 50% total payout ratio from 2025 | 25 | page fixed (bot: 16) |
| DB24-08 | text | What macro and geopolitical risks did DB highlight in 2024 as headwinds to its 2025 targets? | Challenging macro environment in Europe, esp. Germany; possible re-emergence of inflation affecting rates; geopolitical trends incl. widespread US trade tariffs; cyber events; regulatory reforms; legal/regulatory proceedings. Also impact of higher rates on portfolios incl. Commercial Real Estate (conditions stabilised, recovery not expected before H2 2025) | 76 | page fixed (bot: 106); bot said CRE "market stress", report says CRE conditions have stabilised |
| DB24-09 | two places | What was DB's CET1 ratio at year-end 2024 vs its SREP minimum CET1 requirement? | 13.8% vs at least 11.20% (4.50% Pillar 1, 1.49% Pillar 2, 2.50% CCB, 0.49% CCyB, 0.22% systemic risk, 2.00% G-SII/O-SII) | 2, 155 | pages fixed (bot: 1, 162) |
| DB24-10 | definition | How does DB define and calculate Post-tax Return on Average Tangible Shareholders' Equity? | Profit attributable to DB shareholders after AT1 coupon, as % of average tangible shareholders' equity (shareholders' equity minus goodwill and other intangibles) | 727 (2nd quote is on 610) | page fixed (bot: 326) |
