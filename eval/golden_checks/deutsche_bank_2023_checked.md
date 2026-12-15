# Deutsche Bank 2023 golden-set batch (checked against deutsche_bank_2023_annual_report.pdf, 515 PDF pages)

Source: Hadiseh's external-bot xlsx (deutsche_bank_2023_qa_eval_benchmark.xlsx), 10 questions. Questions unchanged.
Pages below are corrected PDF pages (verified with pdftotext per page). All answers correct; all 10 bot pages wrong.

| ID | Type | Question | Reference answer | PDF page(s) | Check |
|---|---|---|---|---|---|
| DB23-01 | table fact | What was Deutsche Bank's CET1 capital ratio at year-end 2023? | 13.7% | 2 | page fixed (bot: 1) |
| DB23-02 | table fact | What was Deutsche Bank's profit attributable to shareholders for 2023? | EUR 4.2 bn | 2 | page fixed (bot: 1) |
| DB23-03 | table fact | What were the Corporate Bank division's net revenues in 2023? | EUR 7,716 million | 52 (also 278) | page fixed (bot: 43) |
| DB23-04 | table fact | What were Deutsche Bank's total assets at year-end 2023 (financial summary)? | EUR 1,312 bn | 2 | page fixed (bot: 1) |
| DB23-05 | comparison | How did profit before tax change in 2023 vs 2022? | EUR 5.7 bn in 2023, up 2% from EUR 5.6 bn in 2022 | 36, 2 | page fixed (bot: 42); "5.6" is only in the p.2 table, not the quoted sentence |
| DB23-06 | comparison | How did provision for credit losses in 2023 compare to 2022 (amount and bps of average loans)? | EUR 1.5 bn (31 bps) in 2023 vs EUR 1.2 bn (25 bps) in 2022 | 36 (also 48) | page fixed (bot: 44) |
| DB23-07 | text | What are DB's 2025 financial targets and capital objectives under the Global Hausbank strategy? | Post-tax RoTE above 10%; revenue CAGR 2021-2025 of 5.5-6.5% (raised from 3.5-4.5%); cost/income below 62.5%; CET1 about 13%; 50% total payout ratio from 2025 | 24 (also 7) | page fixed (bot: 21) |
| DB23-08 | text | What macro and geopolitical risks did DB highlight in 2023 as headwinds to its targets? | Inflation and central-bank rate path, Israel-Hamas war and war in Ukraine, deteriorating macro environment, geopolitical risks, cyber events, regulatory reforms, legal/regulatory proceedings; also banking-sector failures/restructurings volatility and commercial real estate pressure | 72 (similar text 76) | page fixed (bot: 101) |
| DB23-09 | two places | What was DB's CET1 ratio at year-end 2023 vs its SREP minimum CET1 requirement? | 13.7% vs required at least 11.16% (4.50% Pillar 1, 1.52% Pillar 2, 2.50% CCB, 0.45% CCyB, 0.19% systemic risk, 2.00% G-SII/O-SII) | 2, 101 (also 170) | pages fixed (bot: 1, 146); genuinely two places |
| DB23-10 | definition | How does DB calculate Post-tax Return on Average Tangible Shareholders' Equity? | Profit attributable to DB shareholders after AT1 coupon, as % of average tangible shareholders' equity (shareholders' equity minus goodwill and other intangibles) | 504 | page fixed (bot: 284) |
