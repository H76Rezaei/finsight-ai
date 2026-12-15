# Commerzbank 2024 golden-set batch (checked against commerzbank_2024_annual_report.pdf, 548 PDF pages)

Source: Hadiseh's external-bot xlsx (commerzbank_2024_qa_eval_benchmark.xlsx), 10 questions. Questions unchanged.
Pages below are corrected PDF pages (verified with pdftotext per page). Numbers all correct; all 10 bot pages wrong; Q9 answer wording adjusted.

| ID | Type | Question | Reference answer | PDF page(s) | Check |
|---|---|---|---|---|---|
| CBK24-01 | table fact | What was Commerzbank's CET1 ratio at year-end 2024 (regulatory key figures)? | 15.1% | 2 | page fixed (bot: 1) |
| CBK24-02 | table fact | What was Commerzbank's operating profit for 2024? | EUR 3,837 million | 2 (also 314) | page fixed (bot: 1) |
| CBK24-03 | table fact | What was the Corporate Clients segment's operating profit in 2024? | EUR 2,060 million | 322 | page fixed (bot: 154); note: 2023 comparative is restated to 2,147 (2023 report: 2,142) |
| CBK24-04 | table fact | What were Commerzbank's total assets at December 31, 2024? | EUR 554.6 billion | 2 (also 315) | page fixed (bot: 1) |
| CBK24-05 | comparison | How did consolidated profit attributable to shareholders change in 2024 vs 2023? | EUR 2,465 million in 2024 vs EUR 2,030 million in 2023 | 2 | page fixed (bot: 1) |
| CBK24-06 | comparison | How did the risk result in 2024 compare to 2023? | EUR -743 million in 2024 vs EUR -618 million in 2023 (EUR 125 million worse) | 314 | page fixed (bot: 130) |
| CBK24-07 | text | What financial targets up to 2028 did Commerzbank set in its "Momentum" strategy (Feb 2025)? | RoTE 15% by 2028; net income EUR 4.2 bn by 2028; revenues EUR 14.2 bn in 2028; cost/income ratio around 50% | 304, 5 | page fixed (bot: 103) |
| CBK24-08 | text | What legal risk kept driving provisions and OpRisk charges related to mBank in 2024? | Legal risks on mBank's loans indexed in Swiss francs and other foreign currencies | 370 (also 344) | page fixed (bot: 277) |
| CBK24-09 | two places | What was the CET1 ratio at year-end 2024 vs the MDA threshold? | 15.1% vs MDA threshold 10.27% at end of 2024; significant capital buffer | 335 (15.1% also p.2) | pages fixed (bot: 1, 190); bot said "10.27% set for 2025", report says "at the end of 2024"; WEAK: both facts in one sentence |
| CBK24-10 | definition | How does Commerzbank define and calculate its cost/income ratio? | Operating expenses divided by income before risk result; two variants, with and without compulsory contributions in costs | 307 | page fixed (bot: 114) |
