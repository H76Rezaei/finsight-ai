# Commerzbank 2023 golden-set batch (checked against commerzbank_2023_annual_report.pdf, 428 PDF pages)

Source: Hadiseh's external-bot xlsx (commerzbank_2023_qa_eval_benchmark.xlsx), 10 questions. Questions unchanged.
Pages below are corrected PDF pages (verified with pdftotext per page). Numbers all correct; all 10 bot pages wrong; Q7 answer wording adjusted.

| ID | Type | Question | Reference answer | PDF page(s) | Check |
|---|---|---|---|---|---|
| CBK23-01 | table fact | What was Commerzbank's CET1 ratio at year-end 2023 (regulatory key figures)? | 14.7% | 2 | page fixed (bot: 1) |
| CBK23-02 | table fact | What was Commerzbank's operating profit for 2023? | EUR 3,421 million | 2 (also 195) | page fixed (bot: 1) |
| CBK23-03 | table fact | What was the Corporate Clients segment's operating profit in 2023? | EUR 2,142 million | 204 | page fixed (bot: 116) |
| CBK23-04 | table fact | What were Commerzbank's total assets at December 31, 2023? | EUR 517.2 billion | 2 (also 197) | page fixed (bot: 1) |
| CBK23-05 | comparison | How did consolidated profit attributable to shareholders change in 2023 vs 2022? | EUR 2,030 million in 2023 vs EUR 1,245 million in 2022 | 2 | page fixed (bot: 1) |
| CBK23-06 | comparison | How did the risk result in 2023 compare to 2022? | EUR -618 million in 2023 vs EUR -876 million in 2022 (improvement of EUR 258 million) | 196 | page fixed (bot: 88) |
| CBK23-07 | text | What key financial targets did Commerzbank set out under Strategy 2027? | Net profit EUR 3.4 bn by 2027; RoTE progressively above 11%; cost/income ratio around 55% by 2027; target of 13.5% for the CET1 ratio; payout ratio above 50% planned for 2025-2027 | 6 (also 187) | page fixed (bot: 10); bot said CET1 13.5% "by 2027", report gives no year for it |
| CBK23-08 | text | What primary factor drove Commerzbank's operational risk losses in 2023? | Mainly "Products and business practices" events, first and foremost mBank's losses and provisions for legal risks on loans indexed in Swiss francs (total OpRisk charge approx. EUR 1,176m) | 251 | page fixed (bot: 232); note: question says "for mBank", but the report describes group OpRisk losses driven mainly by mBank |
| CBK23-09 | two places | What was the CET1 ratio at year-end 2023 vs the MDA threshold at the start of 2024? | 14.7% vs MDA threshold 10.34%; significant capital buffer | 216 (14.7% also p.2) | pages fixed (bot: 1, 148); WEAK: both facts in one sentence on p.216 |
| CBK23-10 | definition | How does Commerzbank define and calculate its cost/income ratio? | Operating expenses divided by income before risk result; two variants, with and without compulsory contributions in costs | 189 | page fixed (bot: 74) |
