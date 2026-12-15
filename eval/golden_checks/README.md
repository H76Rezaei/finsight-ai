# Golden set checks (task 11)

`eval/golden.jsonl` holds 96 questions with reference answers:
80 per report (10 for each of the 8 reports), 8 cross-bank / cross-year comparisons and 8 unanswerable questions.

How it was made:
- The project owner generated the questions and draft answers with an external chatbot, using fixed prompts
  (per report: 4 table facts, 2 comparisons, 2 text answers, 1 two-place question, 1 definition;
  then 12 comparisons + 8 unanswerable questions). Claude did not write questions.
- Claude checked every answer, number, quote and page against the PDFs (pdftotext, page by page).
  The files in this folder record each check. Question wording is unchanged.
- 4 cross-bank questions that duplicated per-report questions were removed (owner's decision), leaving 96.

What the checks found (2026-12-15):
- Numbers in the 80 per-report answers were correct; PDF page numbers were wrong in most rows
  (offsets from 1 to 150+ pages, no fixed pattern). All pages were re-found.
- 3 numbers in the cross-bank / unanswerable batch were invented by the bot (ING 2024 total assets,
  a Commerzbank expense line, DZ BANK board pay) and were replaced with the reported figures.
- Several answers over-claimed (e.g. a target year not in the text) and were reworded to match the report.
- Weak spots kept as they are: several "two-place" questions have both facts on one page; the 2024 question
  sets of ING, Deutsche Bank and Commerzbank mostly repeat the 2023 questions with the year changed.

`key_facts` (used for automatic answer scoring) and the extra evidence pages were added by Claude.
A script confirmed that every evidence page contains at least one key fact of its question.

German versions (`question_de`): 14 questions, chosen at random by Claude at the owner's request
(`random.Random(11)`, stratified by type: 3 table facts, 2 comparisons, 2 text, 2 two-place, 1 definition,
2 cross-bank, 2 unanswerable). Translations by Claude. Evaluation items: 96 English + 14 German = 110.
For text key facts of these questions, German alternatives were added (e.g. "Schweizer Franken").
