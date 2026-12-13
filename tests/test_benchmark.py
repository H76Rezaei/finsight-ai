from finsight.benchmark import load_evidence, load_questions, parse_questions_md

MD = """# Questions
## Figures
| # | Topic | Question | Where |
|---|---|---|---|
| 1 | Revenue | What was X? | p. 1 |
| 2 | Cost | What was Y? | p. 2 |
## Changes from the first draft
| # | Change | Why |
|---|---|---|
| 2 | A → B | not a question |
"""


def test_later_tables_are_not_questions():
    assert parse_questions_md(MD) == {"1": "What was X?", "2": "What was Y?"}


def test_real_benchmark_files_agree():
    en, de, ev = load_questions("en"), load_questions("de"), load_evidence()
    assert set(en) == set(de) == set(ev) == {str(i) for i in range(1, 11)}
    assert en["4"].startswith("What were ING's operating expenses")
    assert en["10"].startswith("Among Deutsche Bank")
