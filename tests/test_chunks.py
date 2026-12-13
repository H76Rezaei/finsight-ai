"""Tests for finsight.chunks."""

from finsight.chunks import count_tokens, join_lines, page_chunks, report_chunks
from finsight.extract import Line
from finsight.paragraphs import Paragraph

DOC = "commerzbank_2024_annual_report"


def ln(text, y, x0=57.0):
    return Line(text=text, bbox=[x0, y, 298.0, y + 8])


def para(lines, page=1, section=None):
    return Paragraph(DOC, page, section, "\n".join(x.text for x in lines), lines)


def words(n, start=0):
    return " ".join(f"w{i}" for i in range(start, start + n))


def test_hyphen_joined_only_when_report_confirms_the_word():
    vocab = {"sustainability", "the", "targets"}
    assert join_lines([ln("our sustain-", 0), ln("ability targets", 13)], vocab) == "our sustainability targets"
    # "thanexpected" is not a word of the report: real compound, hyphen kept, no space
    assert join_lines([ln("stronger-than-", 0), ln("expected growth", 13)], vocab) == "stronger-than-expected growth"
    # next line starts upper case: not a split word
    assert join_lines([ln("Risk-", 0), ln("Report", 13)], {"riskreport"}) == "Risk- Report"


def test_paragraphs_are_packed_whole_up_to_the_limit():
    ps = [para([ln(words(30, 30 * i), 13 * i)]) for i in range(5)]  # 5 x 30 tokens
    chunks = page_chunks(ps, vocab=set(), max_tokens=70)
    assert [count_tokens(c.text) for c in chunks] == [60, 60, 30]
    assert [c.chunk_id for c in chunks] == [f"{DOC}:p1:c{i}" for i in range(3)]
    assert sum(len(c.lines) for c in chunks) == 5  # every line exactly once without overlap


def test_long_paragraph_is_split_between_lines():
    p = para([ln(words(20, 20 * i), 13 * i) for i in range(5)])  # one paragraph of 100 tokens
    chunks = page_chunks([p], vocab=set(), max_tokens=50)
    assert [count_tokens(c.text) for c in chunks] == [40, 40, 20]
    assert all(len(line.text.split()) == 20 for c in chunks for line in c.lines)  # no line cut


def test_overlap_repeats_last_lines_of_previous_chunk():
    ps = [para([ln(words(30), 0), ln(words(10, 30), 13)]), para([ln(words(40, 100), 40)])]
    no, yes = page_chunks(ps, set(), 50, 0), page_chunks(ps, set(), 50, 15)
    assert len(no) == len(yes) == 2
    assert yes[1].text.startswith(words(10, 30))  # last line (10 tokens) carried over
    assert yes[1].lines[0] is ps[0].lines[1]  # carried with its original box
    assert not no[1].text.startswith(words(10, 30))


def test_chunks_stay_on_one_page_and_keep_section():
    ps = [para([ln("a b c", 0)], page=1, section="Risks"), para([ln("d e f", 0)], page=2, section="Outlook")]
    chunks = report_chunks(ps, max_tokens=400)
    assert [(c.page, c.section, c.text) for c in chunks] == [(1, "Risks", "a b c"), (2, "Outlook", "d e f")]
