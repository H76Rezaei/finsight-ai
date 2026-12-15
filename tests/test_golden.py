import json

import pytest

from finsight.golden import GOLDEN, evidence_hit, fact_found, key_fact_score, load_golden


def test_golden_file_loads_96_items():
    items = load_golden()
    assert len(items) == 96
    assert sum(not i.answerable for i in items) == 8
    assert all(i.question_en for i in items)


def test_reference_answers_contain_their_own_key_facts():
    for item in load_golden():
        score = key_fact_score(item, item.answer)
        assert score in (None, 1.0), item.id


def test_unanswerable_items_have_closest_info_but_no_evidence():
    for item in load_golden():
        if not item.answerable:
            assert not item.evidence and item.closest, item.id


@pytest.mark.parametrize(
    "fact, answer",
    [
        ("1,387", "Total assets were EUR 1,387 bn."),
        ("1,387", "Die Bilanzsumme betrug 1.387 Mrd. €."),
        ("13.6", "Die CET1-Quote lag bei 13,6 %."),
        ("7,287", "net result of €7,287m"),
        ("people", "People risk and cybercrime"),
        (["1,020,545", "1,020.5"], "about EUR 1,020.5 billion"),
    ],
)
def test_fact_found_matches_across_notations(fact, answer):
    assert fact_found(fact, answer)


@pytest.mark.parametrize(
    "fact, answer",
    [
        ("13.6", "The ratio was 13.8%."),
        ("7,287", "net result of EUR 7.3 bn"),  # rounded: not counted (known limit)
        ("monthly", "average of the four quarters"),
    ],
)
def test_fact_found_rejects_wrong_values(fact, answer):
    assert not fact_found(fact, answer)


def test_evidence_hit_needs_every_group(tmp_path):
    rec = {
        "id": "X-01", "type": "cross_comparison", "question_en": "q", "answer": "a", "key_facts": [],
        "evidence": [{"db": [2]}, {"cbk": [2, 335]}], "answerable": True,
    }
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    item = load_golden(path)[0]
    assert evidence_hit(item, [("db", 2), ("cbk", 335)]) is True
    assert evidence_hit(item, [("db", 2)]) is False


def test_duplicate_ids_rejected(tmp_path):
    rec = {"id": "U-01", "type": "unanswerable", "question_en": "q", "answer": "a", "answerable": False}
    path = tmp_path / "g.jsonl"
    path.write_text((json.dumps(rec) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(path)


def test_golden_path_is_in_eval():
    assert GOLDEN.parent.name == "eval"


def test_fourteen_german_versions():
    items = load_golden()
    assert sum(1 for i in items if i.question_de) == 14
