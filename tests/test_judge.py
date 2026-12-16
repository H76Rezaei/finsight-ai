"""Tests for the LLM-judge glue (no API calls: metrics are fakes)."""

import importlib.util
import json
from pathlib import Path

import pytest

from finsight.golden import GoldenItem
from finsight.judge import context_text, judge_case, make_case, make_judge

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


class FakeMetric:
    def __init__(self, score=None, fail=False):
        self._score, self.fail = score, fail
        self.score = self.reason = None
        self.evaluation_cost = 0.001

    def measure(self, case):
        if self.fail:
            raise RuntimeError("judge reply not valid JSON")
        self.score, self.reason = self._score, f"seen {case.input}"


def item(**kw):
    d = dict(id="ING23-01", type="table_fact", question_en="Q?", question_de=None, answer="EUR 7,287 million.",
             key_facts=["7,287"], evidence=[{"ing_2023_annual_report": [208]}], closest=[], answerable=True, note=None)
    d.update(kw)
    return GoldenItem(**d)


def test_judge_case_records_scores_and_errors():
    case = make_case("Q?", "A", "R", [context_text("ing_2023_annual_report", 208, "Net result 7,287")])
    res = judge_case(case, {"faithfulness": FakeMetric(1.0), "answer_relevancy": FakeMetric(fail=True)})
    assert res["faithfulness"].score == 1.0 and res["faithfulness"].reason == "seen Q?"
    assert res["answer_relevancy"].score is None and "not valid JSON" in res["answer_relevancy"].error


def test_case_has_source_line_and_placeholder_for_no_chunks():
    assert context_text("dz_bank_2024_annual_report", 520, "x").startswith("[dz_bank_2024_annual_report, PDF page 520]")
    assert make_case("Q", "A", "R", []).retrieval_context == ["(no chunks retrieved)"]


def test_make_judge_rejects_bad_spec_and_missing_key(monkeypatch):
    with pytest.raises(ValueError):
        make_judge("gemini")
    for name in ("FINSIGHT_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="FINSIGHT_GEMINI_API_KEY"):
        make_judge("gemini:some-model")


def test_jobs_skip_missing_german():
    it_de = item(id="DB24-01", question_de="Frage?")
    js = evaluate.jobs([item(), it_de], ["en", "de"])
    assert [(j[0].id, j[1]) for j in js] == [("ING23-01", "en"), ("DB24-01", "en"), ("DB24-01", "de")]


def test_scope_uses_evidence_docs():
    it = item(evidence=[{"ing_2023_annual_report": [1]}, {"ing_2024_annual_report": [2]}])
    assert evaluate.scope(it) == ["ing_2023_annual_report", "ing_2024_annual_report"]


def test_summarize_means_and_missing():
    rows = [
        {"type": "table_fact", "lang": "en", "faithfulness": {"score": 1.0}, "answer_relevancy": {"score": 0.5},
         "contextual_precision": {"score": None}, "contextual_recall": {"score": 1.0},
         "key_fact_score": 1.0, "evidence_hit": True},
        {"type": "unanswerable", "lang": "de", "faithfulness": {"score": 0.0}, "answer_relevancy": {"score": 1.0},
         "contextual_precision": {"score": 1.0}, "contextual_recall": {"score": 0.0},
         "key_fact_score": None, "evidence_hit": None},
    ]
    s = evaluate.summarize(rows)
    assert s["all"]["faithfulness"] == 0.5 and s["all"]["contextual_precision"] == 1.0
    assert s["all"]["contextual_precision_missing"] == 1 and s["all"]["evidence_hit"] == 1.0
    assert s["by_lang"]["de"]["n"] == 1
    json.dumps(s)
