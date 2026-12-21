"""Tests for query preparation (task 15). The Claude client is a fake: no network."""

import json

import pytest

from finsight.query_prep import SCHEMA, ClaudeQueryPreparer, PreparedQuery, answer_question, cost_usd

DE = "Wie hoch war die harte Kernkapitalquote der Commerzbank Ende 2024?"
EN = "What was Commerzbank's CET1 ratio at the end of 2024?"


class FakeMessages:
    def __init__(self, reply):
        self.reply, self.requests = reply, []

    def create(self, **kw):
        self.requests.append(kw)
        return self.reply


class FakeClient:
    def __init__(self, reply):
        self.messages = FakeMessages(reply)
        self.beta = type("Beta", (), {"messages": self.messages})()


def reply(data, stop="end_turn"):
    return {"content": [{"type": "text", "text": json.dumps(data)}], "stop_reason": stop,
            "model": "claude-sonnet-5-5", "usage": {"input_tokens": 400, "output_tokens": 100}}


def test_prepare_parses_the_json_reply():
    client = FakeClient(reply({"question_language": "DE", "search_query": EN, "data_years": [2024, 2024]}))
    p = ClaudeQueryPreparer(client=client).prepare(DE)
    assert p == PreparedQuery(DE, "de", EN, [2024], "claude-sonnet-5-5", 400, 100, p.seconds)
    assert p.translated
    assert cost_usd(p) == pytest.approx(0.0018)


def test_request_uses_the_chosen_model_low_effort_and_json_schema():
    client = FakeClient(reply({"question_language": "en", "search_query": EN, "data_years": []}))
    ClaudeQueryPreparer(client=client).prepare(EN)
    req, = client.messages.requests
    assert req["model"] == "claude-sonnet-5-5"
    assert req["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert "written in English" in req["system"]
    assert req["messages"] == [{"role": "user", "content": EN}]


def test_refusal_or_empty_query_raises():
    with pytest.raises(ValueError):
        ClaudeQueryPreparer(client=FakeClient(reply({}, stop="refusal"))).prepare(DE)
    with pytest.raises(ValueError):
        ClaudeQueryPreparer(client=FakeClient(reply({"question_language": "de", "search_query": " ",
                                                      "data_years": []}))).prepare(DE)


def test_answer_question_adds_the_rewrite_only_when_translated():
    assert answer_question(PreparedQuery(EN, "en", EN, [2024])) == EN
    text = answer_question(PreparedQuery(DE, "de", EN, [2024]))
    assert text.startswith(DE) and text.endswith(EN + ")")
