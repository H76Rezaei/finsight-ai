"""Tests for the HTTP API (task 20). The graph is real; search, preparer and answerer are fakes (no models, no
network, no Claude call)."""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from finsight.api import MAX_QUESTION_CHARS, create_app
from finsight.generate import Answer, Citation
from finsight.query_prep import PreparedQuery
from finsight.rag import RagPipeline
from finsight.retrieval import Hit

DOC = "commerzbank_2024_annual_report"
Q = "What was the CET1 ratio at the end of 2024?"


def cite(marker, page, quote):
    return Citation(marker, f"{DOC}:p{page}:c0", DOC, "Commerzbank", 2024, page, quote, 0, 0)


def answer(text="It was 15.1%. [1]", raw="It was 15.1%.", found=True, citations=None, stop="end_turn"):
    citations = [cite(1, 7, "CET1 ratio 15.1%")] if citations is None else citations
    return Answer(Q, text, found, citations, [], "fake-model", stop, raw_text=raw)


class FakeSearcher:
    def __init__(self, hits=None, error=None):
        self.hits = [Hit(f"{DOC}:p7:c0", DOC, 7, None, "CET1 ratio 15.1%", 0.1, "hybrid")] if hits is None else hits
        self.error, self.calls = error, []

    def search(self, question, k, doc_ids=None, use_bm25=True, **kw):
        self.calls.append(dict(question=question, doc_ids=doc_ids, use_bm25=use_bm25, **kw))
        if self.error:
            raise self.error
        return self.hits


class FakeAnswerer:
    name = "fake"

    def __init__(self, result=None, error=None, delay=0.0):
        self.result, self.error, self.delay = result or answer(), error, delay
        self.running = self.max_running = 0

    def answer(self, question, hits):
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        time.sleep(self.delay)
        self.running -= 1
        if self.error:
            raise self.error
        return self.result


class FakePreparer:
    def __init__(self, query=None, error=None):
        self.query, self.error = query, error

    def prepare(self, question):
        if self.error:
            raise self.error
        return PreparedQuery(question, "de" if self.query else "en", self.query or question, [2024])


def client(answerer=None, searcher=None, preparer=None, bank="Commerzbank"):
    rag = RagPipeline(searcher or FakeSearcher(), answerer=answerer or FakeAnswerer(), preparer=preparer)
    # raise_server_exceptions=False: get the 500 response a real caller would see
    return TestClient(create_app(bank, open_pipeline=lambda: rag), raise_server_exceptions=False)


def test_answer_with_sources():
    cits = [cite(1, 7, "CET1 ratio 15.1%"), cite(2, 9, "row A"), cite(1, 7, "CET1 ratio 15.1%"), cite(2, 9, "row B")]
    with client(FakeAnswerer(answer(citations=cits))) as c:
        r = c.post("/ask", json={"question": f"  {Q} "})
    body = r.json()
    assert r.status_code == 200
    assert (body["question"], body["answer"], body["status"]) == (Q, "It was 15.1%. [1]", "answered")
    assert body["truncated"] is False
    assert [(s["marker"], s["page"], s["quotes"]) for s in body["sources"]] == [
        (1, 7, ["CET1 ratio 15.1%"]), (2, 9, ["row A", "row B"])]  # grouped per marker, repeated quote once
    assert body["sources"][0]["report"] == DOC and body["sources"][0]["year"] == 2024


@pytest.mark.parametrize("ans, status", [
    (answer("NOT FOUND: no 2016 data.", "NOT FOUND: no 2016 data.", False, []), "not_found"),
    (answer("NOT FOUND: only 2019. [1]", "NOT FOUND: only 2019.", False), "not_found"),
    (answer("It was 15%.", "It was 15%.", False, []), "unsupported"),
])
def test_status_when_not_answered(ans, status):
    with client(FakeAnswerer(ans)) as c:
        r = c.post("/ask", json={"question": Q})
    assert r.status_code == 200 and r.json()["status"] == status


def test_cut_off_answer_is_marked():
    with client(FakeAnswerer(answer(stop="max_tokens"))) as c:
        assert c.post("/ask", json={"question": Q}).json()["truncated"] is True


def test_searches_all_reports_of_the_configured_bank():
    s = FakeSearcher()
    with client(searcher=s, bank="commerzbank") as c:
        c.post("/ask", json={"question": Q})
    assert sorted(s.calls[0]["doc_ids"]) == ["commerzbank_2023_annual_report", "commerzbank_2024_annual_report"]


def test_german_question_uses_the_rewrite_for_bm25():
    s = FakeSearcher()
    with client(searcher=s, preparer=FakePreparer(query=Q)) as c:
        r = c.post("/ask", json={"question": "Wie hoch war die Kernkapitalquote Ende 2024?"})
    assert r.status_code == 200 and s.calls[0]["bm25_query"] == Q


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "   "}, {"question": None},
                                  {"question": "x" * (MAX_QUESTION_CHARS + 1)}, {"question": Q, "bank": "ING"}])
def test_bad_request_is_rejected_before_searching(body):
    s = FakeSearcher()
    with client(searcher=s) as c:
        assert c.post("/ask", json=body).status_code == 422
    assert s.calls == []


@pytest.mark.parametrize("parts, code", [
    (dict(answerer=FakeAnswerer(error=ConnectionError("secret-host refused"))), 502),
    (dict(answerer=FakeAnswerer(answer("", "", False, [], stop="refusal"))), 502),
    (dict(preparer=FakePreparer(error=ValueError("secret-host refused"))), 502),
    (dict(searcher=FakeSearcher(error=RuntimeError("secret-host down"))), 500),
    (dict(searcher=FakeSearcher(hits=[])), 500),  # index missing or not matching: not a "not found"
])
def test_failures_are_errors_not_answers(parts, code):
    with client(**parts) as c:
        r = c.post("/ask", json={"question": Q})
        assert r.status_code == code
        assert set(r.json()) == {"detail"} and "secret-host" not in r.text
        assert c.get("/health").status_code == 200  # the app keeps running


def test_next_question_works_after_a_failure():
    a = FakeAnswerer(error=TimeoutError())
    with client(a) as c:
        assert c.post("/ask", json={"question": Q}).status_code == 502
        a.error = None
        assert c.post("/ask", json={"question": Q}).status_code == 200  # the lock was released


def test_one_question_at_a_time():
    a = FakeAnswerer(delay=0.05)
    codes = []
    with client(a) as c:
        ts = [threading.Thread(target=lambda: codes.append(c.post("/ask", json={"question": Q}).status_code))
              for _ in range(4)]
        [t.start() for t in ts], [t.join() for t in ts]
    assert codes == [200] * 4 and a.max_running == 1


def test_health_names_bank_and_reports():
    with client(bank="ing groep") as c:
        body = c.get("/health").json()
    assert body["status"] == "ready" and body["bank"] == "ING Groep" and len(body["reports"]) == 2


@pytest.mark.parametrize("bank", [None, "No Such Bank"])
def test_missing_or_unknown_bank_stops_the_start(bank, monkeypatch):
    monkeypatch.delenv("FINSIGHT_BANK", raising=False)
    with pytest.raises(RuntimeError, match="FINSIGHT_BANK"):
        with client(bank=bank):
            pass
