"""Tests for the LangGraph pipeline (tasks 14, 15). No models, no network: preparer, search, reranker and answerer
are fakes."""

import pytest
from langgraph.graph import END, START

from finsight.generate import Answer
from finsight.graph import RECURSION_LIMIT, QAContext, QAState, build_graph, run
from finsight.query_prep import PreparedQuery
from finsight.rag import RagPipeline
from finsight.retrieval import Hit, doc_ids_for


def hit(n, score=0.1):
    return Hit(f"commerzbank_2024_annual_report:p{n}:c0", "commerzbank_2024_annual_report", n, None, f"text {n}",
               score, "hybrid")


class FakeSearcher:
    def __init__(self, hits=None, error=None):
        self.hits, self.error, self.calls = hits if hits is not None else [hit(n) for n in range(1, 60)], error, []

    def search(self, question, k, doc_ids=None, use_bm25=True, **kw):
        self.calls.append(dict(question=question, k=k, doc_ids=doc_ids, use_bm25=use_bm25, **kw))
        if self.error:
            raise self.error
        return self.hits[:k]


class FakeReranker:
    name = "fake"

    def scores(self, question, texts):  # reverse the hybrid order
        return [float(i) for i in range(len(texts))]


class FakeAnswerer:
    name, model = "fake", "fake-model"

    def __init__(self):
        self.calls = []

    def answer(self, question, hits):
        self.calls.append((question, hits))
        return Answer(question=question, text=f"answer from {len(hits)} chunks [1]", found=True, citations=[],
                      hits=hits, model=self.model, stop_reason="end_turn")


class FakePreparer:
    """Stands in for the LLM rewrite: a fixed German -> English table."""

    def __init__(self, table=None, error=None):
        self.table, self.error, self.calls = table or {}, error, []

    def prepare(self, question):
        self.calls.append(question)
        if self.error:
            raise self.error
        query, years = self.table.get(question, (question, []))
        return PreparedQuery(question, "de" if query != question else "en", query, years)


def pipeline(reranker=None, preparer=None, **kw):
    return RagPipeline(FakeSearcher(**kw), answerer=FakeAnswerer(), reranker=reranker, preparer=preparer)


def test_graph_is_a_straight_line():
    g = build_graph().get_graph()
    assert set(g.nodes) == {START, "prepare_query", "retrieve", "generate", END}
    assert {(e.source, e.target) for e in g.edges} == {(START, "prepare_query"), ("prepare_query", "retrieve"),
                                                        ("retrieve", "generate"), ("generate", END)}
    assert not any(e.conditional for e in g.edges)


def test_run_passes_inputs_to_search_and_hits_to_answerer():
    rag = pipeline()
    state = run(rag, "CET1 ratio 2024?", doc_ids=["commerzbank_2024_annual_report"], use_bm25=False)
    assert rag.searcher.calls == [dict(question="CET1 ratio 2024?", k=10, doc_ids=["commerzbank_2024_annual_report"],
                                       use_bm25=False)]
    (q, hits), = rag.answerer.calls
    assert q == "CET1 ratio 2024?" and hits == state["hits"] and len(hits) == 10
    assert state["answer"].text == "answer from 10 chunks [1]"
    assert set(state) <= set(QAState.__annotations__)


def test_graph_gives_the_same_result_as_the_old_direct_calls():
    """Task 14 must not change answers: graph result == retrieve() then answerer.answer(), with the reranker."""
    rag = pipeline(reranker=FakeReranker())
    old_hits = rag.retrieve("q", doc_ids=None, use_bm25=True)
    old = rag.answerer.answer("q", old_hits)
    new = rag.answer("q")
    assert [h.chunk_id for h in new.hits] == [h.chunk_id for h in old_hits]
    assert [h.score for h in new.hits] == [h.score for h in old_hits]
    assert new.text == old.text
    assert rag.searcher.calls[-1]["k"] == rag.rerank_depth  # reranker re-sorts the top 50


def test_bank_and_year_filter_still_reaches_search():
    rag = pipeline()
    rag.answer("q", banks=["Commerzbank"], years=[2024])
    assert rag.searcher.calls[-1]["doc_ids"] == ["commerzbank_2024_annual_report"]
    rag.answer("q", banks=["No Such Bank"])
    assert rag.searcher.calls[-1]["doc_ids"] == []  # unknown bank: search nothing, not everything


def test_steps_run_in_order():
    rag = pipeline()
    steps = [node for update in build_graph().stream({"question": "q"}, {"recursion_limit": RECURSION_LIMIT},
                                                      context=QAContext(rag),
                                                      stream_mode="updates") for node in update]
    assert steps == ["prepare_query", "retrieve", "generate"]


def test_search_failure_raises_instead_of_answering():
    rag = pipeline(error=TimeoutError("qdrant down"))
    with pytest.raises(TimeoutError):
        run(rag, "q")
    assert rag.answerer.calls == []  # no "not found" answer is produced for a broken service


# --- task 15: prepare_query -----------------------------------------------------------------------------------

DE = "Wie hoch war die harte Kernkapitalquote der Commerzbank Ende 2024?"
EN = "What was Commerzbank's CET1 ratio at the end of 2024?"


def test_without_preparer_the_graph_is_unchanged():
    rag = pipeline()
    state = run(rag, DE, use_bm25=False)
    assert state["prepared"] is None
    assert rag.searcher.calls == [dict(question=DE, k=10, doc_ids=None, use_bm25=False)]
    assert rag.answerer.calls[0][0] == DE


def test_rewrite_goes_to_bm25_and_original_to_vector_search():
    rag = pipeline(preparer=FakePreparer({DE: (EN, [2024])}))
    state = run(rag, DE, use_bm25=False)  # use_bm25=False is overridden: BM25 now gets an English query
    assert rag.preparer.calls == [DE]
    assert rag.searcher.calls == [dict(question=DE, k=10, doc_ids=None, use_bm25=True, bm25_query=EN)]
    assert state["prepared"].data_years == [2024]


def test_dense_on_rewrite_sends_the_rewrite_to_vector_search_and_reranker():
    rag = pipeline(preparer=FakePreparer({DE: (EN, [2024])}), reranker=FakeReranker())
    rag.dense_on_rewrite = True
    run(rag, DE)
    assert rag.searcher.calls[-1]["question"] == EN and rag.searcher.calls[-1]["bm25_query"] == EN


def test_answer_step_sees_both_questions_when_translated():
    rag = pipeline(preparer=FakePreparer({DE: (EN, [2024])}))
    run(rag, DE)
    q, _ = rag.answerer.calls[0]
    assert q.startswith(DE) and EN in q


def test_answer_step_gets_the_plain_question_when_not_translated():
    rag = pipeline(preparer=FakePreparer())
    run(rag, EN)
    assert rag.answerer.calls[0][0] == EN


def test_saved_rewrite_is_used_without_calling_the_preparer():
    rag = pipeline(preparer=FakePreparer(error=AssertionError("must not be called")))
    run(rag, DE, prepared=PreparedQuery(DE, "de", EN, [2024]))
    assert rag.searcher.calls[-1]["bm25_query"] == EN


def test_preparer_failure_raises_instead_of_searching_untranslated():
    rag = pipeline(preparer=FakePreparer(error=ValueError("refused")))
    with pytest.raises(ValueError):
        run(rag, DE)
    assert rag.searcher.calls == [] and rag.answerer.calls == []


def test_question_about_2022_searches_the_fy2023_report():
    """The old report-year filter found no report for 2022. With bank scope (D17) the FY2023 report, which holds
    the 2022 prior-year column, is searched."""
    assert doc_ids_for(years=[2022]) == []  # why report-year filtering failed
    q = "What was Commerzbank's net result in 2022?"
    rag = pipeline(preparer=FakePreparer({q: (q, [2022])}))
    rag.answer(q, banks=["Commerzbank"])
    assert "commerzbank_2023_annual_report" in rag.searcher.calls[-1]["doc_ids"]
