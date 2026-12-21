"""Tests for the LangGraph pipeline (task 14). No models, no network: search, reranker and answerer are fakes."""

import pytest
from langgraph.graph import END, START

from finsight.generate import Answer
from finsight.graph import RECURSION_LIMIT, QAContext, QAState, build_graph, run
from finsight.rag import RagPipeline
from finsight.retrieval import Hit


def hit(n, score=0.1):
    return Hit(f"commerzbank_2024_annual_report:p{n}:c0", "commerzbank_2024_annual_report", n, None, f"text {n}",
               score, "hybrid")


class FakeSearcher:
    def __init__(self, hits=None, error=None):
        self.hits, self.error, self.calls = hits if hits is not None else [hit(n) for n in range(1, 60)], error, []

    def search(self, question, k, doc_ids=None, use_bm25=True):
        self.calls.append(dict(question=question, k=k, doc_ids=doc_ids, use_bm25=use_bm25))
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


def pipeline(reranker=None, **kw):
    return RagPipeline(FakeSearcher(**kw), answerer=FakeAnswerer(), reranker=reranker)


def test_graph_is_a_straight_line():
    g = build_graph().get_graph()
    assert set(g.nodes) == {START, "retrieve", "generate", END}
    assert {(e.source, e.target) for e in g.edges} == {(START, "retrieve"), ("retrieve", "generate"), ("generate", END)}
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
    assert steps == ["retrieve", "generate"]


def test_search_failure_raises_instead_of_answering():
    rag = pipeline(error=TimeoutError("qdrant down"))
    with pytest.raises(TimeoutError):
        run(rag, "q")
    assert rag.answerer.calls == []  # no "not found" answer is produced for a broken service
