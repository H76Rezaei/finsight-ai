"""The question-answering pipeline as a LangGraph graph (tracker tasks 14 and 15, decisions D16, D17).

    START -> prepare_query -> retrieve -> generate -> END

``prepare_query`` (task 15, D9/D17) makes one LLM call that returns the question in the reports' language and the
data years it asks about (``finsight.query_prep``). ``retrieve`` is ``RagPipeline.retrieve`` (hybrid search, D11,
then the reranker, D13): BM25 searches with the rewritten question, so it stays on for German questions; the vector
search and reranker keep the original question (bge-m3 is multilingual) unless ``dense_on_rewrite`` is set.
``generate`` is the answerer with citations (D12); it gets the original question plus the rewritten one and answers
in the user's language.

Without a preparer in the pipeline, ``prepare_query`` does nothing and the graph behaves exactly as in task 14.
A caller may also pass an already ``prepared`` query (experiments reuse saved rewrites instead of paying again).

Decided 2026-12-17: no "grade the results, rewrite, search again" loop; extra LLM calls cannot fix an answer that is
not in the reports. Every question is searched once and answered once.

    from finsight.graph import run
    from finsight.rag import RagPipeline
    state = run(RagPipeline.open_default(), "What was Commerzbank's CET1 ratio at the end of 2024?",
                doc_ids=["commerzbank_2024_annual_report"])
    state["answer"].text, state["hits"]

Errors are not caught here: if query preparation, search or the LLM call fails, ``run`` raises, as the pipeline did
before. A failed service must not turn into a "not found" answer, and a failed rewrite must not silently fall back
to searching with the untranslated question.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from finsight.generate import Answer
from finsight.query_prep import PreparedQuery, answer_question
from finsight.retrieval import Hit

if TYPE_CHECKING:
    from finsight.rag import RagPipeline

# Steps per run. The graph has three nodes and no loop, so a run takes 3 steps; LangGraph's own default (10,007 in
# LangGraph 1.3) would let a future loop bug run for thousands of LLM calls before stopping.
RECURSION_LIMIT = 10


class QAState(TypedDict, total=False):
    """What the graph knows about one question. Every key is replaced when a node writes it (no reducers)."""
    question: str               # the user's question, as asked
    doc_ids: list[str] | None   # reports to search; None = all reports, [] = none (unknown bank/year)
    use_bm25: bool              # without a rewrite: False for questions not in English (D11)
    prepared: PreparedQuery | None  # reports'-language question + data years (written by prepare_query)
    hits: list[Hit]             # chunks given to the LLM, best first (written by retrieve)
    answer: Answer              # answer with citations (written by generate)


@dataclass
class QAContext:
    """Fixed for a run, not part of the state: the loaded indexes, reranker and answerer."""
    pipeline: RagPipeline


def prepare_query(state: QAState, runtime: Runtime[QAContext]) -> dict:
    if state.get("prepared") is not None:  # given by the caller (saved rewrite)
        return {}
    preparer = runtime.context.pipeline.preparer
    return {"prepared": preparer.prepare(state["question"]) if preparer else None}


def retrieve(state: QAState, runtime: Runtime[QAContext]) -> dict:
    pipe, p = runtime.context.pipeline, state.get("prepared")
    if p is None:
        hits = pipe.retrieve(state["question"], doc_ids=state.get("doc_ids"), use_bm25=state.get("use_bm25", True))
    else:  # BM25 gets the question in the reports' language, so it is used for every language (D17)
        question = p.search_query if pipe.dense_on_rewrite else state["question"]
        hits = pipe.retrieve(question, doc_ids=state.get("doc_ids"), use_bm25=True, bm25_query=p.search_query)
    return {"hits": hits}


def generate(state: QAState, runtime: Runtime[QAContext]) -> dict:
    p = state.get("prepared")
    question = answer_question(p) if p is not None else state["question"]
    return {"answer": runtime.context.pipeline.answerer.answer(question, state["hits"])}


@cache
def build_graph() -> CompiledStateGraph:
    g = StateGraph(QAState, context_schema=QAContext)
    g.add_node("prepare_query", prepare_query)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_edge(START, "prepare_query")
    g.add_edge("prepare_query", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


def run(pipeline: RagPipeline, question: str, doc_ids: list[str] | None = None, use_bm25: bool = True,
        prepared: PreparedQuery | None = None) -> QAState:
    """Answer one question; returns the final state (``prepared``, ``hits`` and ``answer`` included)."""
    return build_graph().invoke({"question": question, "doc_ids": doc_ids, "use_bm25": use_bm25,
                                 "prepared": prepared},
                                {"recursion_limit": RECURSION_LIMIT}, context=QAContext(pipeline))
