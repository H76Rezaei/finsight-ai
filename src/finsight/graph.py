"""The question-answering pipeline as a LangGraph graph (tracker task 14, decision D16).

    START -> retrieve -> generate -> END

Task 14 moves today's pipeline into LangGraph unchanged: ``retrieve`` is ``RagPipeline.retrieve`` (hybrid search,
D11, then the reranker, D13) and ``generate`` is the answerer with citations (D12). Same inputs, same chunks, same
answer as before. Task 15 adds one step in front (``prepare_query``: language, bank, report year) - see D9.

Decided 2026-12-17: no "grade the results, rewrite, search again" loop; extra LLM calls cannot fix an answer that is
not in the reports. Every question is searched once and answered once.

    from finsight.graph import run
    from finsight.rag import RagPipeline
    state = run(RagPipeline.open_default(), "What was Commerzbank's CET1 ratio at the end of 2024?",
                doc_ids=["commerzbank_2024_annual_report"])
    state["answer"].text, state["hits"]

Errors are not caught here: if search or the LLM call fails, ``run`` raises, as the pipeline did before. A failed
service must not turn into a "not found" answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from finsight.generate import Answer
from finsight.retrieval import Hit

if TYPE_CHECKING:
    from finsight.rag import RagPipeline

# Steps per run. The graph has two nodes and no loop, so a run takes 2 steps; LangGraph's own default (10,007 in
# LangGraph 1.3) would let a future loop bug run for thousands of LLM calls before stopping.
RECURSION_LIMIT = 10


class QAState(TypedDict, total=False):
    """What the graph knows about one question. Every key is replaced when a node writes it (no reducers)."""
    question: str               # the user's question, as asked
    doc_ids: list[str] | None   # reports to search; None = all reports, [] = none (unknown bank/year)
    use_bm25: bool              # False for questions not in English, until task 15 translates them (D11)
    hits: list[Hit]             # chunks given to the LLM, best first (written by retrieve)
    answer: Answer              # answer with citations (written by generate)


@dataclass
class QAContext:
    """Fixed for a run, not part of the state: the loaded indexes, reranker and answerer."""
    pipeline: RagPipeline


def retrieve(state: QAState, runtime: Runtime[QAContext]) -> dict:
    hits = runtime.context.pipeline.retrieve(state["question"], doc_ids=state.get("doc_ids"),
                                             use_bm25=state.get("use_bm25", True))
    return {"hits": hits}


def generate(state: QAState, runtime: Runtime[QAContext]) -> dict:
    return {"answer": runtime.context.pipeline.answerer.answer(state["question"], state["hits"])}


@cache
def build_graph() -> CompiledStateGraph:
    g = StateGraph(QAState, context_schema=QAContext)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


def run(pipeline: RagPipeline, question: str, doc_ids: list[str] | None = None, use_bm25: bool = True) -> QAState:
    """Answer one question; returns the final state (``answer`` and ``hits`` included)."""
    return build_graph().invoke({"question": question, "doc_ids": doc_ids, "use_bm25": use_bm25},
                                {"recursion_limit": RECURSION_LIMIT}, context=QAContext(pipeline))
