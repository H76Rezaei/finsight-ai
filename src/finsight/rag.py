"""The basic RAG pipeline: hybrid search (D11, top 50) -> reranker (D13, task 10) -> top k -> answer with
citations (D12). Since task 14, ``answer`` runs these steps as a LangGraph graph (finsight.graph, D16); this class
holds the loaded components the graph's steps use.

    from finsight.rag import RagPipeline
    rag = RagPipeline.open_default()
    rag = RagPipeline.open_default(preparer="claude")
    ans = rag.answer("Wie hoch war die CET1-Quote der Commerzbank Ende 2024?", banks=["Commerzbank"])

Scope (D17): the app is deployed for one bank and searches all of that bank's reports (``banks=[...]``); it is
not told which report holds the answer. ``years=`` still exists as a manual report-year filter but is not used by
the app or the evaluation: a question about 2022 figures needs the FY2023 report.

With a ``preparer`` (task 15, D9/D17) the graph first rewrites the question into the reports' language; BM25 then
searches with that text, so it stays on for every language. Without one, a question that is not in English should
be run with ``use_bm25=False`` (D11).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from finsight.generate import Answer, Answerer, make_answerer
from finsight.hybrid import HybridSearcher
from finsight.query_prep import QueryPreparer
from finsight.rerank import Reranker, rerank
from finsight.retrieval import doc_ids_for


@dataclass
class RagPipeline:
    searcher: HybridSearcher
    answerer: Answerer = field(default_factory=make_answerer)  # LLM + citation method (D12)
    k: int = 10  # chunks given to the LLM
    reranker: Reranker | None = None  # None = hybrid order only (as in task 9)
    rerank_depth: int = 50  # hybrid candidates the reranker re-sorts (D13)
    preparer: QueryPreparer | None = None  # task 15: question -> reports' language + data years (D9/D17)
    dense_on_rewrite: bool = False  # True: vector search + reranker also use the rewritten question (measured, D17)

    @classmethod
    def open_default(cls, variant: str = "s400_o0_tables_nolabel", reranker: str | None = "bge",
                     embed: str = "bge-m3", preparer: str | None = None, **kw) -> "RagPipeline":
        from finsight.hybrid import open_default
        from finsight.rerank import load_reranker
        if preparer == "claude":
            from finsight.query_prep import ClaudeQueryPreparer
            kw["preparer"] = ClaudeQueryPreparer()
        elif preparer is not None:
            raise ValueError(f"unknown preparer {preparer!r}")
        return cls(open_default(variant, embed), reranker=load_reranker(reranker) if reranker else None, **kw)

    def retrieve(self, question: str, doc_ids: list[str] | None = None, use_bm25: bool = True,
                 bm25_query: str | None = None):
        """``bm25_query``: text for BM25 instead of ``question`` (the rewritten question, D9)."""
        kw = dict(doc_ids=doc_ids, use_bm25=use_bm25)
        if bm25_query is not None:
            kw["bm25_query"] = bm25_query
        if self.reranker is None:
            return self.searcher.search(question, k=self.k, **kw)
        cands = self.searcher.search(question, k=self.rerank_depth, **kw)
        return rerank(self.reranker, question, cands, top=self.k)

    def answer(self, question: str, banks: list[str] | None = None, years: list[int] | None = None,
               doc_ids: list[str] | None = None, use_bm25: bool = True) -> Answer:
        if doc_ids is None:
            doc_ids = doc_ids_for(banks, years)
        from finsight.graph import run
        return run(self, question, doc_ids=doc_ids, use_bm25=use_bm25)["answer"]
