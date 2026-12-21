"""The basic RAG pipeline: hybrid search (D11, top 50) -> reranker (D13, task 10) -> top k -> answer with
citations (D12). Since task 14, ``answer`` runs these steps as a LangGraph graph (finsight.graph, D16); this class
holds the loaded components the graph's steps use.

    from finsight.rag import RagPipeline
    rag = RagPipeline.open_default()
    ans = rag.answer("What was Commerzbank's CET1 ratio at the end of 2024?", banks=["Commerzbank"], years=[2024])

Bank/year filters are given by the caller for now; extracting them from the question is part of the task-15
query-rewrite step (D9). So is translating the BM25 query: until then a question that is not in English should be
run with ``use_bm25=False`` (D11).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from finsight.generate import Answer, Answerer, make_answerer
from finsight.hybrid import HybridSearcher
from finsight.rerank import Reranker, rerank
from finsight.retrieval import doc_ids_for


@dataclass
class RagPipeline:
    searcher: HybridSearcher
    answerer: Answerer = field(default_factory=make_answerer)  # LLM + citation method (D12)
    k: int = 10  # chunks given to the LLM
    reranker: Reranker | None = None  # None = hybrid order only (as in task 9)
    rerank_depth: int = 50  # hybrid candidates the reranker re-sorts (D13)

    @classmethod
    def open_default(cls, variant: str = "s400_o0_tables_nolabel", reranker: str | None = "bge",
                     embed: str = "bge-m3", **kw) -> "RagPipeline":
        from finsight.hybrid import open_default
        from finsight.rerank import load_reranker
        return cls(open_default(variant, embed), reranker=load_reranker(reranker) if reranker else None, **kw)

    def retrieve(self, question: str, doc_ids: list[str] | None = None, use_bm25: bool = True):
        if self.reranker is None:
            return self.searcher.search(question, k=self.k, doc_ids=doc_ids, use_bm25=use_bm25)
        cands = self.searcher.search(question, k=self.rerank_depth, doc_ids=doc_ids, use_bm25=use_bm25)
        return rerank(self.reranker, question, cands, top=self.k)

    def answer(self, question: str, banks: list[str] | None = None, years: list[int] | None = None,
               doc_ids: list[str] | None = None, use_bm25: bool = True) -> Answer:
        if doc_ids is None:
            doc_ids = doc_ids_for(banks, years)
        from finsight.graph import run
        return run(self, question, doc_ids=doc_ids, use_bm25=use_bm25)["answer"]
