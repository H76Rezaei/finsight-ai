"""The basic RAG pipeline (tracker task 9): hybrid search (D11) -> answer with citations (D12).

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
from finsight.retrieval import doc_ids_for


@dataclass
class RagPipeline:
    searcher: HybridSearcher
    answerer: Answerer = field(default_factory=make_answerer)  # LLM + citation method (D12)
    k: int = 10  # chunks given to the LLM

    @classmethod
    def open_default(cls, variant: str = "s400_o0_tables_nolabel", **kw) -> "RagPipeline":
        from finsight.hybrid import open_default
        return cls(open_default(variant), **kw)

    def answer(self, question: str, banks: list[str] | None = None, years: list[int] | None = None,
               doc_ids: list[str] | None = None, use_bm25: bool = True) -> Answer:
        if doc_ids is None:
            doc_ids = doc_ids_for(banks, years)
        hits = self.searcher.search(question, k=self.k, doc_ids=doc_ids, use_bm25=use_bm25)
        return self.answerer.answer(question, hits)
