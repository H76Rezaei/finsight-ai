from finsight.rag import RagPipeline
from finsight.rerank import rerank, with_header
from finsight.retrieval import Hit


def hit(cid, text, page=1):
    return Hit(chunk_id=cid, doc_id="commerzbank_2024_annual_report", page=page, section="Risk report", text=text,
               score=0.0, method="hybrid")


class FakeReranker:
    name = "fake"

    def __init__(self):
        self.seen = []

    def scores(self, question, texts):
        self.seen = texts
        return [float("CET1" in t) + 0.1 * len(t) / 1000 for t in texts]


def test_rerank_orders_by_score_and_keeps_ties_stable():
    hits = [hit("a", "branches"), hit("b", "CET1 ratio 15.1%"), hit("c", "branches")]
    out = rerank(FakeReranker(), "CET1?", hits, top=2)
    assert [h.chunk_id for h in out] == ["b", "a"]
    assert out[0].method == "rerank"


def test_rerank_header_names_report_page_section():
    r = FakeReranker()
    rerank(r, "q", [hit("a", "text", page=47)])
    assert r.seen[0].splitlines()[0].startswith("Commerzbank annual report 2024, PDF page 47, section: Risk report")
    assert with_header(hit("a", "text")).endswith("\ntext")
    rerank(r, "q", [hit("a", "text")], header=False)
    assert r.seen == ["text"]


def test_rerank_empty():
    assert rerank(FakeReranker(), "q", []) == []


class FakeSearcher:
    def __init__(self, hits):
        self.hits, self.asked_k = hits, None

    def search(self, question, k=10, doc_ids=None, use_bm25=True):
        self.asked_k = k
        return self.hits[:k]


def test_pipeline_reranks_depth_then_cuts_to_k():
    hits = [hit(str(i), "x") for i in range(60)] + []
    hits[40] = hit("40", "CET1")
    s = FakeSearcher(hits)
    rag = RagPipeline(searcher=s, answerer=None, k=5, reranker=FakeReranker(), rerank_depth=50)
    got = rag.retrieve("CET1?")
    assert s.asked_k == 50 and len(got) == 5 and got[0].chunk_id == "40"
    rag.reranker = None
    assert [h.chunk_id for h in rag.retrieve("q")] == ["0", "1", "2", "3", "4"]
