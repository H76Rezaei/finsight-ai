import pytest

from finsight.hybrid import SparseIndex, rrf_fuse
from finsight.retrieval import Hit


def hit(cid, doc="db_2024", page=1, method="bm25"):
    return Hit(chunk_id=cid, doc_id=doc, page=page, section=None, text=cid, score=1.0, method=method)


def test_rrf_scores_and_dedup():
    bm25 = [hit("a"), hit("b"), hit("c")]
    dense = [hit("b"), hit("d"), hit("a")]
    out = rrf_fuse({"bm25": bm25, "dense": dense}, k=60, top=10)
    ids = [h.chunk_id for h in out]
    assert ids == ["b", "a", "d", "c"]  # b: 1/62+1/61, a: 1/61+1/63, d: 1/62, c: 1/63
    assert len(ids) == len(set(ids))
    assert out[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert all(h.method == "hybrid" for h in out)


def test_rrf_weight_zero_ignores_list_and_top_limits():
    out = rrf_fuse({"bm25": [hit("x")], "dense": [hit("a"), hit("b")]}, weights={"bm25": 0}, top=1)
    assert [h.chunk_id for h in out] == ["a"]


def test_rrf_single_list_keeps_order():
    hits = [hit(c) for c in "pqrs"]
    assert [h.chunk_id for h in rrf_fuse({"dense": hits})] == list("pqrs")


def test_rrf_counts_repeated_chunk_once_per_list():
    out = rrf_fuse({"bm25": [hit("a"), hit("a"), hit("b")]})
    assert out[0].score == pytest.approx(1 / 61)


def test_sparse_index_scores_and_filter():
    meta = [{"chunk_id": f"c{i}", "doc_id": d, "page": i, "section": None, "text": ""}
            for i, d in enumerate(["db_2024", "cbk_2024", "db_2024"])]
    idx = SparseIndex.build([{5: 0.5, 7: 0.1}, {5: 0.2}, {9: 0.3}], meta, vocab_size=10)
    q = {5: 1.0, 9: 2.0}
    assert idx.scores(q).tolist() == pytest.approx([0.5, 0.2, 0.6])
    assert [h.chunk_id for h in idx.search(q)] == ["c2", "c0", "c1"]
    assert [h.chunk_id for h in idx.search(q, doc_ids=["cbk_2024"])] == ["c1"]
    assert idx.search({}) == []


class FakeBM25:
    def __init__(self):
        self.queries = []

    def search(self, query, k, doc_ids):
        self.queries.append(query)
        return [hit("kw"), hit("both")]


def fake_dense(question, k, doc_ids):
    return [hit("both", method="vector"), hit("sem", method="vector")]


def test_hybrid_searcher_fuses_and_can_skip_bm25():
    from finsight.hybrid import HybridSearcher
    bm = FakeBM25()
    s = HybridSearcher(bm, fake_dense)
    assert [h.chunk_id for h in s.search("q")][0] == "both"
    s.search("Frage", bm25_query="question")
    assert bm.queries == ["q", "question"]
    assert [h.chunk_id for h in s.search("Frage", use_bm25=False)] == ["both", "sem"]
    assert s.search("q", doc_ids=[]) == []
