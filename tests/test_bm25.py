import math

import numpy as np
import pytest

from finsight.bm25 import BM25Index, tokenize
from finsight.chunks import Chunk
from finsight.retrieval import Report, doc_ids_for


def chunk(i, doc, text):
    return Chunk(chunk_id=f"{doc}:p{i}:c0", doc_id=doc, page=i, section=None, kind="text", text=text)


CHUNKS = [
    chunk(1, "db_2024", "Net cash provided by (used in) operating activities was € 30.1 billion."),
    chunk(2, "db_2024", "Net revenues were € 30.1 billion in 2024."),
    chunk(3, "cbk_2024", "The CET1 ratio rose to 15.1%. Tier 1 capital increased."),
    chunk(4, "cbk_2023", "Operating expenses of the bank decreased in 2023."),
]


@pytest.mark.parametrize("text, expected", [
    ("What were ING's operating expenses in FY2024?", ["ing", "oper", "expens", "2024"]),
    ("FY 2023 and FY24", ["2023", "2024"]),
    ("CET1 ratio, Tier 1", ["cet1", "ratio", "tier", "1"]),
    ("€ 30.1 billion, 12,121 million", ["30.1", "billion", "12,121", "million"]),
    ("risk-weighted assets", ["risk", "weight", "asset"]),
    ("ratio2", ["ratio2"]),  # footnote marker left glued (D2)
])
def test_tokenize(text, expected):
    assert tokenize(text) == expected


def test_score_matches_formula():
    idx = BM25Index.build(CHUNKS, k1=1.5, b=0.75)
    lengths = [len(tokenize(c.text)) for c in CHUNKS]
    avg = sum(lengths) / len(lengths)
    n, df = 4, 2  # "oper" occurs in chunks 1 and 4
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * lengths[0] / avg))
    assert idx.scores("operating")[0] == pytest.approx(expected)
    assert idx.scores("operating")[1] == 0


def test_search_ranks_and_filters():
    idx = BM25Index.build(CHUNKS)
    hits = idx.search("operating cash flow")
    assert hits[0].chunk_id == "db_2024:p1:c0" and hits[0].method == "bm25"
    assert [h.doc_id for h in idx.search("operating", doc_ids=["cbk_2023"])] == ["cbk_2023"]
    assert idx.search("operating", doc_ids=[]) == []
    assert idx.search("unknownword") == []


def test_save_load_roundtrip(tmp_path):
    idx = BM25Index.build(CHUNKS)
    idx.save(tmp_path)
    again = BM25Index.load(tmp_path)
    np.testing.assert_allclose(again.scores("CET1 ratio 2024"), idx.scores("CET1 ratio 2024"))
    assert again.search("CET1")[0] == idx.search("CET1")[0]


def test_doc_ids_for():
    reports = (Report("db_2024", "Deutsche Bank", 2024), Report("db_2023", "Deutsche Bank", 2023),
               Report("cbk_2024", "Commerzbank", 2024))
    assert doc_ids_for(reports=reports) is None
    assert doc_ids_for(["deutsche bank"], reports=reports) == ["db_2024", "db_2023"]
    assert doc_ids_for(years=[2024], reports=reports) == ["db_2024", "cbk_2024"]
    assert doc_ids_for(["Commerzbank"], [2023], reports=reports) == []
    assert doc_ids_for(["UniCredit"], reports=reports) == []
