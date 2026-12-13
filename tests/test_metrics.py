from finsight.metrics import first_relevant_rank, hit_at_k, page_recall_at_k, precision_at_k

EV = {("db", 44), ("db", 2)}
RET = [("db", 10), ("db", 44), ("db", 44), ("cbk", 2), ("db", 2)]


def test_hit_at_k():
    assert hit_at_k(RET, EV, 1) == 0.0
    assert hit_at_k(RET, EV, 2) == 1.0


def test_page_recall_counts_distinct_evidence_pages():
    assert page_recall_at_k(RET, EV, 3) == 0.5  # p.44 twice still one page
    assert page_recall_at_k(RET, EV, 5) == 1.0


def test_precision_counts_every_relevant_result():
    assert precision_at_k(RET, EV, 3) == 2 / 3
    assert precision_at_k(RET, EV, 5) == 3 / 5
    assert precision_at_k(RET[:1], EV, 5) == 0.0


def test_first_relevant_rank():
    assert first_relevant_rank(RET, EV) == 2
    assert first_relevant_rank(RET, {("x", 1)}) is None
