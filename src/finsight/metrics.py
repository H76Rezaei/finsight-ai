"""Retrieval metrics against evidence pages (used to compare chunking settings, later retrievers).

A retrieved chunk counts as relevant when its (doc_id, page) is one of the question's evidence pages.
This is page-level relevance: a chunk from the right page counts even if the answer sits in another
chunk of that page. Good enough to compare settings; the golden set (task 11) will be stricter.
"""

from __future__ import annotations

Page = tuple[str, int]  # (doc_id, page)


def hit_at_k(retrieved: list[Page], evidence: set[Page], k: int) -> float:
    """1.0 if at least one of the top-k results comes from an evidence page, else 0.0."""
    return float(any(r in evidence for r in retrieved[:k]))


def page_recall_at_k(retrieved: list[Page], evidence: set[Page], k: int) -> float:
    """Share of the evidence pages that appear among the top-k results."""
    if not evidence:
        return 0.0
    return len(set(retrieved[:k]) & evidence) / len(evidence)


def precision_at_k(retrieved: list[Page], evidence: set[Page], k: int) -> float:
    """Share of the top-k results that come from an evidence page (divided by k, also if fewer returned)."""
    return sum(r in evidence for r in retrieved[:k]) / k


def first_relevant_rank(retrieved: list[Page], evidence: set[Page]) -> int | None:
    """1-based rank of the first result from an evidence page, or None."""
    for i, r in enumerate(retrieved, 1):
        if r in evidence:
            return i
    return None
