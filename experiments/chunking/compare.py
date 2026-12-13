"""Compare chunking variants with BM25 on the 10 benchmark questions (tracker task 5).

Variants:
  raw_s400_o0   blocks as extracted (no menu/header removal, no CBK paragraph rebuilding,
                no hyphen joining), packed the same way: the "before cleanup" baseline (D3, D5)
  s400_o0       clean paragraphs, ~400 tokens, no overlap
  s400_o50      clean paragraphs, ~400 tokens, ~50-token overlap
  ...+section   same chunks, but BM25 indexes the section name (running header) in front of the text

Search: BM25 (rank_bm25.BM25Okapi, default k1/b) over all chunks of all 8 reports, lower-cased word tokens.
Relevance: chunk's (doc_id, page) is in eval/evidence_pages.json (page-level, unverified labels).

Run from the repo root after scripts/build_paragraphs.py and scripts/build_chunks.py:
  python experiments/chunking/compare.py
Writes experiments/chunking/out/results.json and per-question top-10 lists.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from finsight.chunks import Chunk, page_chunks, read_chunks  # noqa: E402
from finsight.extract import read_jsonl  # noqa: E402
from finsight.metrics import first_relevant_rank, hit_at_k, page_recall_at_k, precision_at_k  # noqa: E402
from finsight.paragraphs import Paragraph  # noqa: E402

OUT = Path(__file__).parent / "out"
KS = (5, 10)


# Small English stop-word list (question words and function words), applied to chunks and questions alike.
STOP = set("""a an and are as at be by did do does for from had has have how in is it its of on or
than that the their there these this to was were what which who with""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOP]


def load_questions() -> dict[str, str]:
    qs = {}
    for line in (ROOT / "eval" / "questions.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|[^|]*\|([^|]*)\|", line)
        if m:
            qs[m.group(1)] = m.group(2).strip()
    return qs


def load_evidence() -> dict[str, set[tuple[str, int]]]:
    raw = json.loads((ROOT / "eval" / "evidence_pages.json").read_text(encoding="utf-8"))
    return {q: {(doc, p) for doc, pages in v.items() for p in pages} for q, v in raw.items() if not q.startswith("_")}


def raw_chunks() -> list[Chunk]:
    """Baseline: every extracted block is a 'paragraph', nothing removed, no hyphen joining."""
    out: list[Chunk] = []
    for path in sorted((ROOT / "data" / "processed" / "pages").glob("*.jsonl")):
        paras = [Paragraph(p.doc_id, p.page, None, b.text, b.lines) for p in read_jsonl(path) for b in p.blocks]
        by_page: dict[int, list[Paragraph]] = {}
        for para in paras:
            by_page.setdefault(para.page, []).append(para)
        for page in sorted(by_page):
            out.extend(page_chunks(by_page[page], vocab=set(), max_tokens=400, overlap_tokens=0))
    return out


def load_variant(name: str) -> list[Chunk]:
    return [c for path in sorted((ROOT / "data" / "processed" / "chunks" / name).glob("*.jsonl"))
            for c in read_chunks(path)]


def indexed_text(c: Chunk, with_section: bool) -> str:
    return f"{c.section}\n{c.text}" if with_section and c.section else c.text


def evaluate(name: str, chunks: list[Chunk], questions, evidence, scoped: bool) -> dict:
    """``scoped``: search only the reports that hold the evidence (as if a filter on bank + year had
    picked the right report). This isolates chunking from the separate problem of finding the right report."""
    with_section = name.endswith("+section")
    bm25 = BM25Okapi([tokenize(indexed_text(c, with_section)) for c in chunks])
    per_q = {}
    for q, text in questions.items():
        scores = bm25.get_scores(tokenize(text))
        docs = {d for d, _ in evidence[q]}
        pool = [i for i in range(len(chunks)) if not scoped or chunks[i].doc_id in docs]
        top = sorted(pool, key=lambda i: -scores[i])[:50]
        pages = [(chunks[i].doc_id, chunks[i].page) for i in top]
        ev = evidence[q]
        per_q[q] = {
            **{f"hit@{k}": hit_at_k(pages, ev, k) for k in KS},
            **{f"recall@{k}": page_recall_at_k(pages, ev, k) for k in KS},
            **{f"precision@{k}": precision_at_k(pages, ev, k) for k in KS},
            "first_rank": first_relevant_rank(pages, ev),
            "top10": [f"{chunks[i].chunk_id} {chunks[i].text[:80]!r}" for i in top[:10]],
        }
    keys = [k for k in next(iter(per_q.values())) if "@" in k]
    mean = {k: sum(r[k] for r in per_q.values()) / len(per_q) for k in keys}
    return {"variant": name, "scope": "report" if scoped else "corpus", "n_chunks": len(chunks),
            "mean": mean, "questions": per_q}


def main() -> None:
    questions, evidence = load_questions(), load_evidence()
    assert set(questions) == set(evidence), (questions.keys(), evidence.keys())
    o0, o50 = load_variant("s400_o0"), load_variant("s400_o50")
    variants = {"raw_s400_o0": raw_chunks(), "s400_o0": o0, "s400_o50": o50,
                "s400_o0+section": o0, "s400_o50+section": o50}
    results = [evaluate(n, c, questions, evidence, scoped) for scoped in (False, True) for n, c in variants.items()]
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    keys = list(results[0]["mean"])
    print("| search in | variant | chunks | " + " | ".join(keys) + " |")
    for r in results:
        print(f"| {r['scope']} | {r['variant']} | {r['n_chunks']} | "
              + " | ".join(f"{r['mean'][k]:.2f}" for k in keys) + " |")
    print("\nfirst relevant rank per question (None = not in top 50):")
    print("| q | " + " | ".join(f"{r['scope']} {r['variant']}" for r in results) + " |")
    for q in questions:
        print(f"| {q} | " + " | ".join(str(r["questions"][q]["first_rank"]) for r in results) + " |")


if __name__ == "__main__":
    main()
