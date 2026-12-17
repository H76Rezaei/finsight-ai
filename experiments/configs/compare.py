"""Task 13, stage 1: compare pipeline configurations on retrieval only, golden set, no LLM ($0).

Every configuration changes one setting of today's pipeline (A):

  A  baseline      s400 chunks, bge-m3, hybrid BM25 + dense (RRF k=60, D11), bge-reranker top 10 of 50 (D13)
  B  vector_only   as A, BM25 off (dense only)
  C  no_rerank     as A, reranker off (hybrid top 10)
  D  chunks_200    as A, ~200-token chunks
  E  chunks_800    as A, ~800-token chunks
  F  qwen3_embed   as A, Qwen3-Embedding-0.6B instead of bge-m3

Same scope rule as scripts/evaluate.py: each question searches only the report(s) holding its evidence (stands in
for the task-15 bank/year filter); German questions run dense only (D11). Unanswerable items have no evidence
pages, so they are left out here (they are covered by the judged runs in stage 2).

Scores per item and language (page level, as evidence_hit in task 12):
  hit@k        every evidence group (fact) has a chunk from one of its pages in the top k
  full_rank    smallest k at which that is true (None if not within the 10 chunks)
  ctx_tokens   tokens of the 10 chunks that would go to the answer LLM (drives answer cost)

Dense search is exact (numpy dot product over the cached vectors), which gives the same ranking as Qdrant's local
mode. Reranker scores are cached in out/rerank_scores.jsonl, so configurations that share chunks share scores and a
stopped run resumes. Speed is not measured here (an embedding job shares the CPU); see --latency.

  python experiments/configs/compare.py --configs A B C        # retrieval scores -> out/<config>.jsonl
  python experiments/configs/compare.py --latency --configs A B C D E F --n 20   # seconds per question, idle CPU
  python experiments/configs/compare.py --report
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import jobs, scope  # noqa: E402
from finsight.bm25 import BM25Index  # noqa: E402
from finsight.chunks import count_tokens  # noqa: E402
from finsight.config import PROCESSED_DIR  # noqa: E402
from finsight.embed import MODELS, VectorCache, encode_queries, load_model  # noqa: E402
from finsight.golden import GoldenItem, load_golden  # noqa: E402
from finsight.hybrid import HybridSearcher  # noqa: E402
from finsight.rerank import load_reranker, with_header  # noqa: E402
from finsight.retrieval import Hit  # noqa: E402

OUT = Path(__file__).parent / "out"
K, DEPTH = 10, 50


@dataclass(frozen=True)
class Config:
    key: str
    name: str
    variant: str = "s400_o0_tables_nolabel"
    embed: str = "bge-m3"
    bm25: bool = True
    rerank: bool = True


CONFIGS = {c.key: c for c in [
    Config("A", "baseline"),
    Config("B", "vector_only", bm25=False),
    Config("C", "no_rerank", rerank=False),
    Config("D", "chunks_200", variant="s200_o0_tables_nolabel"),
    Config("E", "chunks_800", variant="s800_o0_tables_nolabel"),
    Config("F", "qwen3_embed", embed="qwen3-0.6b"),
]}


class Corpus:
    """Chunks of one variant (from the BM25 index metadata) + their vectors from one embedding model."""

    def __init__(self, variant: str, embed: str):
        self.bm25 = BM25Index.load(PROCESSED_DIR / "bm25" / variant)
        self.meta = self.bm25.meta
        self.doc_of = np.array([m["doc_id"] for m in self.meta])
        self.matrix = VectorCache(MODELS[embed]).matrix([m["text"] for m in self.meta])
        self.tokens = {m["chunk_id"]: count_tokens(m["text"]) for m in self.meta}

    def dense(self, qvec: np.ndarray, depth: int, doc_ids: list[str] | None) -> list[Hit]:
        idx = np.arange(len(self.meta)) if doc_ids is None else np.flatnonzero(np.isin(self.doc_of, doc_ids))
        s = self.matrix[idx] @ qvec
        top = idx[np.argsort(-s, kind="stable")[:depth]]
        return [Hit(**self.meta[i], score=float(self.matrix[i] @ qvec), method="vector") for i in top]


class RerankCache:
    def __init__(self, path: Path = OUT / "rerank_scores.jsonl"):
        self.path, self.model = path, None
        self.scores: dict[str, float] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                self.scores[d["key"]] = d["score"]

    def rerank(self, question: str, variant: str, hits: list[Hit], top: int = K) -> list[Hit]:
        keys = [f"{variant}|{h.chunk_id}|{question}" for h in hits]
        todo = [i for i, k in enumerate(keys) if k not in self.scores]
        if todo:
            if self.model is None:
                self.model = load_reranker("bge")
            s = self.model.scores(question, [with_header(hits[i]) for i in todo])
            with self.path.open("a", encoding="utf-8") as f:
                for i, v in zip(todo, s):
                    self.scores[keys[i]] = v
                    f.write(json.dumps({"key": keys[i], "score": v}) + "\n")
        order = sorted(range(len(hits)), key=lambda i: -self.scores[keys[i]])  # stable, as finsight.rerank
        return [hits[i] for i in order[:top]]


def full_rank(item: GoldenItem, pages: list[tuple[str, int]]) -> int | None:
    groups = item.evidence_groups()
    for k in range(1, len(pages) + 1):
        got = set(pages[:k])
        if all(g & got for g in groups):
            return k
    return None


def answerable_jobs():
    return [j for j in jobs(load_golden(), ["en", "de"]) if j[0].answerable]


def run_config(cfg: Config, rc: RerankCache, qcache: dict) -> None:
    out = OUT / f"{cfg.key}_{cfg.name}.jsonl"
    done = {(d["id"], d["lang"]) for d in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    todo = [j for j in answerable_jobs() if (j[0].id, j[1]) not in done]
    if not todo:
        print(f"{cfg.key} {cfg.name}: done")
        return
    corpus = Corpus(cfg.variant, cfg.embed)
    spec = MODELS[cfg.embed]
    qkey = lambda q: f"{cfg.embed}|{q}"  # noqa: E731
    need = [q for _, _, q in todo if qkey(q) not in qcache]
    if need:
        model = load_model(spec)
        for q, v in zip(need, encode_queries(model, spec, need)):
            qcache[qkey(q)] = v
        del model
    searcher = HybridSearcher(corpus.bm25, lambda q, d, docs: corpus.dense(qcache[qkey(q)], d, docs), depth=DEPTH)
    with out.open("a", encoding="utf-8") as f:
        for n, (it, lang, q) in enumerate(todo, 1):
            use_bm25 = cfg.bm25 and lang == "en"
            if cfg.rerank:
                cands = searcher.search(q, k=DEPTH, doc_ids=scope(it), use_bm25=use_bm25)
                hits = rc.rerank(q, cfg.variant, cands)
            else:
                hits = searcher.search(q, k=K, doc_ids=scope(it), use_bm25=use_bm25)
            pages = [h.ref for h in hits]
            r = full_rank(it, pages)
            f.write(json.dumps({"id": it.id, "lang": lang, "type": it.type, "full_rank": r,
                                "hit@1": r is not None and r <= 1, "hit@5": r is not None and r <= 5,
                                "hit@10": r is not None,
                                "ctx_tokens": sum(corpus.tokens[h.chunk_id] for h in hits),
                                "chunks": [h.chunk_id for h in hits], "pages": pages}) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"{cfg.key} {cfg.name}: {n}/{len(todo)}", flush=True)


def latency(keys: list[str], n: int, seed: int = 13) -> None:
    """Seconds per question for retrieval (query embedding + search + fusion) and reranking, on n English
    questions, reranker scores not cached. Run with nothing else on the CPU."""
    items = [j for j in answerable_jobs() if j[1] == "en"]
    sample = random.Random(seed).sample(items, n)
    rows = []
    reranker = load_reranker("bge")
    for key in keys:
        cfg = CONFIGS[key]
        corpus, spec = Corpus(cfg.variant, cfg.embed), MODELS[cfg.embed]
        model = load_model(spec)
        encode_queries(model, spec, ["warm-up"])
        searcher = HybridSearcher(corpus.bm25, lambda q, d, docs: corpus.dense(
            encode_queries(model, spec, [q])[0], d, docs), depth=DEPTH)
        t_search, t_rerank = [], []
        for it, lang, q in sample:
            t0 = time.perf_counter()
            hits = searcher.search(q, k=DEPTH if cfg.rerank else K, doc_ids=scope(it), use_bm25=cfg.bm25)
            t1 = time.perf_counter()
            if cfg.rerank:
                reranker.scores(q, [with_header(h) for h in hits])
            t_search.append(t1 - t0)
            t_rerank.append(time.perf_counter() - t1 if cfg.rerank else 0.0)
        row = {"config": key, "name": cfg.name, "n": n, "search_s": round(median(t_search), 3),
               "rerank_s": round(median(t_rerank), 2),
               "total_s": round(median(a + b for a, b in zip(t_search, t_rerank)), 2)}
        print(row, flush=True)
        rows.append(row)
        del model
    (OUT / "latency.json").write_text(json.dumps(rows, indent=1))


def report() -> None:
    lat = {r["config"]: r for r in json.loads((OUT / "latency.json").read_text())} \
        if (OUT / "latency.json").exists() else {}
    print("| config | n | hit@1 | hit@5 | hit@10 | single-company hit@10 | EN hit@10 | DE hit@10 | "
          "context tokens (median) | seconds/question |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for cfg in CONFIGS.values():
        p = OUT / f"{cfg.key}_{cfg.name}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        m = lambda rs, k: f"{mean(float(r[k]) for r in rs):.2f}" if rs else "-"  # noqa: E731
        single = [r for r in rows if r["type"] != "cross_comparison"]
        en = [r for r in rows if r["lang"] == "en"]
        de = [r for r in rows if r["lang"] == "de"]
        sec = lat.get(cfg.key, {}).get("total_s", "-")
        print(f"| {cfg.key} {cfg.name} | {len(rows)} | {m(rows, 'hit@1')} | {m(rows, 'hit@5')} | "
              f"{m(rows, 'hit@10')} | {m(single, 'hit@10')} | {m(en, 'hit@10')} | {m(de, 'hit@10')} | "
              f"{median(r['ctx_tokens'] for r in rows):.0f} | {sec} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report:
        return report()
    if args.latency:
        return latency(args.configs, args.n)
    rc, qcache = RerankCache(), {}
    for key in args.configs:
        run_config(CONFIGS[key], rc, qcache)


if __name__ == "__main__":
    main()
