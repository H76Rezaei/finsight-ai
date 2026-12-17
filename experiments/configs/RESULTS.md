# Task 13: comparing pipeline configurations

Today's pipeline (**A**): s400 chunks (~400 tokens, D8/D10) → bge-m3 dense + BM25 fused with RRF k=60 (D11) →
bge-reranker-v2-m3 on the top 50, keep 10 (D13) → Claude Sonnet 5.5 with citations (D12).
Every other configuration changes **one** setting of A:

| config | what changes |
|---|---|
| A baseline | nothing |
| B vector_only | BM25 off (dense only) |
| C no_rerank | reranker off (hybrid top 10) |
| D chunks_200 | ~200-token chunks (34,884 chunks instead of 16,280) |
| E chunks_800 | ~800-token chunks (9,400 chunks) |
| F qwen3_embed | Qwen3-Embedding-0.6B instead of bge-m3 |

Plan agreed with the project owner (2026-12-16): two stages, total spend under $15 (Claude + Gemini together, enforced
in code).

1. **Stage 1, retrieval only ($0):** every configuration on all answerable golden items (88 English + 12 German = 100).
2. **Stage 2, judged:** only finalists, Claude answers + Gemini 3.8 Flash judge (D14) on a fixed half of the golden set
   (`eval/subset_55.json`: half of every question type, 48 EN + 7 DE, seed 13). A's judged scores come from the task-12
   run on the same items (same pipeline, same judge), so A cost nothing here.

Code: `experiments/configs/compare.py` (stage 1, speed), `scripts/evaluate.py` with `--variant/--embed/--no-bm25/
--no-rerank/--subset/--ledger` (stage 2). Per-item results in `experiments/configs/out/`.

## Stage 1: retrieval (100 answerable items)

Same scope rule as task 12: each question searches only the report(s) holding its evidence (stand-in for the task-15
bank/year filter); German questions are dense only (D11). A hit = every evidence fact has a chunk from one of its pages
among the top k (page level, = `evidence_hit` in task 12). "single-company" = 90 items without the cross-bank questions.

| config | hit@1 | hit@5 | hit@10 | single-company hit@10 | EN hit@10 (88) | DE hit@10 (12) | context tokens to the LLM (median) | retrieval seconds / question |
|---|---|---|---|---|---|---|---|---|
| A baseline | 0.39 | 0.77 | 0.86 | 0.90 | 0.88 | 0.75 | 3,266 | 11.0 |
| B vector_only | 0.39 | 0.73 | 0.88 | 0.93 | 0.90 | 0.75 | 3,264 | 9.4 |
| C no_rerank | 0.37 | 0.69 | 0.81 | 0.87 | 0.83 | 0.67 | 3,204 | 0.2 |
| D chunks_200 | 0.42 | 0.80 | 0.85 | 0.90 | 0.85 | 0.83 | 1,659 | 5.3 |
| **E chunks_800** | **0.44** | **0.83** | **0.94** | **0.99** | **0.95** | 0.83 | 6,228 | 22.5 |
| F qwen3_embed | 0.39 | 0.79 | 0.87 | 0.92 | 0.88 | 0.83 | 3,226 | 10.4 |

Sanity check: A's hit@10 matches task 12's `evidence_hit` on all 100 items.

Seconds: median over 20 English questions (seed 13) on the sandbox CPU (4 cores, no GPU, nothing else running):
query embedding + search + fusion + reranking of 50 candidates. Almost all of it is the reranker; on a GPU it would be
far smaller. The answer LLM call (~2.5 s) is not included.

Per-question differences in hit@10 against A:

- **B** finds 4 that A misses, misses 2 that A finds (net +2). German items are identical (they were dense-only already).
- **C** misses 10 that A finds, finds 5 that A misses (net -5): the reranker earns its 11 s.
- **D** about level with A (−1 at hit@10, +3 at hit@5), with half the text per answer.
- **E** finds 8 that A misses and misses none, all Deutsche Bank or Commerzbank (4 table facts, 1 comparison, 1 two-places, 1 text question in EN and DE).
- **F** finds 2 German items A misses, misses 1 (net +1). Same picture as task 6: Qwen3 ≈ bge-m3.

Differences of 1–2 items out of 100 are not meaningful; only C (worse) and E (better) clearly differ from A.

Why E may look better: ten 800-token chunks carry about twice as much text as ten 400-token chunks, so they cover more
of each page and more pages' worth of text. That is a real benefit for the answer step, but it is paid for in LLM
input tokens and reranker time (below).

## Stage 2: judged answers (finalist E)

Only E was judged: B, D and F were within 1–2 items of A in stage 1, so a judged run was not expected to show a
difference worth its cost; C is clearly worse. The run is `eval/runs/2026-12-16_t13_E_chunks800/`.

All 55 items judged (the last 6 after the owner topped up the Gemini credit, 2026-12-17). A's scores are from the
task-12 run on the same items. "single-company" = 44 items without cross-bank and unanswerable questions.

| | A all 55 | E all 55 | A single-company 44 | E single-company 44 |
|---|---|---|---|---|
| answer_correctness | 0.953 | 0.960 | 0.995 | 0.995 |
| faithfulness | 0.991 | 0.988 | 0.997 | 1.000 |
| answer_relevancy | 0.883 | 0.891 | 0.889 | 0.897 |
| contextual_precision | 0.759 | 0.746 | 0.808 | 0.789 |
| contextual_recall | 0.891 | 0.909 | 0.989 | 0.989 |

answer_correctness changed on 7 items, none of them single-company: cross-bank X-04 0.0 → 1.0 (A gave a false
"not found"), X-10 0.1 → 0.3, X-06 DE 1.0 → 0.4; unanswerable U-03 1.0 → 0.7, U-05 EN 1.0 → 0.8, U-05 DE 0.8 → 1.0,
U-06 0.9 → 1.0. **On all 44 single-company items A and E score the same correctness (0.995).** So E's better retrieval
does not show up as better answers on this golden set: A already answered these correctly, often from a neighbouring
chunk or the 10 chunks together. Relevancy and precision differences are within judge noise (task 12: ±0.02 on
relevancy).

## Cost (measured)

| | Claude input tokens / answer (mean) | Claude $ / answer | Gemini $ / judged item |
|---|---|---|---|
| A (task-12 answers, same 55 items) | 10,191 | 0.024 | ~0.05 (task 12) |
| E | 16,971 | 0.038 | ~0.063 |

Claude Sonnet 5.5 at $2 / $10 per 1M input / output tokens; output ~350–370 tokens per answer for both.

Task-13 spend in total: **$5.52** of the $14.50 cap (`eval/runs/task13_cost.json`: Claude $2.07 for 55 answers,
Gemini $3.45 for the judge calls). Stage 1 cost nothing but CPU time: about 3 h to embed D+E with bge-m3 and 4 h
for F with Qwen3 on 4 CPU cores.

## Decision (D15, project owner, 2026-12-17)

**Keep today's pipeline A (~400-token chunks).** The owner optimises for answer correctness and evidence quality, not
retrieval scores alone: ~800-token chunks found more evidence pages but gave the same answer correctness on the
judged single-company items (0.995 both), at higher cost and latency. The 800-token results stay on record here.

## What this means

- **Reranker: keep** (C is clearly worse at hit@5 and hit@10).
- **BM25 in the hybrid: no measurable gain on top of the reranker** (B vs A: net +2 for dense only, hit@5 −4).
  Kept for now: it is cheap, it helped on table labels in tasks 7–8, and the difference is within noise.
- **Embedding model: bge-m3 stays** (F ties it; bge-m3 is cheaper and gives sparse vectors).
- **Chunk size: ~800 tokens retrieves clearly better** (hit@10 0.94 vs 0.86, single-company 0.99 vs 0.90) **but has
  not yet produced better answers** on the judged single-company items, and costs ~1.6x per answer and 2x reranker
  time. ~200 tokens is level with 400 at half the LLM input.

## Weak points

- Stage 1 is page-level: a chunk from the right page counts even if the fact sits elsewhere on the page. Bigger
  chunks benefit from this more.
- One judged finalist, 55 items, one judge run; the golden set is easy for A on single-company questions
  (correctness ~0.98), which leaves little room to show an answer-level gain.
- Latency is CPU-only; the reranker dominates and would shrink on a GPU, which could change the cost side of E.
- Not tested: a generic JSON-quote answerer for other LLMs (D12; needs another LLM chosen by the owner), bge-m3
  sparse / three-list hybrid, RRF k (tasks 7–8 showed little), rerank depth below 50 for E.
