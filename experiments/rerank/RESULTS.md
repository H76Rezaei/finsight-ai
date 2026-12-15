# Task 10: reranker on top of hybrid search

Script: `experiments/rerank/compare.py` (run 2026-12-15, sandbox CPU, 4 cores, bfloat16).
Candidates: current retriever (D11), BM25 + bge-m3 dense, RRF k=60, top 50, chunks `s400_o0_tables_nolabel`.
German questions: dense only (BM25 off for other-language questions until task 15).
Relevance: page level, `eval/evidence_pages.json`. 10 English + 10 German questions. Full tables: run
`python experiments/rerank/compare.py --report` (reads cached scores in `out/`).

Rerankers (both Apache-2.0, multilingual):
- `BAAI/bge-reranker-v2-m3`: cross-encoder, one score per (question, chunk).
- `Qwen/Qwen3-Reranker-0.6B`: small LLM judge, score = P("yes"), with a task instruction.

Chunk text fed to the reranker:
- plain: chunk text as indexed (no bank or year in it).
- header: `"<Bank> annual report <year>, PDF page <n>, section: <section>"` line + chunk text.

Depth dN = rerank only the top N hybrid candidates.

## Speed (median, per (question, chunk) pair)

| Model | s/pair | 30 candidates | 50 candidates |
|---|---|---|---|
| bge-reranker-v2-m3 | 0.15 | ~4.5 s | ~7.5 s |
| Qwen3-Reranker-0.6B | 0.80 | ~24 s | ~40 s |

## Main results, depth 50

hit@5 = right page among the first 5 chunks (what the answer step mostly relies on).

| Questions, scope | Config | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 |
|---|---|---|---|---|---|---|
| EN, report | hybrid (no rerank) | 0.50 | 0.70 | 0.70 | 1.00 | 0.45 |
| EN, report | bge plain | 0.70 | 0.90 | 1.00 | 1.00 | 0.56 |
| EN, report | bge header | 0.70 | 1.00 | 1.00 | 1.00 | 0.55 |
| EN, report | qwen3 plain | 0.70 | 0.90 | 1.00 | 1.00 | 0.59 |
| EN, report | qwen3 header | 0.70 | 1.00 | 1.00 | 1.00 | 0.58 |
| EN, corpus | hybrid (no rerank) | 0.30 | 0.70 | 0.80 | 1.00 | 0.36 |
| EN, corpus | bge plain | 0.50 | 0.90 | 1.00 | 1.00 | 0.46 |
| EN, corpus | bge header | 0.70 | 1.00 | 1.00 | 1.00 | 0.48 |
| EN, corpus | qwen3 plain | 0.40 | 0.80 | 1.00 | 1.00 | 0.47 |
| EN, corpus | qwen3 header | 0.70 | 1.00 | 1.00 | 1.00 | 0.50 |
| DE, report | hybrid (no rerank) | 0.40 | 0.80 | 0.90 | 0.90 | 0.38 |
| DE, report | bge plain | 0.60 | 1.00 | 1.00 | 1.00 | 0.52 |
| DE, report | bge header | 0.60 | 1.00 | 1.00 | 1.00 | 0.54 |
| DE, report | qwen3 plain | 0.70 | 0.90 | 0.90 | 0.90 | 0.48 |
| DE, report | qwen3 header | 0.80 | 0.90 | 0.90 | 1.00 | 0.55 |
| DE, corpus | hybrid (no rerank) | 0.20 | 0.80 | 0.80 | 0.90 | 0.30 |
| DE, corpus | bge plain | 0.20 | 1.00 | 1.00 | 1.00 | 0.46 |
| DE, corpus | bge header | 0.50 | 1.00 | 1.00 | 1.00 | 0.52 |
| DE, corpus | qwen3 plain | 0.40 | 0.80 | 0.90 | 0.90 | 0.41 |
| DE, corpus | qwen3 header | 0.60 | 0.90 | 1.00 | 1.00 | 0.50 |

First relevant rank, questions that changed most (report scope, depth 50, header):

| Q | EN hybrid | EN bge | EN qwen3 | DE hybrid | DE bge | DE qwen3 |
|---|---|---|---|---|---|---|
| 3 DZ net profit (table p.520) | 6 | 1 | 2 | 25 | 3 | 7 |
| 7 DB listed risks | 6 | 1 | 1 | 2 | 1 | 1 |
| 8 CBK priorities 2025 | 7 | 2 | 1 | 1 | 1 | 1 |
| 9 DB revenues 2022-2024 | 3 | 1 | 1 | 1 | 1 | 1 |

## Findings

- Both rerankers fix the task-8 weakness: EN report hit@5 0.70 -> 1.00; Q7/Q8 move from rank 6/7 to rank 1-2.
- German: bge-reranker brings DE Q3 (DZ table) from rank 25 to 3; with it every German question has its page in
  the top 3 (report scope). Qwen3 ranks it 7 (header) or 11 (plain).
- The header line (bank, year, page, section) helps most when all reports are searched (EN corpus hit@1
  bge 0.50 -> 0.70), as expected: the chunk text alone doesn't say which bank it is from.
- bge vs Qwen3: differences are 1 question either way (Qwen3 better hit@1 on some sets, bge better on DE Q3).
  That is within noise for 10 questions. Qwen3 is ~5x slower on this CPU.
- Depth: d50 is the only depth where bge header reaches hit@5 1.00 in all four sets (d30 misses DE Q3 in corpus
  scope). Cost difference d30 vs d50 is ~3 s.

## Limits

- 10 questions, and the same questions were used to compare the options: treat the choice as provisional; re-check
  on the golden set (task 11).
- Page-level relevance: a chunk from an evidence page counts even if the answer sits in another chunk of that page.
- Only retrieval is measured here, not answer quality after reranking (needs a task 9 re-run).
