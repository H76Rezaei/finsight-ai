# Task 14: the pipeline as a LangGraph graph - does anything change?

Run 2026-12-21, branch `task-14-langgraph`, LangGraph 1.3.5. Retrieval only, no LLM calls ($0).
Script: `check_same_chunks.py`; per-question output: `out/compare.jsonl`. Decision: D16.

## What was checked

The graph is `START -> retrieve -> generate -> END`, wrapping the existing search + reranker and answerer. If the
move is correct, the answer step receives exactly the same 10 chunks as before, so answers cannot change.

For the 100 golden-set questions with a saved task-13 baseline (configuration A = today's settings, run on
2026-12-16 through the old code), the graph was run with a recording stand-in for the answerer (it keeps the chunks it
is given and calls no model) and its 10 chunk ids were compared with the baseline.

## Results

| | Questions |
| --- | --- |
| Same 10 chunks, same order | 90 of 100 |
| Same 10 chunks, different order | 5 |
| One chunk different | 5 |
| Evidence page in top 10 (hit@10), baseline vs graph | 86 vs 86 |

For all 10 differing questions, calling the old code path directly (`RagPipeline.retrieve`, no graph) in the same
session gave exactly the graph's result. So the differences do not come from LangGraph; they come from the rebuilt
indexes and newer libraries in this session (the task-13 run computed dense scores with numpy, this run uses Qdrant;
small score differences swap near-ties). None of them changed whether an evidence page was found.

Unit tests (`tests/test_graph.py`, fakes, no models) check the graph shape, that inputs reach search and chunks reach
the answerer, that the graph result equals the old direct calls (with the reranker), that the bank/year filter still
works, and that a search failure raises instead of producing an answer.

## Found on the way

- **PyMuPDF 2.x extracts some text differently.** With pymupdf 2.3, 1,935 of 16,265 chunks had different text, so
  their cached vectors no longer matched. With 1.28 all chunks matched the cache. requirements.txt now pins
  `pymupdf>=1.24,<2`.
- Speed: ~9.6 s per question for retrieve + rerank on this 4-core CPU (961 s for 100), as before; the graph adds no
  measurable time.

## Not checked

- No Claude answers were generated. The answer step gets the same input as before, so answers are expected to be the
  same up to the model's own run-to-run variation; this was not measured.
