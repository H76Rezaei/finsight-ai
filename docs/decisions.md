# Design decisions

Decisions made by the project owner, with the reason. "Planned" means agreed but not implemented yet.

## D1. Tables: PyMuPDF for ordinary text, Docling for tables (in evaluation)

PyMuPDF loses table structure (`docs/extraction.md`, weak spot 1). In a comparison on four report tables, Docling was
the only tool that kept column headers, empty cells, negatives and footnote columns correct; pdfplumber and PyMuPDF's
own table finder failed some checks. Docling is slow (estimated ~8 h for all 4,267 pages on a 4-core CPU), so it runs
once as a resumable batch job. It runs on all pages, not only detected table pages: completeness over ~2 h saved.

Status: full run done on 2026-12-13 (3,178 tables on 2,203 of 4,267 pages, 0 errors), validated in
`experiments/docling_run/RESULTS.md`. How the tables enter the chunks: D10. The run's output is not in git (like the
PDFs); see "Tables" in the README.

## D2. Footnote markers glued to words (planned, task 5, only if needed)

Example: `Common Equity Tier 1 ratio2 (%)`. Leave the extracted text unchanged at first. In task 5, test whether
retrieval misses such passages (e.g. a search for "CET1 ratio"). Only if it does: detect markers from span font size
and vertical position, and keep them as `ratio[2]` rather than deleting them; then compare retrieval before and after.
Rules based on word endings are ruled out: they would damage terms like `CET1` and `Tier 1`.

## D3. Repeated text on many pages: remove navigation, keep section names (planned, task 5)

Find blocks that repeat on more than 30% of a report's pages. Treat them in two ways:

| Repeated text | Example | Treatment |
|---|---|---|
| Navigation | ING `Contents / ING at a glance / ...`, CBK `To our Shareholders / ... / Risk Report` | Removed from searchable text |
| Section heading in the running header | DB `Consolidated Statement of Cash Flows` | Kept as section metadata of the page/chunk |

Page number and document stay on every chunk, so citations are unaffected. Keep the cleanup conservative.
Test: run the benchmark questions before and after the cleanup and compare retrieval, especially for questions about
risk, strategy and the financial statements.

**Implemented (task 5, `src/finsight/paragraphs.py`), with two changes found while measuring:**

- **Edges only.** Repeated blocks are compared with every number replaced by `#`, so page numbers match. That made
  number-only blocks in the body of the page match too: the first version would have removed 188 real blocks from
  DB 2024 (e.g. chart years `2024` on p.52), 68 from DB 2023 and 61 from DZ. So a repeated block is removed only if it
  also lies entirely in the top or bottom 10% of the page. After the change: 0 blocks removed from the body of any page.
- **Section names need their own rule.** DB and DZ running headers change per section, so no single header repeats on
  30% of pages. A block starting in the top 10% that contains "Annual Report" (any case) is the running header: it is
  removed from the text and its other lines become the paragraph's `section`, without lines found in at least 80% of
  headers (the bank's name) and without bare page numbers. ING's breadcrumb line (`> Credit risk`) in the top strip is
  used the same way.
- **Commerzbank chapter menus.** Besides the side menu, Commerzbank prints a contents list of the current chapter at
  the top (`302 Basis of the Commerzbank Group / 309 Economic report / ...`). It changes per chapter, so it stays under
  30% (the largest is on 26% of pages). A top-strip block in which every line is a page number plus a title is removed
  as navigation.

Result on all 8 reports: 10,178 blocks left out (6,212 repeated, 3,589 headers, 377 chapter menus), listed per report in
`data/processed/removed/<report>.tsv` by `scripts/build_paragraphs.py`. The longest removed text is 265 characters
(a two-level DB header). Paragraphs with a section name: DB 94–96%, DZ 98–99%, ING 85–93%, Commerzbank 0% (its header
holds only the page number and report title).

## D4. Hyphens at line ends: join only when the report confirms the word (planned, task 5)

Example: `sustain-` / `ability` (DZ 2024 p.234). When chunking joins lines, a line ending in `letter-` followed by a
line starting in lowercase is joined without the hyphen only if the joined word (`sustainability`) appears elsewhere
in the same report without a hyphen. Otherwise the hyphen stays, so real compounds such as `stronger-than-` /
`expected` (CBK 2024 p.319) are not damaged. The extracted lines and their boxes are not changed, so highlighting
still matches the PDF. PyMuPDF's own de-hyphenation flag was not chosen because it changes text without changing boxes.

## D5. Rebuild paragraphs from line-blocks for Commerzbank (planned, task 5)

In Commerzbank reports every justified line is its own PyMuPDF block (69% one-line blocks; CBK 2024 p.319: one
paragraph = 7 blocks). During chunking, consecutive blocks are merged into one paragraph when their left edges are
about aligned and the vertical gap is normal line spacing; a larger gap or an indented first line starts a new
paragraph. Blocks are taken in extraction order (which keeps the two columns apart, see `docs/extraction.md`), not
re-sorted by position across the whole page. No merging across pages at first. Headings, bullet points and table
text must not be pulled into a paragraph. Deutsche Bank, DZ BANK and ING keep their block grouping unless tests show
the same problem.

Validation: CBK 2024 p.319 should give one paragraph instead of seven blocks; also check pages with headings, lists
and tables; then compare chunk quality and retrieval.

**Implemented (task 5, `merge_line_blocks` in `src/finsight/paragraphs.py`).** A one-line block joins the current
paragraph unless it is indented (more than 5 pt right of the paragraph's left edge), the gap above it is larger than one
line height, or its line height differs by more than 1.5 pt (a heading). Blocks with more than one visual line
(two-line headings, table regions) are never merged. Lines at the same height are joined with a space, because in some
justified lines PyMuPDF returns every word as its own line (CBK 2024 p.319, `secondary / effects / resulting`).

Added after review with the project owner: a paragraph that ends without `. ! ? :` at the bottom of a column continues
at the top of the next column if that block is not indented (CBK 2024 p.319: `... We also selectively` /
`expanded our asset management services ...`). This fired 41 times in CBK 2023 and 63 times in CBK 2024; 12 random
cases checked by eye were all correct continuations. A pull quote in the middle of the page is not joined.

CBK 2024 p.319: 97 blocks → 6 text paragraphs plus the pull quote (2 pieces). Paragraphs per report: CBK 2023 8,888
(from 23,427 blocks), CBK 2024 12,414 (from 32,340).

## D6. Vector database: Qdrant (task 6)

Chosen by the project owner on 2026-12-13, over Chroma, FAISS and pgvector. Qdrant stores each chunk vector with its
payload (doc_id, page, section, text), has metadata filters (e.g. only one report), and has dense + sparse vectors
with RRF fusion built in, which task 8 (hybrid search) can use. It runs in-process from a folder now
(`QdrantClient(path=...)`, no server) and as the official Docker image later (task 22) with the same code.
FAISS is a search library without payloads or filters and only pays off at millions of vectors; pgvector would add a
Postgres server we don't otherwise need, and Postgres full-text search is not BM25.

Check: on the 10 benchmark questions in English and German, with and without a report filter (40 queries),
Qdrant's top 10 was identical to exact numpy search (`experiments/vector_search/check_qdrant.py`). The in-process
mode searches exactly; a Qdrant server uses approximate HNSW search, so repeat this check after moving to a server.

## D7. German questions over English reports (task 6)

Requirement from the project owner: the app answers English and German questions; the reports are English. So the
embedding model must be multilingual (a German question and the English passage that answers it must get similar
vectors). English-only models (bge-small/base/large-en) are kept only as a baseline. German versions of the 10
benchmark questions are in `eval/questions_de.json` (approved by the project owner) and use the same evidence pages.

## D8. Embedding model: bge-m3, chunks without overlap (task 6)

Chosen by the project owner on 2026-12-13 after `experiments/vector_search/RESULTS.md`. On the 10 benchmark
questions bge-m3 and Qwen3-Embedding-0.6B are within one question of each other in English and German (corpus
hit@10 EN 0.60 vs 0.50, DE 0.80 vs 0.80); bge-m3 is about 4x cheaper to embed and 2.5x faster per query on CPU, and
can also produce sparse vectors for hybrid search (task 8). English-only bge-small-en fails on German questions.
Overlap (~50 tokens) made no measurable difference with BM25 (task 5) or bge-m3, so the no-overlap chunks (`s400_o0`)
are used. Re-check both choices on the golden set (task 11) and in the configuration comparison (task 13).

## D9. Questions in another language than the reports: LLM rewrites the BM25 query (task 7, built in task 15)

Decided by the project owner on 2026-12-13. BM25 matches words, so a German question over English reports finds
almost nothing (BM25 hit@10 on the 10 German benchmark questions: 0.10 over all reports, 0.20 within the right
report; English: 0.70 / 0.80; `experiments/bm25/RESULTS.md`). The question's language can be anything, and so can the
reports' (e.g. an English question over German reports). So a query-rewriting step in the agent layer (tracker task 15,
LangGraph) will compare the question's language with the language of the reports being searched and, if they differ,
write the BM25 query in the reports' language. The same step can extract bank and year for the report filter. The
vector search keeps the original question (bge-m3 is multilingual, D7/D8). The BM25 component itself stays
language-neutral.

Alternatives measured or considered: a local translation model (Helsinki-NLP/opus-mt-de-en, ~300 MB, ~0.7 s per
question on CPU) raised German BM25 hit@10 to 0.60 / 0.70; it is kept as the baseline the LLM rewrite must beat in
task 15, but not used (it covers only German→English and adds a model to ship). Skipping BM25 for other languages loses
exact table-label matches (e.g. Q6 cash flow). A hand-made glossary breaks on unknown words.
Until task 15, BM25 adds nothing for German questions; task 8 checks that this does not pull hybrid search below
vector search alone.

## D10. Docling tables become their own chunks; plain text kept for now (2026-12-13)

Decided by the project owner. Each Docling table (`finsight.table_chunks`) becomes chunks of whole rows up to ~400
tokens, with a header repeated in every chunk of the table: a title (the PyMuPDF paragraph just above the table,
since Docling gives no caption) and the column names. No "<bank> <year> Annual Report, p.N" line in the text: with
it, bge-m3 ranked almost every table of the asked-for bank and year above the right page (hit@10 0.80 → 0.70);
without it 0.80 → 0.90. Bank, year and page stay in the chunk's metadata. Rows are written as
`label | column: value; column: value`, so each number stands next to its row label and column, which the plain
PyMuPDF text loses (DZ 2024 p.520: "Shareholders of DZ BANK / 2,221 / 2,130" without the years). Chunks are
`kind="table"` and keep the cell boxes for highlighting.

- Plain text on table pages: **kept** ("keep both"), so a Docling mistake (merged rows, mangled multi-level headers,
  `experiments/docling_run/RESULTS.md`) still has the plain-text version as a fallback. A "replace" variant (PyMuPDF
  lines inside table boxes removed) is built too; the two are compared again on the golden set.
- Tables of contents and disclosure indexes get no table chunk (`is_contents`, conservative: 33 tables).
- Tables with more than 6 columns write rows as `label | v1 | v2 | ...` and rely on the header's column line.
  Repeating up to 16 long column names per row had turned single tables into ~50 chunks (DB 2024 p.421) and pushed
  them into unrelated keyword results.
- Alternatives: one chunk per table (cash-flow table ~2,000 tokens, the needed row gets diluted); one chunk per row
  (tens of thousands of chunks without context); Markdown table only (good for the LLM, weak for keyword search).

Chunk set to use: `s400_o0_tables_nolabel` (16,280 chunks). Measured in `experiments/tables_in_chunks/RESULTS.md`:
on the 10 benchmark questions hit@10 over all reports goes from 0.70 to 0.80 (BM25, English) and from 0.80 to 0.90
(bge-m3, English and German).

## D11. Hybrid search: BM25 + bge-m3 dense, fused with RRF (task 8)

Chosen by the project owner on 2026-12-13 after `experiments/hybrid/RESULTS.md`. The retriever runs BM25 and bge-m3
dense search (top 50 each, same report filter), and merges the two lists with Reciprocal Rank Fusion,
`score = Σ 1/(60 + rank)`, so each chunk appears once and chunks found by both rank highest
(`finsight.hybrid.HybridSearcher`). Scores are not combined directly because BM25 and cosine scores are on different
scales.

Measured on the 10 benchmark questions (text + table chunks, D10), English, within the right report: hit@10 1.00 vs
0.90 for dense alone and 0.80 for BM25 alone; recall@10 0.45 vs 0.38 / 0.42. Cost: descriptive answers that dense
puts at rank 1 (Q7 risks, Q8 strategy) move to rank 6–7, hit@5 0.80 → 0.70; the reranker (task 10) is meant to fix
the order. Hybrid adds ~2 ms per query; encoding the question (~50 ms) dominates.

Questions in another language than the reports: BM25 on the untranslated question is noise and lowers results
(German: corpus hit@10 0.90 → 0.80), so the caller switches BM25 off (`use_bm25=False`) until the task-15 rewrite
(D9) gives BM25 a query in the reports' language (`bm25_query=`). With a translated query, hybrid beats dense for
German too (report hit@10 1.00 vs 0.90).

Alternatives measured: bge-m3's own sparse vectors instead of BM25 (Qdrant could fuse dense + sparse by itself; it
returns the same top 10 as our fusion). On text-only chunks it missed the table-label answers BM25 finds (Q4 not in top
50, Q6 rank 20–31); with table chunks it is within one question of BM25 + dense. All three lists together: within
one question as well, with a third index to keep. k = 10 instead of 60 looked better but was picked after seeing the
same 10 questions. Re-test sparse and k on the golden set (task 13).

## D12. Answers: Claude Sonnet 5.5 with built-in search-result citations, behind a provider-neutral interface (task 9)

Chosen by the project owner on 2026-12-14.

- **LLM:** Claude Sonnet 5.5 (`claude-sonnet-5-5`, $2 / $10 per million input / output tokens; with 10 chunks of
  ~400 tokens a question is roughly 5,000 input tokens). Compared on paper with GPT-6.2 Sol, Claude Haiku 5.5, the
  Gemini free tier and a local open model; not measured against them.
- **Citations:** the retrieved chunks go to the Messages API as `search_result` blocks with citations enabled. Each
  chunk is split into units (a sentence of running text, one row of a table chunk), and the reply says which chunk
  and which units support each part of the answer, with the cited text copied from our input. So a citation can only
  point to text that is really in a retrieved chunk, and it points to a sentence or table row (for highlighting
  later), not only to a 400-token chunk. Our code numbers the cited chunks `[1]`, `[2]`, ... and maps each to bank,
  year, PDF page and `chunk_id` (`finsight.generate`).
- **Not found:** the prompt says to start with `NOT FOUND` when the passages do not contain the answer, and not to
  guess. An answer with no citation at all also counts as not found (unsupported).
- **No lock-in:** the pipeline, evaluation and later API/UI use only our own `Answer` / `Citation` types and the
  `Answerer` interface (`answer(question, hits) -> Answer`); `ClaudeCitationsAnswerer` is the only Claude-specific
  part, selected by name with `make_answerer`. Planned for task 13: a generic answerer for other LLMs (JSON with
  claims and quotes, quotes checked against the chunks), compared with this one on the golden set.
- Alternatives: the model types `[n]` markers itself (works with any LLM, but nothing shows whether the cited chunk
  really holds the fact); JSON claims with quotes (any LLM, quotes may be reworded, needs fuzzy matching).

Status: first real run on 2026-12-14 (`experiments/generation/RESULTS.md`): 98/98 citations quote text from the
cited PDF page; no wrong numbers; 6 of 7 incomplete answers were retrieval misses. Measured input is ~8,000-11,000
tokens per question (about $0.02-0.03), not the ~5,000 estimated above.

## D13. Reranker: bge-reranker-v2-m3 on the hybrid top 50, with a report label line (task 10)

Chosen by the project owner on 2026-12-15.

- **Pipeline:** hybrid search (D11) returns 50 candidates; `BAAI/bge-reranker-v2-m3` (cross-encoder, Apache-2.0,
  multilingual) scores each (question, chunk) pair; the best `k` (default 10) go to the answer step
  (`finsight.rerank`, `RagPipeline.retrieve`). `scripts/ask.py --no-rerank` keeps the old hybrid order.
- **Label line:** the reranker reads `"<Bank> annual report <year>, PDF page <n>, section: <section>"` above each
  chunk. Chunk texts don't name their bank (D10), so without it the reranker can't tell banks apart when all reports
  are searched. Stored chunks, indexes and citations are unchanged.
- **Measured** (`experiments/rerank/RESULTS.md`, 10 EN + 10 DE questions): right page in top 5, report scope, EN
  7/10 -> 10/10, DE 9/10 -> 10/10; Q7/Q8 rank 6/7 -> 1/2; DE Q3 rank 25 -> 3. ~7.5 s per question on the sandbox
  CPU (0.15 s per pair, bfloat16).
- **Alternatives:** Qwen3-Reranker-0.6B (same quality within one question, ~5x slower, DE Q3 rank 7); depth 30
  (~3 s faster, misses DE Q3 in the top 5 when all reports are searched); jina-reranker-v2 (non-commercial
  license); Claude as reranker (cost per question above the answer itself); English-only cross-encoders (no German).
- **Caveat:** chosen on the same 10 questions it was measured on; re-check on the golden set (task 11/13). Answer
  quality after reranking not yet measured.

## D14. Evaluation: DeepEval with an outside judge (Gemini) and five scores (task 12)

Chosen by the project owner on 2026-12-16.

- **Framework:** DeepEval (`finsight.judge`, `scripts/evaluate.py`). Alternative: RAGAS (similar metrics; DeepEval
  chosen by the owner).
- **Judge = Gemini**, not Claude: the answers come from Claude Sonnet 5.5 (D12), and a model tends to grade its own
  answers kindly (self-preference). GPT was the other outside option (needs api.openai.com allowed); Gemini's host
  was already allowed. The judge is a one-line spec (`--judge gemini:<model>`), so a second judge can re-score the
  same saved answers later. Key: env var `FINSIGHT_GEMINI_API_KEY`.
- **Scores (0-1 each), per question and language:** faithfulness (answer claims backed by the 10 chunks), answer
  relevancy (answer statements on-topic), contextual precision (useful chunks ranked first), contextual recall
  (reference-answer facts present in the chunks), and **answer correctness** (custom GEval with fixed steps: same
  facts as the reference answer, rounding and German number formats accepted, wrong year/bank = wrong; for
  unanswerable questions "not in the reports" + closest info is correct). The first four never compare the answer
  with the reference, so correctness was added at the owner's request. The task-11 rule scores (key_fact_score,
  evidence_hit) are saved next to them.
- **Per run:** `eval/runs/<run>/` holds answers.jsonl (answer, citations, chunks), scores.jsonl (scores + the judge's
  reasons), settings.json and summary.json (means overall / per type / per language). Answering and judging are
  separate, resumable stages.
- **Judge model = Gemini 3.8 Flash on paid billing** (owner, 2026-12-16). Gemini 3.1 Pro was the first choice, but the free
  tier allows no Pro calls and the free Flash tier was overloaded. **Cost cap $15** per run folder, enforced in code
  (`--budget`, ledger in `judge_cost.json`). First run cost $7.50 including the noise re-runs.
- **Measured in the first run** (`experiments/evaluation/RESULTS.md`): judge noise is zero for correctness, faithfulness
  and recall on 20 items x 3 runs; a hand check against the PDFs agreed with 15 of 15 correctness scores. key_fact_score misses rounded
  answers, so answer_correctness is the main correctness number.
- **Priority (owner):** the app serves one company's employees asking about their own reports, so single-company
  questions are the headline; cross-bank questions are low priority.
- **Answer relevancy dropped (owner, 2026-12-21):** it largely repeats answer correctness (an off-topic answer is an
  incorrect one), was the noisiest score (±0.02 between identical runs), and lowered the score of answers that added
  prior-year or closest-available figures the owner wants. From task 15 on, runs compute four scores (faithfulness,
  contextual precision, contextual recall, answer correctness), which also saves judge cost. Relevancy numbers in
  earlier RESULTS files stay as historical records.

## D15. Pipeline configuration after the task-13 comparison: keep ~400-token chunks, reranker, bge-m3, hybrid (task 13)

Chosen by the project owner on 2026-12-17. Measurements: `experiments/configs/RESULTS.md`.

- **Principle (owner):** optimise for answer correctness and evidence quality, not retrieval scores in isolation. A
  retrieval improvement counts only if it gives better answers or more reliable evidence.
- **Chunk size stays ~400 tokens.** ~800-token chunks retrieved clearly better (hit@10 0.94 vs 0.86; single-company
  0.99 vs 0.90; 8 items gained, none lost), but on the 55 judged items answer correctness was the same on the 44
  single-company questions (0.995 both; 0.96 vs 0.95 overall, the difference from cross-bank/unanswerable items), at ~1.6x the Claude cost per
  answer ($0.038 vs $0.024) and 2x the reranker time on CPU (22.5 s vs 11 s). The 800-token results are kept on record.
  ~200-token chunks were level with 400 (hit@10 0.85).
- **Reranker stays** (off: hit@10 0.81, hit@5 0.69 vs 0.86 / 0.77).
- **bge-m3 stays** (Qwen3-Embedding-0.6B tied it, hit@10 0.87; bge-m3 is cheaper and has sparse vectors).
- **BM25 stays in the hybrid for now**: dense-only + reranker was within noise of hybrid (hit@10 0.88 vs 0.86, hit@5
  0.73 vs 0.77).

## D16. The pipeline runs as a LangGraph graph, a straight line with no retry loop (task 14)

Decided with the project owner on 2026-12-17; built 2026-12-21. Code: `src/finsight/graph.py`. Check:
`experiments/langgraph/RESULTS.md`.

- **Graph:** `START -> retrieve -> generate -> END`. `retrieve` is the existing hybrid search + reranker
  (`RagPipeline.retrieve`, D11/D13), `generate` the existing answerer with citations (D12). `RagPipeline.answer`,
  `scripts/ask.py` and `scripts/evaluate.py` now run through the graph. Nothing about the answers changes.
- **State** holds only what is known about one question: `question`, `doc_ids`, `use_bm25`, `hits`, `answer`. The
  loaded indexes, reranker and answerer are passed as LangGraph runtime context, not state.
- **No "grade, rewrite, search again" loop** (owner): extra LLM calls cannot fix an answer that is not in the reports
  or a weak retriever. Every question is searched once and answered once.
- **Task 15 adds one step in front** (`prepare_query`, D9): rewrite or translate the question into the reports'
  language before the first search, and work out the bank and the report year. The year is the *data* year: a
  question about 2022 must search the FY2023 report (prior-year column); filtering on report year 2022 finds no report.
- **"I didn't find that" is a good answer** when the reports do not have the data (owner, 2026-12-17); the closest
  available figure is a bonus, no longer required. Today's prompt already behaves this way. The D14 judge rubric
  (answer correctness, `src/finsight/judge.py`) was changed on 2026-12-21 to match: a clear "not found" is fully correct.
  Judged runs before that date gave extra credit for closest info, so unanswerable scores are not strictly comparable.
- **Errors are not caught** in the graph: a failed search or API call raises instead of becoming a "not found" answer.
- **Recursion limit 10 per run** (LangGraph's default in 1.3 is 10,007 steps), so a future loop bug stops early.

## D18. HTTP API: status label instead of a confidence number; failures are never "not found" (task 20)

Status label chosen by the project owner on 2026-12-22; the rest is the design built with it. Code: `src/finsight/api.py`,
started with `scripts/serve.py`.

- **`POST /ask`** takes only `{"question": ...}`. The bank is a setting (`FINSIGHT_BANK`); every question searches all of
  that bank's reports. A request that names a bank or report is rejected.
- **Confidence = `status`:** `answered` (at least one citation), `not_found` (the model says the reports don't contain
  it), `unsupported` (text without any citation). No percentage or score, because none has been measured to predict
  correct answers. Limit: `answered` does not mean correct or complete.
- **A failed service is an error, not an answer:** 422 bad question, 502 LLM call failed or refused, 500 search or our
  own code, including a search that returns no passages (a bank's own reports always give some, so the index is wrong).
  Error details go to the log only.
- **Loaded once, one question at a time:** indexes and models load at startup; a lock queues questions, because the models
  use all CPU cores and the in-process Qdrant folder allows one process. Not suitable for many simultaneous users.
- **No login or rate limit.** The server listens on this computer only by default (127.0.0.1).
