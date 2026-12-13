# FinSight AI

**Financial Document Intelligence & Research Assistant**

FinSight AI answers questions about company annual reports. It cites the document and page for each answer, and it measures how reliable those answers are. It combines hybrid retrieval (dense + BM25), reranking, an evaluation suite, and a small agentic layer that rewrites weak queries, uses a calculator for numbers, and checks its own answers before returning them.

> **Status:** early development. Sections marked *planned* describe the target design. They are not implemented yet.

## How a question is answered *(planned)*

```
question
  → hybrid retrieval (vector search + BM25, merged with Reciprocal Rank Fusion)
  → reranker
  → retrieval check ── weak? → rewrite query → retrieve again
  → LLM answer from retrieved passages only, with citations (document, page)
  → self-verification ── unsupported? → re-retrieve, or answer "not enough information"
  → answer + sources + confidence
```

## Roadmap

| Phase | Scope | Status |
| ----- | ----- | ------ |
| 1. Setup | Repo, environment, document selection, first questions | In progress |
| 2. Documents | PDF text extraction, chunking with page metadata | In progress (extraction done) |
| 3. Retrieval | Embeddings + vector DB, BM25, hybrid search | Planned |
| 4. Generation | RAG answers with citations, reranker | Planned |
| 5. Evaluation | Golden question set, RAGAS/DeepEval metrics, configuration comparisons | Planned |
| 6. Agentic layer | LangGraph workflow, query rewriting, calculator tool, self-verification | Planned |
| 7. Application | FastAPI backend, Streamlit UI, Docker | Planned |
| 8. Finalization | Tests, architecture diagram, results write-up, demo | Planned |

## Project structure

```
finsight-ai/
├── data/
│   ├── raw/          # downloaded PDFs
│   ├── processed/    # extracted text and chunks
│   ├── reports.json  # report URLs and SHA-256 checksums
│   └── sources.md    # list of reports and where to download them
├── docs/
│   ├── decisions.md  # design decisions and their reasons
│   └── extraction.md # extraction output format and known weaknesses
├── eval/
│   └── questions.md  # initial benchmark questions
├── scripts/
│   ├── download_reports.py  # downloads and verifies the reports
│   ├── extract_text.py      # PDF → per-page text with block/line bounding boxes
│   └── preview_boxes.py     # renders a page with the extracted boxes, for checking
├── src/finsight/     # application code (extract.py: text extraction)
├── tests/
├── pyproject.toml
└── requirements.txt
```

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/H76Rezaei/finsight-ai.git
cd finsight-ai
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

Then download the annual reports (8 PDFs, about 128 MB) into `data/raw/`:

```bash
python scripts/download_reports.py
```

The reports are listed in `data/sources.md`.

Extract the text (about 45 seconds for all eight reports):

```bash
python scripts/extract_text.py
```

This writes one JSON line per PDF page to `data/processed/pages/`, with each text block and line and its bounding box,
plus a readable `.txt` per report in `data/processed/text/`. The format and the problems found (tables, footnote
markers, repeated headers, hyphenation) are in [`docs/extraction.md`](docs/extraction.md).

### Tables (Docling)

Table structure comes from Docling (decision D1). It runs page by page, resumably, and takes about 8 hours on a
4-core CPU for all eight reports, so it is a separate step. Docling is not in `requirements.txt`; install it first
(`pip install docling`, ~1.7 GB with models):

```bash
python scripts/extract_tables.py          # writes data/processed/tables/<report>.jsonl
python scripts/validate_tables.py         # coverage, duplicates, cell boxes vs PDF text (~25 s)
```

The output is not in git. If you have the output of an earlier run as a zip (top folder `tables/`), unzip it into
`data/processed/` so that `data/processed/tables/<report>.jsonl` exists, and run the validation.

Then build paragraphs and chunks. With the tables present, `build_chunks.py` also writes the chunk sets with table
chunks (decision D10):

```bash
python scripts/build_paragraphs.py
python scripts/build_chunks.py
```

## Evaluation results

Not available yet. This section will hold the metrics table (faithfulness, answer relevancy, context precision and recall) and the configuration comparisons.
