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
| 2. Documents | PDF text extraction, chunking with page metadata | Planned |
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
│   ├── raw/          # downloaded PDFs (not committed)
│   ├── processed/    # extracted text and chunks (not committed)
│   └── sources.md    # list of reports and where to download them
├── src/finsight/     # application code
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

Then download the reports listed in `data/sources.md` into `data/raw/`.

## Evaluation results

Not available yet. This section will hold the metrics table (faithfulness, answer relevancy, context precision and recall) and the configuration comparisons.
