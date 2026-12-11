"""Run Docling on a stratified random sample of pages and record whether it finds tables, and how long each page takes.

Buckets by detector score (number-like lines): 0-3, 4-11, 12+. Output: out/sample.jsonl
"""

import json
import random
import sys
import time
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from detect import score_corpus  # noqa: E402

PER_BUCKET = int(sys.argv[1]) if len(sys.argv) > 1 else 25
BUCKETS = {"0-3": (0, 3), "4-11": (4, 11), "12+": (12, 10**6)}

scores = score_corpus()
rng = random.Random(42)
sample = []
for name, (lo, hi) in BUCKETS.items():
    keys = sorted(k for k, v in scores.items() if lo <= v <= hi)
    sample += [(name, k) for k in rng.sample(keys, min(PER_BUCKET, len(keys)))]

options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
options.table_structure_options.mode = TableFormerMode.ACCURATE
converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})

out = HERE / "out" / "sample.jsonl"
out.parent.mkdir(exist_ok=True)
with out.open("w") as f:
    for bucket, (doc_id, page) in sample:
        start = time.perf_counter()
        res = converter.convert(ROOT / "data/raw" / f"{doc_id}.pdf", page_range=(page, page))
        secs = time.perf_counter() - start
        tables = res.document.tables
        rec = {"bucket": bucket, "doc_id": doc_id, "page": page, "score": scores[(doc_id, page)],
               "tables": len(tables), "cells": sum(len(t.data.table_cells) for t in tables), "secs": round(secs, 2)}
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(rec, flush=True)
