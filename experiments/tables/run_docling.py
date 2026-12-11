"""Run Docling (layout model + TableFormer) on the test pages and save its tables.

Only the test page is converted (page_range), OCR is off because the PDFs have a text layer.
Output: experiments/tables/out/docling_<case>.md
"""

import sys
import time
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from cases import CASES  # noqa: E402

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
options.table_structure_options.mode = TableFormerMode.ACCURATE
options.table_structure_options.do_cell_matching = True  # use the PDF's own text in the cells
converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})

for case in CASES:
    start = time.perf_counter()
    result = converter.convert(ROOT / "data/raw" / case["file"], page_range=(case["page"], case["page"]))
    tables = result.document.tables
    secs = time.perf_counter() - start
    text = f"# {case['id']} p.{case['page']} docling: {len(tables)} table(s), {secs:.1f}s\n\n"
    text += "\n\n".join(t.export_to_markdown(doc=result.document) for t in tables)
    (OUT / f"docling_{case['id']}.md").write_text(text + "\n", encoding="utf-8")
    print(case["id"], len(tables), f"{secs:.1f}s")
