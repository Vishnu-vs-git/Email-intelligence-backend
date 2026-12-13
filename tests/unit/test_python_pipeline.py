import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DOC_PROC_DIR = BACKEND_ROOT / "src" / "python" / "document-processing"
TABLES_DIR = DOC_PROC_DIR / "tables"

for p in (str(DOC_PROC_DIR), str(TABLES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from extraction.pdf_inspector import inspect_document  # noqa: E402
from financial_table_pipeline import run_financial_table_pipeline  # noqa: E402
from reconstruction.document_reconstructor import process_pdf_document  # noqa: E402
from reconstruction.semantic_chunker import chunk_reconstructed_document  # noqa: E402


PDF_PATH = BACKEND_ROOT / "storage" / "approved" / "documents" / "acbac581-0f95-4f90-88ec-5264e4b9132b.pdf"
PAGE_143_IMG = BACKEND_ROOT / "pdf_inspection_output" / "page_143_300dpi.png"
PAGE_144_IMG = BACKEND_ROOT / "pdf_inspection_output" / "page_144_300dpi.png"


class TestPythonDocumentPipeline(unittest.TestCase):
    def test_01_pdf_page_inspection(self):
        self.assertTrue(PDF_PATH.is_file(), f"Missing PDF: {PDF_PATH}")
        report = inspect_document(PDF_PATH, pages=[5, 50, 143])
        self.assertEqual(report["total_pages"], 254)
        self.assertEqual(report["inspected_pages"], 3)
        p5, p50, p143 = report["pages"]
        self.assertEqual(p5["page_number"], 5)
        self.assertEqual(p5["image_count"], 1)
        self.assertEqual(p50["page_number"], 50)
        self.assertTrue(p50["requires_ocr"])
        self.assertEqual(p143["image_count"], 0)

    def test_02_financial_table_and_ocr_recovery_regressions(self):
        res143 = run_financial_table_pipeline(PAGE_143_IMG)
        self.assertEqual(res143.summary["logical_rows"], 18)
        self.assertEqual(res143.summary["financial_columns"], 4)
        self.assertEqual(res143.summary["financial_values"], 72)
        self.assertEqual(res143.summary["total_note_associations"], 10)

        res144 = run_financial_table_pipeline(PAGE_144_IMG)
        self.assertEqual(res144.summary["logical_rows"], 33)
        self.assertEqual(res144.summary["financial_columns"], 6)
        self.assertEqual(res144.summary["recovered_cells"], 29)
        self.assertEqual(res144.summary["recovered_descriptions"], 1)
        self.assertEqual(res144.summary["unrecovered_cells"], 3)
        self.assertGreaterEqual(res144.summary["low_confidence_notes"], 1)

    def test_03_classification_narrative_image_chart_reconstruction_and_chunking(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            res = process_pdf_document(
                PDF_PATH,
                output_dir=tmpdir,
                document_id="00000000-0000-0000-0000-000000000001",
                pages=[50, 144],
            )
            self.assertEqual(res["document_metadata"]["processed_pages"], 2)
            self.assertEqual(res["document_metadata"]["failed_pages"], 0)

            p50, p144 = res["pages"]
            self.assertIn("CHART", p50["classification"]["labels"])
            self.assertIn("IMAGE", p50["classification"]["labels"])
            self.assertIn("MIXED", p50["classification"]["labels"])
            self.assertEqual(len(p50["charts"]), 1)
            self.assertTrue(Path(p50["charts"][0]["image_path"]).is_file())
            self.assertTrue(p50["charts"][0]["needs_review"])
            self.assertGreaterEqual(len(p50["narrative"]["paragraphs"]), 1)

            self.assertIn("FINANCIAL_TABLE", p144["classification"]["labels"])
            self.assertEqual(len(p144["tables"]), 1)
            self.assertEqual(len(p144["tables"][0]["rows"]), 33)

            chunks = chunk_reconstructed_document(res)
            table_chunks = [c for c in chunks if c["content_type"] == "FINANCIAL_TABLE"]
            chart_chunks = [c for c in chunks if c["content_type"] == "CHART"]
            nar_chunks = [c for c in chunks if c["content_type"] == "NARRATIVE"]

            self.assertGreaterEqual(len(table_chunks), 2)
            covered_rows = []
            for tc in table_chunks:
                self.assertIn("Headers:", tc["content"])
                self.assertIn("Financial Table", tc["content"])
                self.assertLessEqual(len(tc["content"]), 4200)
                start_r, end_r = tc["metadata"]["row_range"]
                covered_rows.extend(range(start_r, end_r + 1))
            self.assertEqual(covered_rows, list(range(1, 34)))
            self.assertEqual(len(chart_chunks), 1)
            self.assertIn("Figure 3", chart_chunks[0]["content"])
            self.assertGreaterEqual(len(nar_chunks), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
