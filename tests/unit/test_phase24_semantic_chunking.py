import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DOC_PROC_DIR = BACKEND_ROOT / "src" / "python" / "document-processing"

if str(DOC_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(DOC_PROC_DIR))

from main import run_document_pipeline  # noqa: E402
from reconstruction.semantic_chunker import (  # noqa: E402
    DEFAULT_MAX_TABLE_CHARS,
    DEFAULT_MAX_TABLE_ROWS_PER_CHUNK,
    chunk_reconstructed_document,
    split_sentences_deterministic,
    validate_chunks,
)

PDF_PATH = (
    BACKEND_ROOT
    / "storage"
    / "approved"
    / "documents"
    / "acbac581-0f95-4f90-88ec-5264e4b9132b.pdf"
)


class TestPhase24SemanticChunking(unittest.TestCase):
    def test_infographic_kpis_create_visual_evidence_chunks(self):
        result = {
            "document_metadata": {"document_id": "visual-fixture", "file_name": "fixture.pdf"},
            "pages": [{
                "page_number": 7,
                "printed_page_number": "7",
                "status": "COMPLETED",
                "narrative": {"blocks": [], "extraction_method": "pymupdf", "average_confidence": 100},
                "classification": {"evidence": {"infographic": {"kpis": [{
                    "metric_label": "GDP growth", "value": "1.3%", "unit": "percent",
                    "reporting_period": "2024-25", "page_number": 7,
                    "bbox": [100, 200, 400, 280], "ocr_confidence": 92,
                    "extraction_method": "tesseract_psm11",
                }]}}},
                "tables": [], "charts": [], "images": [],
            }],
        }
        chunks = chunk_reconstructed_document(result)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["content_type"], "INFOGRAPHIC")
        self.assertIn("GDP growth", chunks[0]["content"])
        self.assertIn("1.3%", chunks[0]["content"])
        self.assertIn("2024-25", chunks[0]["content"])
        self.assertEqual(chunks[0]["source_coordinates"]["bbox"], [100, 200, 400, 280])
        self.assertEqual(chunks[0]["extraction_method"], "tesseract_psm11")

    def test_01_sentence_splitter_protects_abbreviations_decimals_and_parens(self):
        prose = (
            "Dr. Smith reviewed Fig. 12.2 (see U.K. Gov. Note 4.5? "
            "Yes, approx. £1,250.50m total.) in Jan. 2025. "
            "Revenue rose e.g. 4.2% to £19.8m! "
            "Did operating costs decrease in Q4?"
        )
        sentences = split_sentences_deterministic(prose)
        self.assertEqual(len(sentences), 3)
        self.assertIn("Dr. Smith reviewed Fig. 12.2", sentences[0])
        self.assertIn("approx. £1,250.50m total.) in Jan. 2025.", sentences[0])
        self.assertEqual(sentences[1], "Revenue rose e.g. 4.2% to £19.8m!")
        self.assertEqual(sentences[2], "Did operating costs decrease in Q4?")

    def test_02_narrative_chunking_offsets_coalescing_and_section_page_boundaries(self):
        long_p1 = (
            " ".join(
                f"Sentence {i} reports audited financial performance metric 12.{i} across H.M. Treasury operations."
                for i in range(1, 20)
            )
        )
        blocks_p1 = [
            {"role": "heading", "text": "1. Financial Overview", "bbox": [40, 50, 400, 80]},
            {"role": "paragraph", "text": long_p1, "bbox": [40, 100, 900, 320], "confidence": 99.0},
            {"role": "paragraph", "text": "Short note A.", "bbox": [40, 340, 300, 370], "confidence": 98.0},
            {"role": "paragraph", "text": "Short note B.", "bbox": [40, 380, 300, 410], "confidence": 97.0},
            {"role": "heading", "text": "2. Risk Factors", "bbox": [40, 440, 400, 470]},
            {"role": "paragraph", "text": "Short risk intro on page 1.", "bbox": [40, 480, 450, 510], "confidence": 96.0},
        ]
        blocks_p2 = [
            {"role": "paragraph", "text": "Continuation of risk factors on page 2.", "bbox": [40, 100, 500, 130], "confidence": 99.0},
        ]

        reconstructed = {
            "document_metadata": {
                "document_id": "doc-p24-1",
                "email_id": "email-p24-1",
                "attachment_id": "att-p24-1",
                "file_name": "synthetic.pdf",
            },
            "pages": [
                {
                    "page_number": 1,
                    "printed_page_number": "10",
                    "status": "COMPLETED",
                    "narrative": {"extraction_method": "pymupdf_native", "average_confidence": 98.0, "blocks": blocks_p1, "headings": []},
                    "tables": [],
                    "charts": [],
                    "images": [],
                },
                {
                    "page_number": 2,
                    "printed_page_number": "11",
                    "status": "COMPLETED",
                    "narrative": {"extraction_method": "pymupdf_native", "average_confidence": 99.0, "blocks": blocks_p2, "headings": []},
                    "tables": [],
                    "charts": [],
                    "images": [],
                },
            ],
        }

        chunks = chunk_reconstructed_document(reconstructed, max_narrative_chars=900, min_narrative_chars=160)
        p1_chunks = [c for c in chunks if c["page_number"] == 1]
        p2_chunks = [c for c in chunks if c["page_number"] == 2]

        # Canonical DocumentPage.extractedText reconstruction check
        p1_extracted = "\n\n".join(b["text"].strip() for b in blocks_p1 if b["text"].strip())
        p2_extracted = "\n\n".join(b["text"].strip() for b in blocks_p2 if b["text"].strip())

        self.assertGreaterEqual(len(p1_chunks), 3)
        self.assertEqual(len(p2_chunks), 1)

        # Page 1 Heading 1 and Heading 2 are never merged, and Page 1 vs Page 2 never merged
        risk_p1 = [c for c in p1_chunks if c["heading_context"] == "2. Risk Factors"]
        self.assertEqual(len(risk_p1), 1)
        self.assertIn("Short risk intro on page 1.", risk_p1[0]["content"])
        self.assertNotIn("Short note B.", risk_p1[0]["content"])

        self.assertEqual(p2_chunks[0]["heading_context"], "2. Risk Factors")
        self.assertEqual(p2_chunks[0]["metadata"]["section_start_page"], 1)
        self.assertEqual(p2_chunks[0]["metadata"]["page_range"], [2, 2])
        self.assertEqual(p2_chunks[0]["metadata"]["email_id"], "email-p24-1")
        self.assertEqual(p2_chunks[0]["metadata"]["attachment_id"], "att-p24-1")

        # Verify page-relative start_char/end_char slice directly back into canonical extractedText
        for ch in p1_chunks:
            self.assertEqual(ch["metadata"]["offsets_basis"], "document_page_extracted_text")
            s, e = ch["start_char"], ch["end_char"]
            self.assertIsNotNone(s)
            self.assertIsNotNone(e)
            sliced = p1_extracted[s:e]
            body = ch["content"].split("\n", 1)[1] if ch["content"].startswith("[Section:") else ch["content"]
            # Check leading and trailing text align with extractedText bounds
            self.assertTrue(p1_extracted[s:e].startswith(body[:25]))
            self.assertTrue(p1_extracted[s:e].endswith(body[-25:]))

        p2_s, p2_e = p2_chunks[0]["start_char"], p2_chunks[0]["end_char"]
        self.assertEqual(p2_extracted[p2_s:p2_e], "Continuation of risk factors on page 2.")

    def test_03_table_chunking_char_and_row_budgets_with_empty_vs_missing_preserved(self):
        wide_rows = []
        for idx in range(1, 27):
            wide_rows.append(
                {
                    "row_number": idx,
                    "description": f"Program Expense Line {idx:02d} — Detailed Departmental Cost Breakdown Category Alpha",
                    "notes": [{"text": str(idx)}] if idx % 3 == 0 else [],
                    "cells": {
                        "1": {"text": f"{1000 + idx}.0", "confidence": 96.0},
                        "2": {"status": "EMPTY", "text": None, "confidence": 95.0} if idx % 2 == 0 else {"status": "MISSING", "text": None, "confidence": 0.0},
                        "3": {"text": f"({200 + idx})", "confidence": 94.0},
                    },
                }
            )

        reconstructed = {
            "document_metadata": {"document_id": "doc-tbl-1", "file_name": "wide_table.pdf"},
            "pages": [
                {
                    "page_number": 4,
                    "printed_page_number": "4",
                    "status": "COMPLETED",
                    "narrative": {"extraction_method": "pymupdf_native", "blocks": [], "headings": [{"text": "Operating Costs", "bbox": [40, 40, 300, 70]}]},
                    "tables": [
                        {
                            "table_id": "page_4_table_1",
                            "table_type": "financial",
                            "page_number": 4,
                            "num_columns": 3,
                            "bbox": [40, 100, 900, 1400],
                            "table_y_bounds": [100, 1400],
                            "column_boundaries": [300, 500, 700, 900],
                            "header_lines": ["FY 2024-25 | Audited", "Core Dept | Group"],
                            "column_labels": ["2024-25 Core", "2024-25 Group", "Variance"],
                            "extraction_method": "financial_table_pipeline",
                            "rows": wide_rows,
                        },
                        {
                            "table_id": "page_4_table_2",
                            "table_type": "non_financial",
                            "page_number": 4,
                            "num_columns": 2,
                            "bbox": [40, 1500, 900, 1800],
                            "table_y_bounds": [1500, 1800],
                            "column_boundaries": [40, 450, 900],
                            "header_lines": ["Region | Status"],
                            "column_labels": ["Region", "Status"],
                            "extraction_method": "pymupdf_find_tables",
                            "rows": [
                                {"row_number": 1, "description": "", "notes": [], "cells": {"1": {"text": "North", "confidence": 100.0}, "2": {"status": "EMPTY", "text": None, "confidence": 100.0}}},
                                {"row_number": 2, "description": "", "notes": [], "cells": {"1": {"text": "South", "confidence": 100.0}, "2": {"status": "MISSING", "text": None, "confidence": 0.0}}},
                            ],
                        },
                    ],
                    "charts": [],
                    "images": [],
                }
            ],
        }

        chunks = chunk_reconstructed_document(reconstructed)
        fin_slices = [c for c in chunks if c["metadata"].get("table_id") == "page_4_table_1"]
        nonfin_slices = [c for c in chunks if c["metadata"].get("table_id") == "page_4_table_2"]

        self.assertGreaterEqual(len(fin_slices), 2)
        covered_rows: list[int] = []
        for sl in fin_slices:
            self.assertEqual(sl["content_type"], "FINANCIAL_TABLE")
            self.assertLessEqual(len(sl["content"]), DEFAULT_MAX_TABLE_CHARS)
            self.assertLessEqual(sl["token_count"], 1600)
            self.assertIn("Headers: FY 2024-25 | Audited / Core Dept | Group", sl["content"])
            self.assertIn("Column Mapping: Col1: 2024-25 Core", sl["content"])
            self.assertEqual(sl["metadata"]["table_type"], "financial")
            self.assertIsNone(sl["start_char"])
            self.assertIsNone(sl["end_char"])
            self.assertEqual(sl["metadata"]["offsets_basis"], "structured_synthesis_not_in_extracted_text")
            r_start, r_end = sl["metadata"]["row_range"]
            self.assertLessEqual(r_end - r_start + 1, DEFAULT_MAX_TABLE_ROWS_PER_CHUNK)
            covered_rows.extend(range(r_start, r_end + 1))

        self.assertEqual(covered_rows, list(range(1, 27)))
        self.assertTrue(any("[EMPTY]" in sl["content"] for sl in fin_slices))
        self.assertTrue(any("[MISSING]" in sl["content"] for sl in fin_slices))

        self.assertEqual(len(nonfin_slices), 1)
        self.assertEqual(nonfin_slices[0]["content_type"], "FINANCIAL_TABLE")
        self.assertEqual(nonfin_slices[0]["metadata"]["table_type"], "non_financial")
        self.assertIn("Status=[EMPTY]", nonfin_slices[0]["content"])
        self.assertIn("Status=[MISSING]", nonfin_slices[0]["content"])

    def test_04_validate_chunks_catches_defects_without_mutating_or_cross_page_deduping(self):
        sample_chunks = [
            {
                "document_id": "doc-1",
                "page_number": 1,
                "chunk_index": 0,
                "content": "Annual Governance Statement repeated faithfully across multiple pages for audit.",
                "content_type": "NARRATIVE",
                "source_coordinates": {"bboxes": [[10, 10, 100, 30]]},
                "content_hash": "shared-header-hash",
                "metadata": {},
            },
            {
                # Same content hash on Page 2 MUST NOT be flagged as DUPLICATE_CONTENT
                "document_id": "doc-1",
                "page_number": 2,
                "chunk_index": 0,
                "content": "Annual Governance Statement repeated faithfully across multiple pages for audit.",
                "content_type": "NARRATIVE",
                "source_coordinates": {"bboxes": [[10, 10, 100, 30]]},
                "content_hash": "shared-header-hash",
                "metadata": {},
            },
            {
                # Duplicate hash on SAME page 1 -> MUST be flagged
                "document_id": "doc-1",
                "page_number": 1,
                "chunk_index": 1,
                "content": "Annual Governance Statement repeated faithfully across multiple pages for audit.",
                "content_type": "NARRATIVE",
                "source_coordinates": {"bboxes": [[10, 50, 100, 70]]},
                "content_hash": "shared-header-hash",
                "metadata": {},
            },
            {
                "document_id": "doc-1",
                "page_number": 3,
                "chunk_index": 0,
                "content": "   ",
                "content_type": "NARRATIVE",
                "source_coordinates": {"bboxes": [[10, 10, 100, 30]]},
                "metadata": {},
            },
            {
                "document_id": None,
                "page_number": 0,
                "chunk_index": 0,
                "content": "Tiny note.",
                "content_type": "NARRATIVE",
                "source_coordinates": {},
                "metadata": {},
            },
            {
                "document_id": "doc-1",
                "page_number": 4,
                "chunk_index": 0,
                "content": "X" * 4500,
                "content_type": "FINANCIAL_TABLE",
                "source_coordinates": {"bbox": [10, 10, 500, 500]},
                "metadata": {},
            },
        ]

        report = validate_chunks(sample_chunks, expected_document_id="doc-1")
        codes = report["counts_by_code"]
        self.assertEqual(codes.get("EMPTY_CHUNK"), 1)
        self.assertEqual(codes.get("DUPLICATE_CONTENT"), 1)  # Only page 1 duplicate, NOT page 2
        self.assertEqual(codes.get("MISSING_DOCUMENT_ID"), 1)
        self.assertEqual(codes.get("MISSING_PAGE_NUMBER"), 1)
        self.assertEqual(codes.get("MISSING_COORDINATES"), 1)
        self.assertEqual(codes.get("TOO_SMALL"), 1)
        self.assertEqual(codes.get("OVERSIZED_CHUNK"), 1)
        self.assertEqual(codes.get("MISSING_TABLE_ID"), 1)
        self.assertEqual(codes.get("MALFORMED_TABLE_SLICE"), 1)
        self.assertEqual(sample_chunks[1]["metadata"].get("validation_warnings"), None)
        self.assertEqual(sample_chunks[3]["content"], "   ")  # Original content never mutated

    def test_05_real_financial_pdf_selected_pages_isolated_and_budgeted(self):
        self.assertTrue(PDF_PATH.is_file(), f"Missing PDF fixture: {PDF_PATH}")
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_document_pipeline(
                PDF_PATH,
                output_dir=tmpdir,
                document_id="doc-real-24",
                email_id="email-real-24",
                attachment_id="att-real-24",
                pages=[50, 143, 144],
            )
            chunks = res["chunks"]
            self.assertGreater(len(chunks), 0)
            allowed_types = {"NARRATIVE", "FINANCIAL_TABLE", "CHART", "IMAGE", "INFOGRAPHIC"}
            for ch in chunks:
                self.assertIn(ch["content_type"], allowed_types)
                self.assertTrue(ch["content"].strip())
                self.assertEqual(ch["document_id"], "doc-real-24")
                self.assertEqual(ch["metadata"].get("email_id"), "email-real-24")
                self.assertEqual(ch["metadata"].get("attachment_id"), "att-real-24")
                self.assertEqual(ch["metadata"].get("page_range"), [ch["page_number"], ch["page_number"]])
                self.assertLessEqual(len(ch["content"]), DEFAULT_MAX_TABLE_CHARS)
                self.assertLessEqual(ch["token_count"], 1600)

            p144_tables = [
                c
                for c in chunks
                if c["page_number"] == 144 and c["content_type"] == "FINANCIAL_TABLE"
            ]
            self.assertGreaterEqual(len(p144_tables), 3)
            self.assertEqual(res["chunk_summary"]["validation"]["counts_by_code"].get("OVERSIZED_CHUNK", 0), 0)
            self.assertEqual(res["chunk_summary"]["validation"]["counts_by_code"].get("EMPTY_CHUNK", 0), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
