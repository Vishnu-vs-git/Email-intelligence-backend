import io
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DOC_PROC_DIR = BACKEND_ROOT / "src" / "python" / "document-processing"
TABLES_DIR = DOC_PROC_DIR / "tables"

for p in (str(DOC_PROC_DIR), str(TABLES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from extraction.narrative_extractor import extract_narrative_content, render_page_image  # noqa: E402
from extraction.page_classifier import classify_page  # noqa: E402
from extraction.pdf_inspector import inspect_document, inspect_page  # noqa: E402
from pdf_validate import validate_pdf_file  # noqa: E402
from reconstruction.document_reconstructor import process_pdf_document  # noqa: E402

FINANCIAL_PDF = (
    BACKEND_ROOT
    / "storage"
    / "approved"
    / "documents"
    / "acbac581-0f95-4f90-88ec-5264e4b9132b.pdf"
)


def _make_png_bytes(width: int = 400, height: int = 240, text: str = "Scanned Box") -> bytes:
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 10, width - 10, height - 10), outline="black", width=3)
    draw.text((30, 40), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_phase21_fixture_pdf(target: Path) -> None:
    """Create an isolated multi-page PDF covering digital, hybrid, blank, decorative, and table cases."""
    doc = pymupdf.open()

    # Page 1: Digital narrative page (wrapped inside margins)
    p1 = doc.new_page()
    p1.insert_textbox(
        pymupdf.Rect(72, 72, 540, 720),
        "Annual Governance Overview\n\n"
        + ("The committee met regularly throughout the financial year to oversee internal risk controls, governance compliance, and audit assurance procedures. " * 4),
    )

    # Page 2: Digital non-financial ruled table (no currency numbers)
    p2 = doc.new_page()
    p2.insert_text((72, 60), "Board Attendance Schedule")
    rows = [
        ("Member Name", "Committee Role", "Status"),
        ("Alice Smith", "Audit Chair", "Active"),
        ("Bob Jones", "Risk Member", "Active"),
        ("Carol Lee", "External Advisor", "Retired"),
        ("David Patel", "Finance Member", "Active"),
    ]
    x_cols = [72, 230, 390]
    y_top = 95
    row_h = 26
    for r_idx, row in enumerate(rows):
        y = y_top + r_idx * row_h
        p2.draw_line((68, y - 6), (480, y - 6))
        for c_idx, val in enumerate(row):
            p2.insert_text((x_cols[c_idx], y + 12), val)
    p2.draw_line((68, y_top + len(rows) * row_h - 6), (480, y_top + len(rows) * row_h - 6))
    for x in (68, 224, 384, 480):
        p2.draw_line((x, y_top - 6), (x, y_top + len(rows) * row_h - 6))

    # Page 3: Mixed digital text + large un-OCR'd scanned image region
    p3 = doc.new_page()
    p3.insert_textbox(
        pymupdf.Rect(72, 72, 540, 170),
        "Quarterly Inspection Summary\n\n"
        + ("Digital header and detailed narrative commentary explaining the attached scanned exhibit shown in the panel below. " * 3),
    )
    png_bytes = _make_png_bytes(500, 300, "Scanned Exhibit Table 2025")
    p3.insert_image(pymupdf.Rect(72, 180, 520, 520), stream=png_bytes)

    # Page 4: Truly blank page
    doc.new_page()

    # Page 5: Decorative vector artwork page (no text, >25 vector drawings)
    p5 = doc.new_page()
    for idx in range(32):
        y = 80 + idx * 14
        p5.draw_rect(pymupdf.Rect(72, y, 500, y + 6))

    # Page 6: Pure 2-column prose (should remain NARRATIVE, not NON_FINANCIAL_TABLE)
    p6 = doc.new_page()
    for line_idx in range(14):
        y = 90 + line_idx * 22
        p6.insert_text((60, y), "First column sentence describing detailed policy oversight rules today.")
        p6.insert_text((320, y), "Second column sentence explaining separate audit committee procedures clearly.")

    # Page 7: Searchable OCR-layered image (digital text overlaps the raster image -> NOT requires_partial_ocr)
    p7 = doc.new_page()
    p7.insert_image(pymupdf.Rect(72, 120, 520, 540), stream=_make_png_bytes(500, 300, "Already OCRd"))
    p7.insert_textbox(
        pymupdf.Rect(90, 210, 500, 450),
        "Already searchable embedded OCR layer covering the scanned image area cleanly. " * 4,
        render_mode=3,
    )

    doc.save(str(target))
    doc.close()


class TestPhase21InspectionClassification(unittest.TestCase):
    def test_kpi_card_layout_is_preserved_as_infographic_evidence(self):
        tokens = []
        for x, value, label in (
            (250, "1.3%", "GDP growth"),
            (950, "2.4%", "CPI inflation"),
            (1650, "£65bn", "Total Managed Expenditure"),
        ):
            tokens.extend([
                {"text": value, "left": x, "top": 900, "right": x + 190, "bottom": 970, "confidence": 91.0, "source": "tesseract_psm11"},
                {"text": label, "left": x - 20, "top": 990, "right": x + 300, "bottom": 1018, "confidence": 96.0},
                {"text": "2024-25", "left": x, "top": 1030, "right": x + 120, "bottom": 1058, "confidence": 95.0},
            ])
        result = classify_page(
            inspection={"pixel_width": 2550, "pixel_height": 3300, "page_number": 7, "drawing_count": 75},
            tokens=tokens,
            images=[],
            charts=[],
        )
        self.assertIn("INFOGRAPHIC", result["labels"])
        self.assertNotIn("FINANCIAL_TABLE", result["labels"])
        kpis = result["evidence"]["infographic"]["kpis"]
        self.assertEqual(len(kpis), 3)
        self.assertEqual(kpis[0]["value"], "1.3%")
        self.assertEqual(kpis[0]["unit"], "percent")
        self.assertEqual(kpis[0]["reporting_period"], "2024-25")
        self.assertEqual(kpis[0]["page_number"], 7)
        self.assertEqual(kpis[0]["extraction_method"], "tesseract_psm11")
        self.assertEqual(kpis[2]["unit"], "GBP billion")

    def test_vector_badge_values_stay_with_their_row_label_and_period(self):
        def token(text, x, y, *, region=None, label=False, source="tesseract_psm3"):
            item = {
                "text": text, "left": x, "top": y, "right": x + max(20, len(text) * 12),
                "bottom": y + 24, "confidence": 92.0, "source": source,
            }
            if region:
                item.update({
                    "visual_region_id": region,
                    "visual_region_kind": "kpi_badge",
                    "visual_region_bbox": [x - 250, y - 90, x + 20, y + 120],
                })
            if label:
                item["visual_label"] = True
            return item

        tokens = [
            token("GDP", 250, 520, region="current", label=True, source="tesseract_vector_label_psm11"),
            token("per", 300, 520, region="current", label=True, source="tesseract_vector_label_psm11"),
            token("capita", 350, 520, region="current", label=True, source="tesseract_vector_label_psm11"),
            token("growth", 420, 520, region="current", label=True, source="tesseract_vector_label_psm11"),
            token("0.4%", 620, 600, region="current", source="tesseract_vector_badge_psm10"),
            token("2024-25", 600, 470),
            token("GDP", 250, 820, region="prior", label=True, source="tesseract_vector_label_psm11"),
            token("per", 300, 820, region="prior", label=True, source="tesseract_vector_label_psm11"),
            token("capita", 350, 820, region="prior", label=True, source="tesseract_vector_label_psm11"),
            token("growth", 420, 820, region="prior", label=True, source="tesseract_vector_label_psm11"),
            token("-0.9%", 620, 900, region="prior", source="tesseract_vector_badge_psm10"),
            token("2023-24", 600, 770),
            token("99%", 1800, 1300),  # Nearby page text must not become a KPI.
        ]
        result = classify_page(
            inspection={"pixel_width": 2550, "pixel_height": 3300, "page_number": 18, "drawing_count": 300, "requires_ocr": True},
            tokens=tokens,
            images=[],
            charts=[],
        )
        kpis = result["evidence"]["infographic"]["kpis"]
        self.assertEqual(len(kpis), 2)
        self.assertEqual([(k["value"], k["reporting_period"]) for k in kpis], [("0.4%", "2024-25"), ("-0.9%", "2023-24")])
        self.assertTrue(all(k["metric_label"] == "GDP per capita growth" for k in kpis))
        self.assertTrue(all(k["unit"] == "percent" and k["bbox"] for k in kpis))
        self.assertTrue(all(k["extraction_method"] == "tesseract_vector_badge_psm10" for k in kpis))

    def test_vector_card_numeric_tokens_keep_currency_unit_and_exclude_period_as_value(self):
        common = {"visual_region_id": "card-total", "visual_region_kind": "kpi_card", "visual_region_bbox": [100, 100, 400, 500]}
        tokens = [
            {**common, "text": "£65bn", "left": 200, "top": 180, "right": 330, "bottom": 230, "confidence": 91, "source": "tesseract_vector_card_numeric_psm6"},
            {**common, "text": "Total", "left": 130, "top": 290, "right": 210, "bottom": 320, "confidence": 94, "source": "tesseract_vector_card_psm11"},
            {**common, "text": "Managed", "left": 130, "top": 325, "right": 230, "bottom": 355, "confidence": 94, "source": "tesseract_vector_card_psm11"},
            {**common, "text": "Expenditure", "left": 130, "top": 360, "right": 280, "bottom": 390, "confidence": 94, "source": "tesseract_vector_card_psm11"},
            {**common, "text": "2024-25", "left": 200, "top": 400, "right": 300, "bottom": 430, "confidence": 94, "source": "tesseract_vector_card_numeric_psm6"},
        ]
        result = classify_page(
            inspection={"pixel_width": 2550, "pixel_height": 3300, "page_number": 7, "drawing_count": 75, "requires_ocr": True},
            tokens=tokens,
            images=[],
            charts=[],
        )
        kpis = result["evidence"]["infographic"]["kpis"]
        self.assertEqual(len(kpis), 1)
        self.assertEqual(kpis[0]["value"], "£65bn")
        self.assertEqual(kpis[0]["unit"], "GBP billion")
        self.assertEqual(kpis[0]["reporting_period"], "2024-25")
        self.assertEqual(kpis[0]["metric_label"], "Total Managed Expenditure")

    def test_01_late_page_corruption_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            good_pdf = tmp / "good_3pages.pdf"
            doc = pymupdf.open()
            for i in range(3):
                pg = doc.new_page()
                pg.insert_text((72, 72), f"Page {i + 1} valid text content for tree validation.")
            doc.save(str(good_pdf), deflate=True)
            doc.close()

            valid_res = validate_pdf_file(str(good_pdf))
            self.assertEqual(valid_res["status"], "VALID_PDF")
            self.assertEqual(valid_res["page_count"], 3)
            self.assertEqual(valid_res["validated_pages"], 3)
            self.assertIsNone(valid_res["corrupted_page"])

            # Corrupt page 3's content stream directly while leaving page 1 intact.
            corrupt_pdf = tmp / "corrupt_page3.pdf"
            doc_ro = pymupdf.open(str(good_pdf))
            p3_xrefs = doc_ro[2].get_contents()
            doc_ro.close()
            raw = good_pdf.read_bytes()
            # Replace part of page 3 stream object in raw PDF bytes with invalid deflate payload.
            marker = f"{p3_xrefs[0]} 0 obj".encode("ascii")
            pos = raw.find(marker)
            self.assertNotEqual(pos, -1)
            stream_start = raw.find(b"stream\n", pos)
            if stream_start == -1:
                stream_start = raw.find(b"stream\r\n", pos)
            self.assertNotEqual(stream_start, -1)
            corrupted = bytearray(raw)
            patch_at = stream_start + 10
            corrupted[patch_at : patch_at + 12] = b"\xff\x00CORRUPT!!\x00"
            corrupt_pdf.write_bytes(bytes(corrupted))

            bad_res = validate_pdf_file(str(corrupt_pdf))
            self.assertEqual(bad_res["status"], "CORRUPTED_PDF")
            self.assertEqual(bad_res["corrupted_page"], 3)
            self.assertEqual(bad_res["validated_pages"], 2)

    def test_02_digital_hybrid_blank_decorative_and_non_financial_tables(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fixture_pdf = tmp / "phase21_fixtures.pdf"
            _create_phase21_fixture_pdf(fixture_pdf)

            insp = inspect_document(fixture_pdf)
            self.assertEqual(insp["total_pages"], 7)
            self.assertEqual(insp["statistics"]["hybrid_mixed"], 1)
            self.assertEqual(insp["statistics"]["no_detectable_content"], 1)

            pages_by_num = {p["page_number"]: p for p in insp["pages"]}
            self.assertEqual(pages_by_num[1]["content_mode"], "digital")
            self.assertFalse(pages_by_num[1]["requires_partial_ocr"])
            self.assertGreaterEqual(
                len(pages_by_num[2]["table_structure_hints"]["digital_table_candidates"]),
                1,
            )
            self.assertEqual(pages_by_num[3]["content_mode"], "hybrid_mixed")
            self.assertTrue(pages_by_num[3]["requires_partial_ocr"])
            self.assertEqual(len(pages_by_num[3]["ocr_regions"]), 1)
            self.assertEqual(pages_by_num[4]["content_mode"], "blank")

            res = process_pdf_document(
                fixture_pdf,
                output_dir=tmp / "out",
                document_id="phase21-fixture",
            )
            res_pages = {p["page_number"]: p for p in res["pages"]}

            self.assertIn("NARRATIVE", res_pages[1]["classification"]["labels"])
            self.assertEqual(res_pages[1]["routing"]["text_strategy"], "native_pymupdf")

            self.assertIn("NON_FINANCIAL_TABLE", res_pages[2]["classification"]["labels"])
            self.assertNotIn("FINANCIAL_TABLE", res_pages[2]["classification"]["labels"])
            self.assertEqual(res_pages[2]["routing"]["table_strategy"], "digital_table_candidate")

            self.assertIn("HYBRID_MIXED", res_pages[3]["classification"]["labels"])
            self.assertTrue(res_pages[3]["routing"]["hybrid_ocr_needed"])
            self.assertEqual(
                res_pages[3]["routing"]["text_strategy"],
                "hybrid_native_plus_region_ocr",
            )

            self.assertEqual(res_pages[4]["classification"]["labels"], ["BLANK"])
            self.assertEqual(res_pages[4]["routing"]["text_strategy"], "skip_blank")
            self.assertTrue(res_pages[4]["routing"]["skip_extraction"])

            self.assertIn("DECORATIVE", res_pages[5]["classification"]["labels"])
            self.assertTrue(res_pages[5]["routing"]["is_decorative"])

            self.assertIn("NARRATIVE", res_pages[6]["classification"]["labels"])
            self.assertNotIn("NON_FINANCIAL_TABLE", res_pages[6]["classification"]["labels"])

            # Page 7: OCR-layered image overlaps digital text, so partial OCR is not needed.
            self.assertEqual(pages_by_num[7]["content_mode"], "digital")
            self.assertFalse(pages_by_num[7]["requires_partial_ocr"])
            self.assertNotIn("HYBRID_MIXED", res_pages[7]["classification"]["labels"])

            # Also test token/rule-based non-financial table classification when find_tables hints are empty.
            aligned_tokens = []
            for row_i, (c1, c2, c3) in enumerate([
                ("Policy", "Owner", "Frequency"),
                ("Cybersecurity", "CTO", "Quarterly"),
                ("Whistleblowing", "Audit", "Annual"),
                ("Treasury", "CFO", "Monthly"),
                ("Procurement", "COO", "Annual"),
            ]):
                top = 500 + row_i * 60
                aligned_tokens.extend([
                    {"text": c1, "left": 180, "top": top, "right": 420, "bottom": top + 28, "confidence": 96.0},
                    {"text": c2, "left": 900, "top": top, "right": 1080, "bottom": top + 28, "confidence": 96.0},
                    {"text": c3, "left": 1500, "top": top, "right": 1720, "bottom": top + 28, "confidence": 96.0},
                ])
            aligned_cls = classify_page(
                inspection={
                    "pixel_width": 2550,
                    "pixel_height": 3300,
                    "requires_ocr": True,
                    "drawing_count": 12,
                    "table_structure_hints": {"horizontal_rule_count": 6, "vertical_rule_count": 2, "digital_table_candidates": []},
                },
                tokens=aligned_tokens,
                images=[],
                charts=[],
            )
            self.assertIn("NON_FINANCIAL_TABLE", aligned_cls["labels"])
            self.assertEqual(aligned_cls["routing"]["table_strategy"], "general_table_candidate")

    def test_03_financial_pdf_validation_and_classification_regression(self):
        self.assertTrue(FINANCIAL_PDF.is_file(), f"Missing Financial.pdf: {FINANCIAL_PDF}")

        t0 = time.perf_counter()
        val = validate_pdf_file(str(FINANCIAL_PDF))
        val_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(val["status"], "VALID_PDF")
        self.assertEqual(val["page_count"], 254)
        self.assertEqual(val["validated_pages"], 254)
        self.assertIsNone(val["corrupted_page"])
        self.assertLess(val_ms, 15000.0)

        target_pages = [1, 11, 12, 50, 52, 55, 142, 143, 144, 162, 164, 209, 217, 253]
        with tempfile.TemporaryDirectory() as tmpdir:
            res = process_pdf_document(
                FINANCIAL_PDF,
                output_dir=tmpdir,
                document_id="financial-regression",
                pages=target_pages,
            )
            by_page = {p["page_number"]: p for p in res["pages"]}

            # Blank margin pages previously labelled UNKNOWN must now be BLANK.
            for pno in (11, 55, 217, 253):
                self.assertEqual(by_page[pno]["classification"]["labels"], ["BLANK"], f"Page {pno}")
                self.assertTrue(by_page[pno]["routing"]["skip_extraction"])

            # Decorative artwork divider pages without words carry DECORATIVE alongside IMAGE.
            for pno in (12, 142):
                self.assertIn("IMAGE", by_page[pno]["classification"]["labels"], f"Page {pno}")
                self.assertIn("DECORATIVE", by_page[pno]["classification"]["labels"], f"Page {pno}")

            # Existing financial pages must stay FINANCIAL_TABLE with unchanged row/cell totals.
            for pno in (143, 144, 162, 164, 209):
                self.assertEqual(
                    by_page[pno]["classification"]["labels"],
                    ["FINANCIAL_TABLE"],
                    f"Page {pno} labels={by_page[pno]['classification']['labels']}",
                )
            self.assertEqual(len(by_page[143]["tables"][0]["rows"]), 18)
            self.assertEqual(len(by_page[144]["tables"][0]["rows"]), 33)

            # Page 50 & 52 charts preserved.
            self.assertIn("CHART", by_page[50]["classification"]["labels"])
            self.assertIn("IMAGE", by_page[50]["classification"]["labels"])
            self.assertIn("MIXED", by_page[50]["classification"]["labels"])
            self.assertIn("CHART", by_page[52]["classification"]["labels"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
