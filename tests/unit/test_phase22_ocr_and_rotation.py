import io
import os
import sys
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DOC_PROC_DIR = BACKEND_ROOT / "src" / "python" / "document-processing"
TABLES_DIR = DOC_PROC_DIR / "tables"

for p in (str(DOC_PROC_DIR), str(TABLES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from extraction.narrative_extractor import (  # noqa: E402
    extract_narrative_content,
    normalize_page_orientation_and_skew,
    run_ocr_psm3_detailed,
)
from ocr.preprocess_page import deskew_image, estimate_skew_angle  # noqa: E402
from reconstruction.document_reconstructor import process_pdf_document  # noqa: E402

FINANCIAL_PDF = (
    BACKEND_ROOT
    / "storage"
    / "approved"
    / "documents"
    / "acbac581-0f95-4f90-88ec-5264e4b9132b.pdf"
)


def _load_font(size: int = 38) -> ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _render_text_png(
    lines: list[str],
    *,
    width: int = 1600,
    height: int = 1100,
    font_size: int = 40,
    bg_color: tuple[int, int, int] = (255, 255, 255),
    fg_color: tuple[int, int, int] = (0, 0, 0),
    rotate_deg: int = 0,
    skew_deg: float = 0.0,
    add_speckle: bool = False,
) -> bytes:
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)
    y = 90
    for line in lines:
        draw.text((90, y), line, fill=fg_color, font=font)
        y += font_size + 32

    if add_speckle:
        rng = np.random.default_rng(42)
        arr = np.array(img, dtype=np.int16)
        noise = rng.integers(-18, 19, size=arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    if abs(skew_deg) > 0.01:
        img = img.rotate(skew_deg, expand=False, fillcolor=bg_color, resample=Image.Resampling.BICUBIC)
    if rotate_deg:
        img = img.rotate(rotate_deg, expand=True, fillcolor=bg_color)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestPhase22OcrAndRotation(unittest.TestCase):
    def test_01_native_digital_financial_table_reuses_tokens_without_ocr(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pdf_path = tmp / "digital_native.pdf"
            doc = pymupdf.open()

            # Page 1: Digital narrative
            p1 = doc.new_page()
            p1.insert_textbox(
                pymupdf.Rect(72, 72, 540, 700),
                "Executive Summary\n\n"
                + ("Core operating expenditure remained aligned with parliamentary supply limits across all departments. " * 4),
            )

            # Page 2: Digital borderless financial table (no images, low drawings -> lazy render + zero OCR via native tokens)
            p2 = doc.new_page()
            p2.insert_text((72, 70), "Statement of Net Costs", fontsize=14)
            p2.insert_text((310, 125), "2024-25", fontsize=10)
            p2.insert_text((390, 125), "2023-24", fontsize=10)
            p2.insert_text((470, 125), "2022-23", fontsize=10)
            p2.insert_text((260, 145), "Note", fontsize=10)
            p2.insert_text((510, 145), "£m", fontsize=10)
            rows = [
                ("Staff costs", "4", "1,250", "1,180", "1,100"),
                ("Operating expenditure", "5", "3,420", "3,150", "2,980"),
                ("Other finance income", "6", "(140)", "(120)", "(95)"),
                ("Net expenditure", "", "4,530", "4,210", "3,985"),
            ]
            for idx, (desc, note, c1, c2, c3) in enumerate(rows):
                y = 180 + idx * 32
                p2.insert_text((72, y), desc, fontsize=10)
                if note:
                    p2.insert_text((262, y), note, fontsize=10)
                p2.insert_text((310, y), c1, fontsize=10)
                p2.insert_text((390, y), c2, fontsize=10)
                p2.insert_text((470, y), c3, fontsize=10)

            doc.save(str(pdf_path))
            doc.close()

            res = process_pdf_document(pdf_path, output_dir=tmp / "out", document_id="native-doc")
            p1_res, p2_res = res["pages"]

            self.assertEqual(p1_res["narrative"]["extraction_method"], "pymupdf")
            self.assertEqual(p1_res["narrative"]["average_confidence"], 100.0)
            self.assertIn("Executive Summary", p1_res["narrative"]["blocks"][0]["text"])

            self.assertIn("FINANCIAL_TABLE", p2_res["classification"]["labels"])
            self.assertEqual(len(p2_res["tables"]), 1)
            self.assertEqual(len(p2_res["tables"][0]["rows"]), 4)
            self.assertEqual(p2_res["tables"][0]["num_columns"], 3)
            self.assertEqual(p2_res["tables"][0]["rows"][0]["description"], "Staff costs")
            self.assertEqual(p2_res["tables"][0]["rows"][2]["cells"]["1"]["text"], "(140)")

    def test_02_fully_scanned_and_searchable_ocr_layered_pdfs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            scanned_pdf = tmp / "scanned.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page()
            scan_bytes = _render_text_png(
                [
                    "Annual Procurement Review",
                    "All public sector suppliers met mandatory transparency targets.",
                    "Total verified contract spend exceeded 840 million pounds.",
                ],
                font_size=44,
            )
            p1.insert_image(pymupdf.Rect(40, 60, 570, 500), stream=scan_bytes)
            doc.save(str(scanned_pdf))
            doc.close()

            res_scan = process_pdf_document(scanned_pdf, output_dir=tmp / "out1")
            pg = res_scan["pages"][0]
            self.assertEqual(pg["narrative"]["extraction_method"], "tesseract_psm3")
            self.assertGreaterEqual(pg["narrative"]["average_confidence"], 80.0)
            joined = " ".join(b["text"] for b in pg["narrative"]["blocks"])
            self.assertIn("Procurement", joined)
            self.assertIn("transparency", joined)

            # Searchable OCR-layered PDF: must preserve digital layer text without hybrid duplicate OCR
            searchable_pdf = tmp / "searchable.pdf"
            doc2 = pymupdf.open()
            p2 = doc2.new_page()
            p2.insert_image(pymupdf.Rect(60, 140, 540, 520), stream=scan_bytes)
            p2.insert_textbox(
                pymupdf.Rect(85, 200, 510, 460),
                "Existing embedded OCR layer confirming annual audit signoff and compliance controls. " * 3,
                render_mode=3,
            )
            doc2.save(str(searchable_pdf))
            doc2.close()

            res_search = process_pdf_document(searchable_pdf, output_dir=tmp / "out2")
            spg = res_search["pages"][0]
            self.assertFalse(spg["inspection"]["requires_partial_ocr"])
            self.assertEqual(spg["narrative"]["extraction_method"], "pymupdf")
            s_text = " ".join(b["text"] for b in spg["narrative"]["blocks"])
            self.assertIn("embedded OCR layer", s_text)
            self.assertNotIn("Procurement", s_text)

    def test_03_hybrid_mixed_page_runs_region_ocr_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            hybrid_pdf = tmp / "hybrid.pdf"
            doc = pymupdf.open()
            p = doc.new_page()
            p.insert_textbox(
                pymupdf.Rect(60, 60, 550, 170),
                "Section 4 Digital Commentary\n\n"
                + ("Native PDF prose describing departmental asset stewardship and quarterly valuation checks. " * 3),
            )
            region_img = _render_text_png(
                [
                    "Scanned Attachment Exhibit A",
                    "Verified regional warehouse stock valuation 2025",
                    "Approved reserve balance equals 94500 pounds.",
                ],
                width=1600,
                height=800,
                font_size=42,
            )
            p.insert_image(pymupdf.Rect(60, 210, 550, 520), stream=region_img)
            doc.save(str(hybrid_pdf))
            doc.close()

            res = process_pdf_document(hybrid_pdf, output_dir=tmp / "out")
            pg = res["pages"][0]
            nar = pg["narrative"]

            self.assertEqual(pg["inspection"]["content_mode"], "hybrid_mixed")
            self.assertEqual(nar["extraction_method"], "hybrid_native_plus_region_ocr")
            self.assertEqual(len(nar["hybrid_regions"]), 1)

            all_text = "\n".join(b["text"] for b in nar["blocks"])
            self.assertIn("Section 4 Digital Commentary", all_text)
            self.assertIn("warehouse stock valuation", all_text)
            # Ensure native headline appears only once (no duplicate OCR capture of digital prose).
            self.assertEqual(all_text.count("Section 4 Digital Commentary"), 1)

            hybrid_blocks = [b for b in nar["blocks"] if b.get("source_region_index") == 0]
            self.assertGreaterEqual(len(hybrid_blocks), 1)
            reg_bbox = pg["inspection"]["ocr_regions"][0]
            for hb in hybrid_blocks:
                bx1, by1, bx2, by2 = hb["bbox"]
                self.assertGreaterEqual(bx1, reg_bbox[0] - 15)
                self.assertGreaterEqual(by1, reg_bbox[1] - 15)
                self.assertLessEqual(bx2, reg_bbox[2] + 15)
                self.assertLessEqual(by2, reg_bbox[3] + 15)

    def test_04_metadata_and_visual_rotation_90_180_270(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # A. Digital PDF with /Rotate 90, 180, 270 metadata + embedded image
            meta_pdf = tmp / "meta_rotated.pdf"
            doc = pymupdf.open()
            img_bytes = _render_text_png(["Embedded box"], width=400, height=200)
            for rot in (90, 180, 270):
                pg = doc.new_page(width=612, height=792)
                pg.insert_textbox(
                    pymupdf.Rect(72, 72, 540, 220),
                    "Digital Metadata Rotation Check\n\n" + ("Testing display bounding box rotation alignment accurately. " * 3),
                )
                pg.insert_image(pymupdf.Rect(100, 350, 360, 500), stream=img_bytes)
                pg.set_rotation(rot)
            doc.save(str(meta_pdf))
            doc.close()

            res_meta = process_pdf_document(meta_pdf, output_dir=tmp / "out_meta")
            for idx, rot in enumerate((90, 180, 270)):
                pg = res_meta["pages"][idx]
                pw, ph = pg["inspection"]["pixel_width"], pg["inspection"]["pixel_height"]
                if rot in (90, 270):
                    self.assertEqual((pw, ph), (3300, 2550))
                else:
                    self.assertEqual((pw, ph), (2550, 3300))
                for blk in pg["narrative"]["blocks"]:
                    bx1, by1, bx2, by2 = blk["bbox"]
                    self.assertGreaterEqual(bx1, 0)
                    self.assertGreaterEqual(by1, 0)
                    self.assertLessEqual(bx2, pw + 2)
                    self.assertLessEqual(by2, ph + 2)
                for im in pg["images"]:
                    ix1, iy1, ix2, iy2 = im["bbox"]
                    self.assertLessEqual(ix2, pw + 2)
                    self.assertLessEqual(iy2, ph + 2)

            # B. Visually rotated scanned pages (90, 180, 270) stored upright container (/Rotate 0)
            vis_pdf = tmp / "visual_rotated.pdf"
            doc_v = pymupdf.open()
            sample_lines = [
                "Quarterly Treasury Financial Report",
                "Departmental operating income increased across all programmes in 2025.",
                "Audit inspection confirmed full compliance with accounting standards.",
                "Consolidated reserves and working capital remained stable throughout March.",
            ]
            # PIL rotate(-90) creates content needing 90 deg CCW -> wait: rotate(90) is CCW so OSD needs rotate=90 CW!
            for pil_rot, expected_osd in ((90, 90), (180, 180), (270, 270)):
                rot_bytes = _render_text_png(sample_lines, width=1600, height=1100, font_size=40, rotate_deg=pil_rot)
                im = Image.open(io.BytesIO(rot_bytes))
                pg = doc_v.new_page(width=im.width * 72.0 / 300.0, height=im.height * 72.0 / 300.0)
                pg.insert_image(pg.rect, stream=rot_bytes)
            doc_v.save(str(vis_pdf))
            doc_v.close()

            res_vis = process_pdf_document(vis_pdf, output_dir=tmp / "out_vis")
            for idx, expected_osd in enumerate((90, 180, 270)):
                pg = res_vis["pages"][idx]
                self.assertEqual(pg["narrative"]["rotation"], expected_osd)
                self.assertGreaterEqual(pg["narrative"]["average_confidence"], 80.0)
                txt = " ".join(b["text"] for b in pg["narrative"]["blocks"])
                self.assertIn("Treasury", txt)
                self.assertIn("compliance", txt)

    def test_05_deskew_and_low_contrast_selective_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            skew_pdf = tmp / "skew_and_faded.pdf"
            doc = pymupdf.open()

            # Page 1: Slightly skewed (+3.5 deg) scanned document
            skew_lines = [
                "HM Treasury Audit Working Paper",
                "Consolidation adjustments are reconciled against ledger balances.",
                "All intercompany eliminations passed automated review checks.",
                "Supporting schedules remain retained in central document storage.",
                "Reporting period ended thirty first March two thousand twenty five.",
            ]
            skew_bytes = _render_text_png(skew_lines, width=1700, height=1100, font_size=38, skew_deg=3.5)
            p1 = doc.new_page(width=1700 * 72.0 / 300.0, height=1100 * 72.0 / 300.0)
            p1.insert_image(p1.rect, stream=skew_bytes)

            # Page 2: Low-contrast + noisy scan comparing raw OCR vs selective preprocessing
            faded_bytes = _render_text_png(
                [
                    "Faded Archive Statement",
                    "Contingent liabilities remained below materiality thresholds.",
                    "Capital grant commitments totalled forty two million pounds.",
                ],
                width=1600,
                height=1000,
                font_size=40,
                bg_color=(225, 225, 225),
                fg_color=(172, 172, 172),
                add_speckle=True,
            )
            p2 = doc.new_page(width=1600 * 72.0 / 300.0, height=1000 * 72.0 / 300.0)
            p2.insert_image(p2.rect, stream=faded_bytes)

            doc.save(str(skew_pdf))
            doc.close()

            # Check raw vs selective OCR directly on faded image
            faded_img = Image.open(io.BytesIO(faded_bytes))
            raw_words, raw_conf, _rot, _ = run_ocr_psm3_detailed(
                faded_img, selective_preprocess=False
            )
            sel_words, sel_conf, _rot2, sel_details = run_ocr_psm3_detailed(
                faded_img, selective_preprocess=True
            )
            self.assertGreaterEqual(sel_conf, raw_conf)
            self.assertGreaterEqual(len(sel_words), len(raw_words))

            res = process_pdf_document(skew_pdf, output_dir=tmp / "out")
            spg = res["pages"][0]
            self.assertGreaterEqual(abs(spg["narrative"]["skew_angle"]), 2.0)
            self.assertLessEqual(abs(spg["narrative"]["skew_angle"]), 5.5)
            self.assertGreaterEqual(spg["narrative"]["average_confidence"], 80.0)
            s_txt = " ".join(b["text"] for b in spg["narrative"]["blocks"])
            self.assertIn("Consolidation", s_txt)

            fpg = res["pages"][1]
            f_txt = " ".join(b["text"] for b in fpg["narrative"]["blocks"])
            self.assertIn("Contingent", f_txt)

    def test_06_financial_pdf_regression_12_109_143_144_with_perf(self):
        self.assertTrue(FINANCIAL_PDF.is_file())
        tracemalloc.start()
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmpdir:
            res = process_pdf_document(
                FINANCIAL_PDF,
                output_dir=tmpdir,
                document_id="phase22-reg",
                pages=[12, 109, 143, 144],
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _curr_mem, peak_mem_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        by_page = {p["page_number"]: p for p in res["pages"]}

        # Page 12: Decorative page must NOT trigger bogus OSD rotation.
        self.assertEqual(by_page[12]["inspection"]["rotation"], 0)
        self.assertIn("DECORATIVE", by_page[12]["classification"]["labels"])

        # Page 109: Sideways landscape note must recover upright text and high confidence!
        self.assertEqual(by_page[109]["inspection"]["rotation"], 90)
        self.assertGreaterEqual(by_page[109]["narrative"]["average_confidence"], 80.0)
        p109_txt = " ".join(b["text"] for b in by_page[109]["narrative"]["blocks"])
        self.assertIn("Summary table", p109_txt)

        # Page 143 & 144: Exact financial table metrics preserved.
        t143 = by_page[143]["tables"][0]
        self.assertEqual(t143["summary"]["logical_rows"], 18)
        self.assertEqual(t143["summary"]["financial_values"], 72)
        self.assertEqual(t143["summary"]["total_note_associations"], 10)

        t144 = by_page[144]["tables"][0]
        self.assertEqual(t144["summary"]["logical_rows"], 33)
        self.assertEqual(t144["summary"]["financial_columns"], 6)
        self.assertEqual(t144["summary"]["recovered_cells"], 29)
        self.assertEqual(t144["summary"]["recovered_descriptions"], 1)
        self.assertEqual(t144["summary"]["unrecovered_cells"], 3)

        print(
            f"\n[PERF_SUMMARY] pages=[12,109,143,144] elapsed_ms={elapsed_ms:.1f} "
            f"py_peak_tracemalloc_mb={peak_mem_bytes / (1024 * 1024):.2f} "
            f"p109_conf={by_page[109]['narrative']['average_confidence']} "
            f"p12_rot={by_page[12]['inspection']['rotation']}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
