import ctypes
import io
import sys
import tempfile
import time
import unittest
from ctypes import wintypes
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DOC_PROC_DIR = BACKEND_ROOT / "src" / "python" / "document-processing"
TABLES_DIR = DOC_PROC_DIR / "tables"

for p in (str(DOC_PROC_DIR), str(TABLES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from main import run_document_pipeline  # noqa: E402
from table_validation import validate_general_table  # noqa: E402

FINANCIAL_PDF = (
    BACKEND_ROOT
    / "storage"
    / "approved"
    / "documents"
    / "acbac581-0f95-4f90-88ec-5264e4b9132b.pdf"
)


def _draw_digital_ruled_table(
    page: pymupdf.Page,
    *,
    top_y: float,
    col_xs: list[float],
    right_x: float,
    rows: list[list[str]],
    row_h: float = 24.0,
) -> None:
    y_bot = top_y + len(rows) * row_h
    for r_idx, row in enumerate(rows):
        y = top_y + r_idx * row_h
        page.draw_line((col_xs[0] - 4, y), (right_x, y))
        for c_idx, val in enumerate(row):
            if val:
                page.insert_text((col_xs[c_idx] + 4, y + 16), val, fontsize=10)
    page.draw_line((col_xs[0] - 4, y_bot), (right_x, y_bot))
    for x in col_xs:
        page.draw_line((x - 4, top_y), (x - 4, y_bot))
    page.draw_line((right_x, top_y), (right_x, y_bot))


def _load_font(size: int = 32) -> ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _render_table_png(
    rows: list[list[str]],
    col_xs: list[int],
    *,
    width: int = 1600,
    height: int = 820,
    row_h: int = 100,
    font_size: int = 34,
) -> bytes:
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)
    top = 70
    for r_idx, row in enumerate(rows):
        y = top + r_idx * row_h
        draw.line((40, y, width - 40, y), fill="black", width=2)
        for c_idx, val in enumerate(row):
            if val:
                draw.text((col_xs[c_idx], y + 30), val, fill="black", font=font)
    bot = top + len(rows) * row_h
    draw.line((40, bot, width - 40, bot), fill="black", width=2)
    for x in col_xs:
        draw.line((x - 16, top, x - 16, bot), fill="black", width=2)
    draw.line((width - 40, top, width - 40, bot), fill="black", width=2)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestPhase23TableExtraction(unittest.TestCase):
    def test_01_multi_table_digital_financial_and_non_financial(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pdf_path = tmp / "multi_digital.pdf"
            doc = pymupdf.open()
            pg = doc.new_page()
            pg.insert_text((72, 55), "Departmental Statements and Governance", fontsize=13)

            # Table 1: Digital financial table with note col, negative parens, and legitimate empty cell
            _draw_digital_ruled_table(
                pg,
                top_y=85,
                col_xs=[72, 235, 300, 410],
                right_x=520,
                rows=[
                    ["Item", "Note", "2024-25 £m", "2023-24 £m"],
                    ["Staff costs", "4", "1,450", "1,320"],
                    ["Other income", "5", "(120)", ""],
                    ["Net total", "", "1,330", "1,320"],
                ],
            )

            # Table 2: Digital non-financial governance matrix on SAME page
            _draw_digital_ruled_table(
                pg,
                top_y=280,
                col_xs=[72, 240, 390],
                right_x=520,
                rows=[
                    ["Committee", "Chair", "Status"],
                    ["Audit", "Alice Smith", "Active"],
                    ["Risk", "Bob Jones", "Active"],
                    ["Remuneration", "Carol Lee", "Pending"],
                ],
            )
            doc.save(str(pdf_path))
            doc.close()

            res = run_document_pipeline(
                pdf_path,
                output_dir=tmp / "out",
                document_id="doc-multi-23",
            )
            tables = res["pages"][0]["tables"]
            self.assertEqual(len(tables), 2)

            t1, t2 = tables
            self.assertEqual(t1["table_id"], "p1_table_1")
            self.assertEqual(t2["table_id"], "p1_table_2")
            self.assertEqual(t1["document_id"], "doc-multi-23")
            self.assertEqual(t1["page_number"], 1)
            self.assertEqual(t1["extraction_method"], "pymupdf_find_tables")
            self.assertEqual(t2["extraction_method"], "pymupdf_find_tables")
            self.assertEqual(t1["table_type"], "financial")
            self.assertEqual(t2["table_type"], "non_financial")

            # Financial table preserves Note, negative (120), and legitimate empty cell status="EMPTY"
            self.assertEqual(t1["num_columns"], 2)
            self.assertEqual(t1["rows"][0]["description"], "Staff costs")
            self.assertEqual(t1["rows"][0]["notes"][0]["text"], "4")
            self.assertEqual(t1["rows"][1]["cells"]["1"]["text"], "(120)")
            self.assertIsNone(t1["rows"][1]["cells"]["2"]["text"])
            self.assertEqual(t1["rows"][1]["cells"]["2"]["status"], "EMPTY")
            self.assertEqual(t1["rows"][1]["validation"]["status"], "PASSED")

            # Non-financial table preserves 3 columns cleanly and distinct non-overlapping bbox
            self.assertEqual(t2["num_columns"], 3)
            self.assertEqual(t2["rows"][0]["cells"]["2"]["text"], "Alice Smith")
            self.assertLess(t1["bbox"][3], t2["bbox"][1])

            # Chunks include both tables cleanly
            tchunks = [c for c in res["chunks"] if c["content_type"] == "FINANCIAL_TABLE"]
            self.assertEqual(len(tchunks), 2)
            self.assertIn("Alice Smith", tchunks[1]["content"])
            self.assertIn("[EMPTY]", tchunks[0]["content"])

    def test_02_scanned_general_table_and_hybrid_page_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pdf_path = tmp / "scanned_and_hybrid.pdf"
            doc = pymupdf.open()

            # Page 1: Purely scanned non-financial table
            p1 = doc.new_page()
            scan_tbl_png = _render_table_png(
                [
                    ["Control", "Owner", "Cadence"],
                    ["Access", "Security", "Monthly"],
                    ["Backups", "Platform", "Weekly"],
                    ["Patches", "Infra", "Biweekly"],
                    ["Audits", "Compliance", "Annual"],
                ],
                col_xs=[60, 560, 1080],
                height=820,
            )
            p1.insert_image(pymupdf.Rect(50, 120, 550, 410), stream=scan_tbl_png)

            # Page 2: Hybrid mixed page -> top digital table + bottom scanned non-financial table image
            p2 = doc.new_page()
            p2.insert_textbox(
                pymupdf.Rect(60, 40, 540, 100),
                "Quarterly Procurement Controls\nDigital section header with native summary commentary and table below.",
            )
            _draw_digital_ruled_table(
                p2,
                top_y=115,
                col_xs=[65, 250, 410],
                right_x=530,
                rows=[
                    ["Region", "Contracts", "Compliant"],
                    ["North", "18", "Yes"],
                    ["South", "24", "Yes"],
                ],
            )
            hybrid_img_png = _render_table_png(
                [
                    ["Supplier", "Tier", "Review"],
                    ["Acme", "Primary", "Approved"],
                    ["Beacon", "Secondary", "Approved"],
                    ["Crown", "Primary", "Approved"],
                ],
                col_xs=[60, 560, 1080],
            )
            p2.insert_image(pymupdf.Rect(60, 290, 540, 540), stream=hybrid_img_png)

            doc.save(str(pdf_path))
            doc.close()

            res = run_document_pipeline(
                pdf_path,
                output_dir=tmp / "out",
                document_id="doc-hybrid-23",
            )
            p1_tables = res["pages"][0]["tables"]
            self.assertGreaterEqual(len(p1_tables), 1)
            self.assertEqual(p1_tables[0]["table_type"], "non_financial")
            self.assertEqual(p1_tables[0]["extraction_method"], "ocr_general_table")
            joined_p1 = " ".join(
                str(c.get("text") or "")
                for r in p1_tables[0]["rows"]
                for c in r["cells"].values()
            )
            self.assertIn("Monthly", joined_p1)

            p2_tables = res["pages"][1]["tables"]
            self.assertEqual(len(p2_tables), 2)
            self.assertEqual(p2_tables[0]["table_id"], "p2_table_1")
            self.assertEqual(p2_tables[1]["table_id"], "p2_table_2")
            self.assertEqual(p2_tables[0]["extraction_method"], "pymupdf_find_tables")
            self.assertEqual(p2_tables[1]["extraction_method"], "hybrid_region_general_table")

            joined_t1 = " ".join(
                str(c.get("text") or "")
                for r in p2_tables[0]["rows"]
                for c in r["cells"].values()
            )
            joined_t2 = " ".join(
                str(c.get("text") or "")
                for r in p2_tables[1]["rows"]
                for c in r["cells"].values()
            )
            self.assertIn("North", joined_t1)
            self.assertNotIn("Acme", joined_t1)
            self.assertIn("Acme", joined_t2)
            self.assertNotIn("North", joined_t2)

    def test_03_empty_and_malformed_table_validation(self):
        # Empty / all-blank grid & ragged row direct validation
        empty_check = validate_general_table(
            num_columns=3,
            rows=[{"description": "", "cells": {"1": {"text": None}, "2": {"text": None}, "3": {"text": None}}}],
            column_labels=["Col1", "Col2", "Col3"],
        )
        self.assertTrue(empty_check["is_empty_or_malformed"])
        self.assertFalse(empty_check["is_valid"])

        ragged_check = validate_general_table(
            num_columns=3,
            rows=[{"description": "A", "cells": {"1": {"text": "A"}, "2": {"text": "B"}}}],
            column_labels=["Name", "Role", "Status"],
        )
        self.assertFalse(ragged_check["is_valid"])
        self.assertEqual(ragged_check["ragged_rows"], 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pdf_path = tmp / "empty_table.pdf"
            doc = pymupdf.open()
            pg = doc.new_page()
            pg.insert_textbox(
                pymupdf.Rect(72, 40, 520, 95),
                "Appendix A Empty Schedule. No transactions or balances were recorded during the fiscal reporting period.",
            )
            # Header-only grid with whitespace-only body cells -> find_tables detects grid, extractor skips & warns
            _draw_digital_ruled_table(
                pg,
                top_y=110,
                col_xs=[72, 220, 360],
                right_x=500,
                rows=[
                    ["ColumnA", "ColumnB", "ColumnC"],
                    [" ", " ", " "],
                    [" ", " ", " "],
                ],
            )
            doc.save(str(pdf_path))
            doc.close()

            res = run_document_pipeline(pdf_path, output_dir=tmp / "out")
            self.assertEqual(len(res["pages"][0]["tables"]), 0)
            self.assertTrue(
                any("Skipped empty" in w for w in res["pages"][0]["warnings"])
            )

    def test_04_financial_pdf_regression_143_144_and_perf(self):
        self.assertTrue(FINANCIAL_PDF.is_file())
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_document_pipeline(
                FINANCIAL_PDF,
                output_dir=tmpdir,
                document_id="phase23-reg",
                pages=[143, 144],
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32.GetCurrentProcess.restype = wintypes.HANDLE
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)

        p143, p144 = res["pages"]
        self.assertEqual(len(p143["tables"]), 1)
        t143 = p143["tables"][0]
        self.assertEqual(t143["table_id"], "p143_table_1")
        self.assertEqual(t143["extraction_method"], "financial_table_pipeline")
        self.assertEqual(t143["summary"]["logical_rows"], 18)
        self.assertEqual(t143["summary"]["financial_values"], 72)
        self.assertEqual(t143["summary"]["total_note_associations"], 10)

        self.assertEqual(len(p144["tables"]), 1)
        t144 = p144["tables"][0]
        self.assertEqual(t144["table_id"], "p144_table_1")
        self.assertEqual(t144["summary"]["logical_rows"], 33)
        self.assertEqual(t144["summary"]["financial_columns"], 6)
        self.assertEqual(t144["summary"]["recovered_cells"], 29)
        self.assertEqual(t144["summary"]["recovered_descriptions"], 1)
        self.assertEqual(t144["summary"]["unrecovered_cells"], 3)

        print(
            f"\n[PHASE23_REG_PERF] pages=[143,144] elapsed_ms={elapsed_ms:.1f} "
            f"peak_rss_mb={pmc.PeakWorkingSetSize/(1024*1024):.1f}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
