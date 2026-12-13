"""Multi-label PDF page classifier using structural inspection, OCR, chart, and image signals."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Sequence

DOC_PROC_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = DOC_PROC_DIR / "tables"
if str(TABLES_DIR) not in sys.path:
    sys.path.insert(0, str(TABLES_DIR))

from note_column_detection import is_numeric_token  # noqa: E402


FINANCIAL_KEYWORD_RE = re.compile(
    r"(£m|£'000|£000|total\s+assets|total\s+liabilities|balance\s+at|"
    r"taxpayers'\s+equity|cash\s+flows|net\s+expenditure|note\s+financial)",
    re.IGNORECASE,
)


def _rect_contains(
    point_x: float,
    point_y: float,
    boxes: Sequence[Sequence[float]],
) -> bool:
    for box in boxes:
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = box
        if x1 <= point_x <= x2 and y1 <= point_y <= y2:
            return True
    return False


def _rect_overlap_fraction(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    return inter / area_a


def _detect_financial_table_signal(
    tokens: Sequence[dict[str, Any]],
    image_width: float,
    image_height: float,
    chart_bboxes: Sequence[Sequence[float]],
) -> tuple[bool, float, dict[str, Any]]:
    """Detect multi-column financial tables without misclassifying charts or footers."""
    body_numeric: list[dict[str, Any]] = []
    header_keywords = 0
    for tok in tokens:
        cx = (float(tok["left"]) + float(tok["right"])) / 2.0
        cy = (float(tok["top"]) + float(tok["bottom"])) / 2.0
        if cy < image_height * 0.08 or cy > image_height * 0.91:
            continue
        if _rect_contains(cx, cy, chart_bboxes):
            continue
        text = str(tok["text"]).strip()
        if FINANCIAL_KEYWORD_RE.search(text):
            header_keywords += 1
        # Right-side numeric values inside tabular region (skip left-side dates in narrative).
        if cx > image_width * 0.30 and is_numeric_token(text):
            body_numeric.append({"cx": cx, "cy": cy, "right": float(tok["right"]), "text": text})

    if len(body_numeric) < 6:
        return False, 0.0, {"numeric_tokens": len(body_numeric), "column_clusters": 0, "header_keywords": header_keywords}

    max_gap = max(35.0, image_width * 0.025)
    ordered = sorted(body_numeric, key=lambda item: item["right"])
    clusters: list[list[dict[str, Any]]] = [[ordered[0]]]
    for item in ordered[1:]:
        if item["right"] - clusters[-1][-1]["right"] <= max_gap:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    dense_clusters = [cl for cl in clusters if len(cl) >= 3]
    by_y: list[list[dict[str, Any]]] = []
    for item in sorted(
        [tok for cl in dense_clusters for tok in cl],
        key=lambda t: t["cy"],
    ):
        if not by_y or abs(item["cy"] - by_y[-1][0]["cy"]) > 18.0:
            by_y.append([item])
        else:
            by_y[-1].append(item)
    multi_col_rows = [row for row in by_y if len(row) >= 2]

    financial_formatted = sum(
        1
        for item in body_numeric
        if "," in item["text"] or "(" in item["text"] or len(item["text"]) <= 3
    )

    is_table = (
        len(dense_clusters) >= 2
        and len(multi_col_rows) >= 3
        and financial_formatted >= 4
    )
    conf = 0.0
    if is_table:
        conf = min(
            0.98,
            0.65
            + min(0.20, len(multi_col_rows) * 0.015)
            + (0.10 if header_keywords >= 1 else 0.0),
        )

    return is_table, round(conf, 3), {
        "numeric_tokens": len(body_numeric),
        "column_clusters": len(dense_clusters),
        "multi_column_rows": len(multi_col_rows),
        "header_keywords": header_keywords,
    }


def _detect_non_financial_table_signal(
    *,
    inspection: dict[str, Any],
    tokens: Sequence[dict[str, Any]],
    image_width: float,
    image_height: float,
    excluded_bboxes: Sequence[Sequence[float]],
) -> tuple[bool, float, dict[str, Any]]:
    """Detect structured non-financial tables using PyMuPDF hints, rules, and column alignment."""
    hints = inspection.get("table_structure_hints") or {}
    h_rules = int(hints.get("horizontal_rule_count", 0) or 0)
    v_rules = int(hints.get("vertical_rule_count", 0) or 0)
    raw_digital_candidates = hints.get("digital_table_candidates") or []

    digital_candidates = [
        cand
        for cand in raw_digital_candidates
        if cand.get("bbox")
        and not any(_rect_overlap_fraction(cand["bbox"], ex) >= 0.45 for ex in excluded_bboxes)
    ]
    if digital_candidates:
        max_rows = max(int(c.get("row_count", 0)) for c in digital_candidates)
        max_cols = max(int(c.get("col_count", 0)) for c in digital_candidates)
        conf = round(min(0.96, 0.80 + min(0.14, max_rows * 0.02)), 3)
        return True, conf, {
            "source": "pymupdf_find_tables",
            "candidate_count": len(digital_candidates),
            "max_rows": max_rows,
            "max_cols": max_cols,
            "horizontal_rules": h_rules,
            "vertical_rules": v_rules,
        }

    # Collect body tokens outside excluded chart/image zones.
    body_tokens: list[dict[str, float]] = []
    for tok in tokens:
        left = float(tok["left"])
        right = float(tok["right"])
        top = float(tok["top"])
        bottom = float(tok["bottom"])
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        if cy < image_height * 0.08 or cy > image_height * 0.91:
            continue
        if _rect_contains(cx, cy, excluded_bboxes):
            continue
        text = str(tok["text"]).strip()
        if not text:
            continue
        body_tokens.append({"left": left, "right": right, "cy": cy})

    if len(body_tokens) < 6:
        return False, 0.0, {
            "source": "aligned_cells",
            "candidate_count": 0,
            "aligned_rows": 0,
            "column_anchors": 0,
            "horizontal_rules": h_rules,
            "vertical_rules": v_rules,
        }

    # Group tokens into visual rows.
    rows: list[list[dict[str, float]]] = []
    for tok in sorted(body_tokens, key=lambda t: (t["cy"], t["left"])):
        if not rows or abs(tok["cy"] - rows[-1][0]["cy"]) > 16.0:
            rows.append([tok])
        else:
            rows[-1].append(tok)

    cell_gap_threshold = max(45.0, image_width * 0.025)
    multi_cell_rows: list[list[tuple[float, int]]] = []
    all_cell_word_counts: list[int] = []

    for row in rows:
        ordered = sorted(row, key=lambda t: t["left"])
        cells: list[list[dict[str, float]]] = [[ordered[0]]]
        for tok in ordered[1:]:
            if (tok["left"] - cells[-1][-1]["right"]) >= cell_gap_threshold:
                cells.append([tok])
            else:
                cells[-1].append(tok)
        if len(cells) >= 2:
            cell_word_counts = [len(cell) for cell in cells]
            # Filter out wide two-column prose lines with many words per cell.
            if max(cell_word_counts) <= 6 and (sum(cell_word_counts) / len(cell_word_counts)) <= 4.0:
                multi_cell_rows.append([(cell[0]["left"], len(cell)) for cell in cells])
                all_cell_word_counts.extend(cell_word_counts)

    if len(multi_cell_rows) < 3:
        return False, 0.0, {
            "source": "aligned_cells",
            "candidate_count": 0,
            "aligned_rows": len(multi_cell_rows),
            "column_anchors": 0,
            "horizontal_rules": h_rules,
            "vertical_rules": v_rules,
        }

    # Cluster cell left-edges across rows to ensure recurring vertical column structure.
    anchor_gap = max(55.0, image_width * 0.035)
    sorted_lefts = sorted(left for row in multi_cell_rows for left, _cnt in row)
    col_clusters: list[list[float]] = [[sorted_lefts[0]]]
    for lx in sorted_lefts[1:]:
        if lx - col_clusters[-1][-1] <= anchor_gap:
            col_clusters[-1].append(lx)
        else:
            col_clusters.append([lx])

    strong_col_anchors = [cl for cl in col_clusters if len(cl) >= 3]
    has_rules = (h_rules + v_rules) >= 2
    avg_words_per_cell = (
        sum(all_cell_word_counts) / len(all_cell_word_counts)
        if all_cell_word_counts
        else 99.0
    )

    is_general_table = (
        len(strong_col_anchors) >= 2
        and (
            (has_rules and len(multi_cell_rows) >= 3)
            or (len(multi_cell_rows) >= 4 and avg_words_per_cell <= 3.0)
        )
    )
    conf = 0.0
    if is_general_table:
        conf = round(
            min(
                0.92,
                0.68
                + min(0.14, len(multi_cell_rows) * 0.02)
                + (0.08 if has_rules else 0.0),
            ),
            3,
        )

    return is_general_table, conf, {
        "source": "aligned_cells",
        "candidate_count": 1 if is_general_table else 0,
        "aligned_rows": len(multi_cell_rows),
        "column_anchors": len(strong_col_anchors),
        "avg_words_per_cell": round(avg_words_per_cell, 2),
        "horizontal_rules": h_rules,
        "vertical_rules": v_rules,
    }


def classify_page(
    *,
    inspection: dict[str, Any],
    tokens: Sequence[dict[str, Any]],
    images: Sequence[dict[str, Any]],
    charts: Sequence[dict[str, Any]],
    narrative_preview: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a PDF page into multi-label types with evidence and routing metadata."""
    pixel_w = float(inspection.get("pixel_width", 2550))
    pixel_h = float(inspection.get("pixel_height", 3300))
    drawing_count = int(inspection.get("drawing_count", 0))
    requires_ocr = bool(inspection.get("requires_ocr"))
    requires_partial_ocr = bool(inspection.get("requires_partial_ocr"))
    content_mode = str(
        inspection.get("content_mode")
        or ("scanned" if requires_ocr else "digital")
    )
    chart_bboxes = [c["bbox"] for c in charts]

    meaningful_images = [
        img
        for img in images
        if int(img.get("width", 0)) >= 48 and int(img.get("height", 0)) >= 48
    ]
    image_bboxes = [img["bbox"] for img in meaningful_images]

    has_table, table_conf, table_evidence = _detect_financial_table_signal(
        tokens, pixel_w, pixel_h, chart_bboxes
    )

    # Exclude decorative/chart boxes, but do NOT blind classification to full-page scans or OCR regions.
    page_area = max(1.0, pixel_w * pixel_h)
    raster_info_by_box = {
        tuple(round(float(v), 1) for v in r["bbox"]): r
        for r in (inspection.get("raster_regions") or [])
        if r.get("bbox")
    }
    is_scanned_mode = content_mode == "scanned"
    non_text_image_bboxes = []
    for box in image_bboxes:
        key = tuple(round(float(v), 1) for v in box)
        reg = raster_info_by_box.get(key)
        is_scan_canvas = bool(is_scanned_mode and reg and float(reg.get("area_ratio", 0.0)) >= 0.20)
        is_ocr_target = bool(
            is_scan_canvas
            or (reg and reg.get("overlaps_digital_text"))
            or (requires_partial_ocr and reg and not reg.get("overlaps_digital_text") and float(reg.get("area_ratio", 0.0)) >= 0.08)
        )
        if not is_ocr_target:
            non_text_image_bboxes.append(box)

    if has_table:
        has_non_financial_table = False
        non_fin_table_conf = 0.0
        non_fin_table_evidence: dict[str, Any] = {"skipped": "classified_as_financial_table"}
    else:
        has_non_financial_table, non_fin_table_conf, non_fin_table_evidence = (
            _detect_non_financial_table_signal(
                inspection=inspection,
                tokens=tokens,
                image_width=pixel_w,
                image_height=pixel_h,
                excluded_bboxes=chart_bboxes + non_text_image_bboxes,
            )
        )

    has_image = len(meaningful_images) > 0
    has_chart = len(charts) > 0

    non_chart_words = [
        tok
        for tok in tokens
        if pixel_h * 0.07 <= ((float(tok["top"]) + float(tok["bottom"])) / 2.0) <= pixel_h * 0.90
        and not _rect_contains(
            (float(tok["left"]) + float(tok["right"])) / 2.0,
            (float(tok["top"]) + float(tok["bottom"])) / 2.0,
            chart_bboxes + non_text_image_bboxes,
        )
    ]
    alpha_words = [
        tok
        for tok in non_chart_words
        if any(ch.isalpha() for ch in str(tok["text"]))
    ]
    real_alpha_words = [
        tok
        for tok in alpha_words
        if len(re.sub(r"[^A-Za-z]", "", str(tok["text"]))) >= 2
    ]
    para_count = len(narrative_preview.get("paragraphs", [])) if narrative_preview else 0
    has_any_table = has_table or has_non_financial_table
    has_narrative = (
        (not has_any_table and len(alpha_words) >= 25)
        or (has_any_table and len(alpha_words) >= 90 and para_count >= 2)
    )

    labels: list[str] = []
    scores: dict[str, float] = {}

    if has_table:
        labels.append("FINANCIAL_TABLE")
        scores["FINANCIAL_TABLE"] = table_conf
    if has_non_financial_table:
        labels.append("NON_FINANCIAL_TABLE")
        scores["NON_FINANCIAL_TABLE"] = non_fin_table_conf
    if has_chart:
        labels.append("CHART")
        scores["CHART"] = 0.90
    if has_image:
        labels.append("IMAGE")
        scores["IMAGE"] = 0.95
    if has_narrative:
        labels.append("NARRATIVE")
        scores["NARRATIVE"] = round(min(0.96, 0.65 + min(0.30, len(alpha_words) / 400.0)), 3)

    base_content_label_count = len(labels)

    # Identify blank or purely decorative pages explicitly rather than falling back to UNKNOWN.
    is_blank_page = False
    is_decorative_page = False
    if not has_any_table and not has_chart and not has_narrative:
        if len(real_alpha_words) <= 1 and not has_image and drawing_count <= 25:
            is_blank_page = True
            labels = ["BLANK"]
            scores["BLANK"] = 0.96 if drawing_count == 0 else 0.92
        elif len(real_alpha_words) <= 2 and (has_image or drawing_count > 25):
            is_decorative_page = True
            if "DECORATIVE" not in labels:
                labels.append("DECORATIVE")
            scores["DECORATIVE"] = 0.88 if has_image else 0.85

    if requires_partial_ocr and "HYBRID_MIXED" not in labels:
        labels.append("HYBRID_MIXED")

    if base_content_label_count >= 2 and "MIXED" not in labels:
        labels.append("MIXED")

    if not labels:
        labels = ["UNKNOWN"]
        primary_label = "UNKNOWN"
        overall_conf = 0.30
    else:
        ranked_labels = [
            lbl for lbl in labels if lbl not in {"MIXED", "HYBRID_MIXED"}
        ]
        if ranked_labels:
            primary_label = max(
                ranked_labels,
                key=lambda lbl: scores.get(lbl, 0.0),
            )
            overall_conf = round(max(scores.values()), 3)
        else:
            primary_label = labels[0]
            overall_conf = 0.80

    if is_blank_page:
        text_strategy = "skip_blank"
    elif requires_partial_ocr:
        text_strategy = "hybrid_native_plus_region_ocr"
    elif not requires_ocr:
        text_strategy = "native_pymupdf"
    else:
        text_strategy = "full_page_ocr"

    if has_table:
        table_strategy = (
            "digital_financial_table_candidate"
            if not requires_ocr and (inspection.get("table_structure_hints") or {}).get("digital_table_candidates")
            else "financial_table_pipeline"
        )
    elif has_non_financial_table:
        table_strategy = (
            "digital_table_candidate"
            if non_fin_table_evidence.get("source") == "pymupdf_find_tables"
            else "general_table_candidate"
        )
    else:
        table_strategy = "none"

    routing = {
        "page_content_mode": content_mode,
        "text_strategy": text_strategy,
        "table_strategy": table_strategy,
        "hybrid_ocr_needed": requires_partial_ocr,
        "ocr_regions": list(inspection.get("ocr_regions") or []),
        "table_render_needed": bool(has_table),
        "skip_extraction": bool(is_blank_page),
        "is_blank": is_blank_page,
        "is_decorative": is_decorative_page,
    }

    return {
        "labels": labels,
        "primary_label": primary_label,
        "confidence": overall_conf,
        "routing": routing,
        "evidence": {
            "financial_table": table_evidence,
            "non_financial_table": non_fin_table_evidence,
            "chart_count": len(charts),
            "meaningful_image_count": len(meaningful_images),
            "alpha_word_count": len(alpha_words),
            "real_alpha_word_count": len(real_alpha_words),
            "requires_ocr": requires_ocr,
            "requires_partial_ocr": requires_partial_ocr,
            "content_mode": content_mode,
            "digital_text_ratio": float(inspection.get("digital_text_ratio", 0.0)),
            "image_area_ratio": float(inspection.get("image_area_ratio", 0.0)),
            "drawing_count": drawing_count,
            "routing": routing,
        },
    }
