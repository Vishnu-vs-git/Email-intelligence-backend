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
            # Exclude bare 4-digit years alone unless accompanied by real amounts,
            # though columns with 3+ numbers on aligned rows are kept.
            body_numeric.append({"cx": cx, "cy": cy, "right": float(tok["right"]), "text": text})

    if len(body_numeric) < 6:
        return False, 0.0, {"numeric_tokens": len(body_numeric), "column_clusters": 0, "header_keywords": header_keywords}

    # Cluster right-aligned numeric values by right edge.
    max_gap = max(35.0, image_width * 0.025)
    ordered = sorted(body_numeric, key=lambda item: item["right"])
    clusters: list[list[dict[str, Any]]] = [[ordered[0]]]
    for item in ordered[1:]:
        if item["right"] - clusters[-1][-1]["right"] <= max_gap:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    dense_clusters = [cl for cl in clusters if len(cl) >= 3]
    # Check how many rows share 2+ right-side numeric tokens.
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

    # Guard against prose containing isolated 4-digit years: require multi-row comma/parenthesis/currency
    # or >= 3 dense numeric columns / currency keywords.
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


def classify_page(
    *,
    inspection: dict[str, Any],
    tokens: Sequence[dict[str, Any]],
    images: Sequence[dict[str, Any]],
    charts: Sequence[dict[str, Any]],
    narrative_preview: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a PDF page into one or more labels with evidence and confidence."""
    pixel_w = float(inspection.get("pixel_width", 2550))
    pixel_h = float(inspection.get("pixel_height", 3300))
    chart_bboxes = [c["bbox"] for c in charts]

    has_table, table_conf, table_evidence = _detect_financial_table_signal(
        tokens, pixel_w, pixel_h, chart_bboxes
    )

    meaningful_images = [
        img
        for img in images
        if int(img.get("width", 0)) >= 48 and int(img.get("height", 0)) >= 48
    ]
    has_image = len(meaningful_images) > 0
    has_chart = len(charts) > 0

    # Narrative evidence: blocks/words outside chart and image boxes and footers.
    image_bboxes = [img["bbox"] for img in meaningful_images]
    non_chart_words = [
        tok
        for tok in tokens
        if pixel_h * 0.07 <= ((float(tok["top"]) + float(tok["bottom"])) / 2.0) <= pixel_h * 0.90
        and not _rect_contains(
            (float(tok["left"]) + float(tok["right"])) / 2.0,
            (float(tok["top"]) + float(tok["bottom"])) / 2.0,
            chart_bboxes + image_bboxes,
        )
    ]
    alpha_words = [
        tok
        for tok in non_chart_words
        if any(ch.isalpha() for ch in str(tok["text"]))
    ]
    para_count = len(narrative_preview.get("paragraphs", [])) if narrative_preview else 0
    has_narrative = (
        (not has_table and len(alpha_words) >= 25)
        or (has_table and len(alpha_words) >= 90 and para_count >= 2)
    )

    labels: list[str] = []
    scores: dict[str, float] = {}

    if has_table:
        labels.append("FINANCIAL_TABLE")
        scores["FINANCIAL_TABLE"] = table_conf
    if has_chart:
        labels.append("CHART")
        scores["CHART"] = 0.90
    if has_image:
        labels.append("IMAGE")
        scores["IMAGE"] = 0.95
    if has_narrative:
        labels.append("NARRATIVE")
        scores["NARRATIVE"] = round(min(0.96, 0.65 + min(0.30, len(alpha_words) / 400.0)), 3)

    if len(labels) >= 2:
        labels.append("MIXED")

    if not labels:
        labels = ["UNKNOWN"]
        primary_label = "UNKNOWN"
        overall_conf = 0.30
    else:
        primary_label = max(
            [lbl for lbl in labels if lbl != "MIXED"],
            key=lambda lbl: scores.get(lbl, 0.0),
        )
        overall_conf = round(max(scores.values()), 3)

    return {
        "labels": labels,
        "primary_label": primary_label,
        "confidence": overall_conf,
        "evidence": {
            "financial_table": table_evidence,
            "chart_count": len(charts),
            "meaningful_image_count": len(meaningful_images),
            "alpha_word_count": len(alpha_words),
            "requires_ocr": bool(inspection.get("requires_ocr")),
            "drawing_count": int(inspection.get("drawing_count", 0)),
        },
    }
