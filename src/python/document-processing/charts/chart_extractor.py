"""Chart detection and MVP metadata/crop extraction for PDF pages."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image


FIGURE_CAPTION_RE = re.compile(r"^\s*(Figure|Chart|Graph)\s+(\d+)\b", re.IGNORECASE)


def _find_shaded_panels(
    cv_img: np.ndarray,
    caption_y: float,
    min_width: int = 500,
    min_height: int = 220,
) -> list[tuple[int, int, int, int]]:
    """Find large rectangular chart containers near or enclosing a Figure caption."""
    img_h, img_w = cv_img.shape[:2]
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    # Detect both thin bordered rectangles and lightly shaded gray chart panels (<246).
    mask = ((gray >= 180) & (gray <= 246)).astype(np.uint8) * 255
    edges = cv2.Canny(gray, 40, 120)
    combined = cv2.bitwise_or(mask, edges)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < min_width or h < min_height:
            continue
        if w > img_w * 0.96 and h > img_h * 0.90:
            continue
        # Panel either wraps the caption or begins shortly below the caption.
        if (y - 30 <= caption_y <= y + h * 0.45) or (0 <= y - caption_y <= 140):
            boxes.append((x, y, x + w, y + h))

    return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)


def _locate_chart_candidates(
    ocr_words: Sequence[dict[str, Any]],
    image_width: int,
    image_height: int,
    cv_img: np.ndarray,
) -> list[dict[str, Any]]:
    """Locate chart regions anchored by 'Figure N:' / 'Chart N:' headings."""
    lines_by_key: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for w in ocr_words:
        lines_by_key.setdefault((w["block_num"], w["par_num"], w["line_num"]), []).append(w)

    caption_lines: list[dict[str, Any]] = []
    for key, line_words in sorted(lines_by_key.items()):
        ordered = sorted(line_words, key=lambda item: item["left"])
        text = " ".join(item["text"] for item in ordered).strip()
        if FIGURE_CAPTION_RE.match(text):
            # Ignore body prose references like "Figure 6 shows..." (usually followed by lowercase verb).
            if re.match(r"^(?:Figure|Chart|Graph)\s+\d+\s+(?:shows|illustrates|summarises|above|below)\b", text, re.I):
                continue
            caption_lines.append(
                {
                    "text": text,
                    "x1": min(w["left"] for w in ordered),
                    "y1": min(w["top"] for w in ordered),
                    "x2": max(w["right"] for w in ordered),
                    "y2": max(w["bottom"] for w in ordered),
                    "confidence": sum(w["confidence"] for w in ordered) / len(ordered),
                }
            )

    if not caption_lines:
        return []

    charts: list[dict[str, Any]] = []
    for idx, cap in enumerate(caption_lines):
        next_cap_y = (
            caption_lines[idx + 1]["y1"] - 20
            if idx + 1 < len(caption_lines)
            else int(image_height * 0.90)
        )
        panels = _find_shaded_panels(cv_img, cap["y1"])
        # Filter panel so it stays above the next figure caption.
        valid_panels = [p for p in panels if p[1] < next_cap_y and (p[3] - p[1]) <= image_height * 0.65]
        if valid_panels:
            px1, py1, px2, py2 = valid_panels[0]
            bbox = (
                max(0, min(px1, cap["x1"] - 20)),
                max(0, min(py1, cap["y1"] - 20)),
                min(image_width, max(px2, cap["x2"] + 40)),
                min(image_height, min(py2, next_cap_y)),
            )
        else:
            bbox = (
                max(0, cap["x1"] - 40),
                max(0, cap["y1"] - 20),
                min(image_width, int(image_width * 0.90)),
                min(image_height, min(cap["y2"] + int(image_height * 0.34), next_cap_y)),
            )
        charts.append({"caption": cap, "bbox": bbox})

    return charts


def extract_page_charts(
    page_image: Image.Image,
    page_number: int,
    *,
    ocr_words_psm3: Sequence[dict[str, Any]],
    output_dir: Path,
    source_document: str,
) -> list[dict[str, Any]]:
    """Detect charts on a page, extract visible labels/axes/legends, and preserve cropped PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cv_img = cv2.cvtColor(np.array(page_image), cv2.COLOR_RGB2BGR)
    candidates = _locate_chart_candidates(
        ocr_words_psm3, page_image.width, page_image.height, cv_img
    )
    if not candidates:
        return []

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates, start=1):
        cap = item["caption"]
        x1, y1, x2, y2 = item["bbox"]
        if x2 - x1 < 100 or y2 - y1 < 100:
            continue

        chart_crop = page_image.crop((x1, y1, x2, y2))
        chart_filename = f"page_{page_number:03d}_chart_{idx:02d}.png"
        chart_path = (output_dir / chart_filename).resolve()
        chart_crop.save(str(chart_path), format="PNG")

        # Collect OCR tokens inside chart bbox.
        inner_words = [
            w
            for w in ocr_words_psm3
            if x1 <= ((w["left"] + w["right"]) / 2.0) <= x2
            and y1 <= ((w["top"] + w["bottom"]) / 2.0) <= y2
        ]
        # Exclude caption line itself when parsing inner axis/legend/data labels.
        plot_words = [w for w in inner_words if w["top"] > cap["y2"] + 4]

        axis_labels: list[str] = []
        data_labels: list[str] = []
        legend_items: list[str] = []
        text_lines: list[str] = []

        by_line: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
        for w in plot_words:
            by_line.setdefault((w["block_num"], w["par_num"], w["line_num"]), []).append(w)

        plot_h = max(1, y2 - cap["y2"])
        for _key, lwords in sorted(by_line.items(), key=lambda kv: min(i["top"] for i in kv[1])):
            ordered = sorted(lwords, key=lambda i: i["left"])
            ltext = " ".join(i["text"] for i in ordered).strip()
            if not ltext:
                continue
            text_lines.append(ltext)
            cy = sum(i["top"] + i["height"] / 2.0 for i in ordered) / len(ordered)
            cx_left = ordered[0]["left"]

            # Bottom legend row or percentage axis.
            if re.fullmatch(r"[\d,.]+%?", ltext) or all(
                re.fullmatch(r"[\d,().£%+\-]+", tok["text"]) for tok in ordered
            ):
                if cx_left < x1 + (x2 - x1) * 0.18:
                    axis_labels.extend(tok["text"] for tok in ordered)
                else:
                    data_labels.extend(tok["text"] for tok in ordered)
            elif cy > cap["y2"] + plot_h * 0.78 and len(ltext) <= 90:
                legend_items.append(ltext)
            elif cy > cap["y2"] + plot_h * 0.65 and re.search(r"\b20\d{2}\b", ltext):
                axis_labels.append(ltext)

        confs = [float(w["confidence"]) for w in inner_words if w["confidence"] > 0]
        avg_conf = round(sum(confs) / len(confs), 2) if confs else round(cap["confidence"], 2)

        results.append(
            {
                "chart_id": f"p{page_number}_chart_{idx}",
                "page_number": page_number,
                "bbox": [x1, y1, x2, y2],
                "title": cap["text"],
                "axis_labels": axis_labels,
                "legend_items": legend_items,
                "data_labels": data_labels,
                "raw_text": "\n".join(text_lines),
                "source_document": source_document,
                "image_path": str(chart_path),
                "extraction_method": "chart_caption_region_ocr",
                "confidence": avg_conf,
                "needs_review": True,
                "review_reason": "Visual chart series values require manual verification; chart PNG and visible labels preserved.",
            }
        )

    return results
