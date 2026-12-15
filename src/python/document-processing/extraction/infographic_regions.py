"""Targeted OCR for repeated vector KPI cards and circular value badges."""

from __future__ import annotations

from typing import Any

import pymupdf
from PIL import Image, ImageEnhance, ImageOps

from extraction.narrative_extractor import _run_tesseract_pass


def _display_box(rect: Any, page: pymupdf.Page, scale: float) -> tuple[float, float, float, float]:
    box = pymupdf.Rect(rect)
    if int(page.rotation or 0) % 360:
        box = box * page.rotation_matrix
    return (box.x0 * scale, box.y0 * scale, box.x1 * scale, box.y1 * scale)


def _drawing_boxes(page: pymupdf.Page, scale: float) -> list[tuple[float, float, float, float]]:
    boxes: dict[tuple[int, int, int, int], tuple[float, float, float, float]] = {}
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None or drawing.get("fill") is None:
            continue
        box = _display_box(rect, page, scale)
        key = tuple(round(v / scale) for v in box)
        boxes.setdefault(key, box)
    return list(boxes.values())


def extract_vector_kpi_tokens(
    page: pymupdf.Page, image: Image.Image, *, dpi: int
) -> list[dict[str, Any]]:
    """OCR repeated KPI cards and paired circular badges at their native vector bounds."""
    scale = dpi / 72.0
    boxes = _drawing_boxes(page, scale)
    label_boxes: list[tuple[float, float, float, float]] = []
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None or drawing.get("fill") is not None:
            continue
        box = _display_box(rect, page, scale)
        width, height = (box[2] - box[0]) / scale, (box[3] - box[1]) / scale
        if 100 <= width <= 155 and 20 <= height <= 110 and box[0] / scale < 220:
            label_boxes.append(box)
    card_boxes = []
    badge_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        width, height = (x2 - x1) / scale, (y2 - y1) / scale
        if 35 <= width <= 85 and 75 <= height <= 150 and width / height < 0.85:
            card_boxes.append(box)
        if 45 <= width <= 75 and 45 <= height <= 75 and 0.85 <= width / height <= 1.15:
            badge_boxes.append(box)

    # Filled page decoration often contains isolated circles. Paired/repeated shapes
    # are the useful signal that a page uses a KPI badge layout.
    badge_boxes = [
        b for b in badge_boxes
        if any(
            other is not b
            and abs(((b[1] + b[3]) - (other[1] + other[3])) / 2) <= scale * 8
            and scale * 70 <= abs(((b[0] + b[2]) - (other[0] + other[2])) / 2) <= scale * 100
            for other in badge_boxes
        )
    ]
    regions: list[tuple[str, tuple[float, float, float, float]]] = []
    if len(card_boxes) >= 4:
        regions.extend(("kpi_card", b) for b in card_boxes)
    if len(badge_boxes) >= 2:
        regions.extend(("kpi_badge", b) for b in badge_boxes)

    results: list[dict[str, Any]] = []
    for region_index, (kind, (x1, y1, x2, y2)) in enumerate(regions):
        width, height = x2 - x1, y2 - y1
        pad = round(5 * scale)
        left, top = max(0, round(x1) - pad), max(0, round(y1) - pad)
        right, bottom = min(image.width, round(x2) + pad), min(image.height, round(y2) + pad)
        crop = image.crop((left, top, right, bottom))
        text_origin_x, text_origin_y = float(left), float(top)
        if kind == "kpi_badge":
            # Restrict OCR to the value glyphs. A full badge crop otherwise favors
            # the large period heading immediately above it.
            crop_left = round(crop.width * 0.12)
            crop_top = round(crop.height * 0.31)
            crop = crop.crop((
                crop_left, crop_top,
                round(crop.width * 0.88), round(crop.height * 0.70),
            ))
            text_origin_x += crop_left
            text_origin_y += crop_top
        crop = ImageOps.grayscale(crop)
        crop = ImageEnhance.Contrast(crop).enhance(3.0)
        crop = crop.resize((crop.width * 2, crop.height * 2))
        crop = ImageOps.expand(crop, border=18, fill=255)
        if kind == "kpi_badge":
            words, _confidence = _run_tesseract_pass(
                crop, 10, "tesseract_vector_badge_psm10",
                whitelist="0123456789.%+-",
            )
        else:
            words, _confidence = _run_tesseract_pass(crop, 11, "tesseract_vector_card_psm11")
            numeric_words, _ = _run_tesseract_pass(
                crop, 6, "tesseract_vector_card_numeric_psm6",
                whitelist="0123456789.,%+-£�bnBN",
            )
            # Prefer constrained, confident figures. If that pass cannot score a
            # glyph (common for the pound sign), retain the full-alphabet pass.
            def overlaps(a: dict[str, Any], b: dict[str, Any]) -> bool:
                ix = max(0, min(a["right"], b["right"]) - max(a["left"], b["left"]))
                iy = max(0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]))
                return ix * iy >= 0.25 * max(1, min(a["width"] * a["height"], b["width"] * b["height"]))

            strong_numeric = [w for w in numeric_words if float(w.get("confidence", 0)) > 0]
            normal_numeric = [w for w in words if any(ch.isdigit() for ch in str(w.get("text", "")))]
            words = [w for w in words if not any(ch.isdigit() for ch in str(w.get("text", "")))]
            words.extend(strong_numeric)
            words.extend(
                w for w in normal_numeric
                if not any(overlaps(w, strong) for strong in strong_numeric)
            )
            words.extend(
                w for w in numeric_words
                if float(w.get("confidence", 0)) <= 0
                and not any(overlaps(w, candidate) for candidate in normal_numeric + strong_numeric)
            )
        crop_scale = 2.0
        for word in words:
            word = dict(word)
            word["left"] = round(word["left"] / crop_scale - 9 + text_origin_x)
            word["right"] = round(word["right"] / crop_scale - 9 + text_origin_x)
            word["top"] = round(word["top"] / crop_scale - 9 + text_origin_y)
            word["bottom"] = round(word["bottom"] / crop_scale - 9 + text_origin_y)
            word.update({
                "visual_region_id": f"{kind}_{region_index}",
                "visual_region_kind": kind,
                "visual_region_bbox": [round(x1), round(y1), round(x2), round(y2)],
            })
            results.append(word)
        if kind == "kpi_badge":
            center_y_pt = (y1 + y2) / (2 * scale)
            possible_labels = [
                box for box in label_boxes
                if box[2] <= x1 + scale * 6
                and abs(((box[1] + box[3]) / (2 * scale)) - center_y_pt) <= 22
            ]
            if possible_labels:
                label_box = min(
                    possible_labels,
                    key=lambda b: abs(((b[1] + b[3]) / (2 * scale)) - center_y_pt),
                )
                lx1, ly1, lx2, ly2 = label_box
                label_left, label_top = max(0, round(lx1 - 3 * scale)), max(0, round(ly1 - 3 * scale))
                label_right, label_bottom = min(image.width, round(lx2 + 3 * scale)), min(image.height, round(ly2 + 3 * scale))
                label_crop = image.crop((label_left, label_top, label_right, label_bottom))
                label_crop = ImageOps.grayscale(label_crop)
                label_crop = ImageEnhance.Contrast(label_crop).enhance(2.0)
                label_crop = label_crop.resize((label_crop.width * 2, label_crop.height * 2))
                label_crop = ImageOps.expand(label_crop, border=18, fill=255)
                label_words, _ = _run_tesseract_pass(label_crop, 11, "tesseract_vector_label_psm11")
                for label_word in label_words:
                    label_word = dict(label_word)
                    label_word["left"] = round(label_word["left"] / 2 - 9 + label_left)
                    label_word["right"] = round(label_word["right"] / 2 - 9 + label_left)
                    label_word["top"] = round(label_word["top"] / 2 - 9 + label_top)
                    label_word["bottom"] = round(label_word["bottom"] / 2 - 9 + label_top)
                    label_word.update({
                        "visual_region_id": f"{kind}_{region_index}",
                        "visual_region_kind": kind,
                        "visual_region_bbox": [round(x1), round(y1), round(x2), round(y2)],
                        "visual_label": True,
                    })
                    results.append(label_word)
    return results
