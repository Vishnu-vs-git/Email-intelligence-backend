"""Narrative text extraction supporting digital PyMuPDF, hybrid region OCR, and orientation recovery."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Sequence

import pymupdf
import pytesseract
import numpy as np
from PIL import Image
from PIL import ImageOps
from pytesseract import Output

DOC_PROC_DIR = Path(__file__).resolve().parent.parent
if str(DOC_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(DOC_PROC_DIR))

from ocr.preprocess_page import (  # noqa: E402
    deskew_image,
    estimate_skew_angle,
    foreground_ink_ratio,
    preprocess_for_ocr,
)


DEFAULT_TESSERACT_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
RENDER_DPI = 300
PDF_TO_PX = RENDER_DPI / 72.0
SELECTIVE_PREPROCESS_CONF_THRESHOLD = 75.0
MIN_OSD_CONFIDENCE = 2.0


def _ensure_tesseract() -> None:
    if DEFAULT_TESSERACT_EXE.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(DEFAULT_TESSERACT_EXE)


def _rect_intersects(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    margin: float = 4.0,
) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1 - margin)
    iy1 = max(ay1, by1 - margin)
    ix2 = min(ax2, bx2 + margin)
    iy2 = min(ay2, by2 + margin)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter_area = (ix2 - ix1) * (iy2 - iy1)
    a_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    return (inter_area / a_area) >= 0.35


def pdf_rect_to_display_bbox(
    bbox: Sequence[float],
    page: pymupdf.Page,
    scale: float,
) -> tuple[float, float, float, float]:
    """Convert unrotated PyMuPDF page coordinates into rotated display pixels."""
    rect = pymupdf.Rect(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if int(page.rotation or 0) % 360 != 0:
        rect = rect * page.rotation_matrix
    return (
        round(float(rect.x0) * scale, 1),
        round(float(rect.y0) * scale, 1),
        round(float(rect.x1) * scale, 1),
        round(float(rect.y1) * scale, 1),
    )


def rotate_pixel_bbox(
    bbox: Sequence[float],
    clockwise_deg: int,
    img_width: float,
    img_height: float,
) -> list[float]:
    """Transform a pixel bounding box when its parent image rotates clockwise by 90/180/270."""
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    rot = clockwise_deg % 360
    if rot == 90:
        nx1, ny1, nx2, ny2 = img_height - y2, x1, img_height - y1, x2
    elif rot == 180:
        nx1, ny1, nx2, ny2 = img_width - x2, img_height - y2, img_width - x1, img_height - y1
    elif rot == 270:
        nx1, ny1, nx2, ny2 = y1, img_width - x2, y2, img_width - x1
    else:
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
    return [
        round(min(nx1, nx2), 1),
        round(min(ny1, ny2), 1),
        round(max(nx1, nx2), 1),
        round(max(ny1, ny2), 1),
    ]


def _detect_osd_rotation(
    image: Image.Image,
    *,
    min_confidence: float = MIN_OSD_CONFIDENCE,
) -> tuple[int, float]:
    """Detect clockwise degrees (0, 90, 180, 270) needed when scanned text is sideways/inverted."""
    _ensure_tesseract()
    if foreground_ink_ratio(image) < 0.002:
        return 0, 0.0
    try:
        osd = pytesseract.image_to_osd(image, output_type=Output.DICT)
        rotate = int(osd.get("rotate", 0) or 0)
        conf = float(osd.get("orientation_conf", 0.0) or 0.0)
        if rotate in {90, 180, 270} and conf >= min_confidence:
            return rotate, conf
        return 0, conf
    except Exception:
        return 0, 0.0


def normalize_page_orientation_and_skew(
    image: Image.Image,
    *,
    allow_osd: bool = True,
    allow_deskew: bool = True,
    min_osd_confidence: float = MIN_OSD_CONFIDENCE,
) -> tuple[Image.Image, int, float, dict[str, Any]]:
    """Detect and normalize visual 90/180/270 orientation and small-angle skew on one image."""
    working = image.convert("RGB")
    applied_rotation = 0
    osd_conf = 0.0

    if allow_osd:
        osd_rot, osd_conf = _detect_osd_rotation(working, min_confidence=min_osd_confidence)
        if osd_rot in {90, 180, 270}:
            working = working.rotate(-osd_rot, expand=True)
            applied_rotation = osd_rot

    skew_angle = 0.0
    skew_meta: dict[str, Any] = {"reason": "skipped"}
    if allow_deskew:
        skew_angle, skew_meta = estimate_skew_angle(working)
        if abs(skew_angle) >= 0.6:
            working = deskew_image(working, skew_angle)

    return working, applied_rotation, skew_angle, {
        "osd_rotation": applied_rotation,
        "osd_confidence": round(osd_conf, 2),
        "skew_angle": skew_angle,
        "skew_details": skew_meta,
    }


def render_page_image(page: pymupdf.Page, dpi: int = RENDER_DPI) -> Image.Image:
    """Render a PyMuPDF page cleanly (PyMuPDF automatically applies page.rotation)."""
    scale = dpi / 72.0
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def _run_tesseract_psm3_pass(image: Image.Image) -> tuple[list[dict[str, Any]], float]:
    return _run_tesseract_pass(image, 3, "tesseract_psm3")


def _run_tesseract_pass(
    image: Image.Image, psm: int, source: str, *, whitelist: str | None = None
) -> tuple[list[dict[str, Any]], float]:
    _ensure_tesseract()
    config = f"--psm {psm}"
    if whitelist:
        config += f" -c tessedit_char_whitelist={whitelist}"
    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config=config,
        output_type=Output.DICT,
    )
    words: list[dict[str, Any]] = []
    confs: list[float] = []
    n = len(data["text"])
    for idx in range(n):
        text = str(data["text"][idx]).strip()
        if not text:
            continue
        conf = float(data["conf"][idx])
        if conf < 0:
            continue
        left = int(data["left"][idx])
        top = int(data["top"][idx])
        width = int(data["width"][idx])
        height = int(data["height"][idx])
        if width <= 0 or height <= 0:
            continue
        confs.append(conf)
        words.append(
            {
                "text": text,
                "left": left,
                "top": top,
                "right": left + width,
                "bottom": top + height,
                "width": width,
                "height": height,
                "confidence": round(conf, 2),
                "block_num": int(data["block_num"][idx]),
                "par_num": int(data["par_num"][idx]),
                "line_num": int(data["line_num"][idx]),
                "word_num": int(data["word_num"][idx]),
                "source": source,
            }
        )

    mean_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    return words, mean_conf


def _has_dark_colored_visual_regions(image: Image.Image) -> bool:
    """Recognize pages with dark saturated cards where high-confidence prose OCR can miss figures."""
    hsv = image.convert("HSV")
    saturation = np.asarray(hsv.getchannel("S"))
    value = np.asarray(hsv.getchannel("V"))
    colored_dark_fraction = np.logical_and.reduce(
        (saturation >= 38, value >= 18, value <= 185)
    ).mean()
    return float(colored_dark_fraction) >= 0.015


def _merge_ocr_words(
    primary: Sequence[dict[str, Any]], candidates: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Keep PSM 3 ordering and add non-overlapping recovered words with source provenance."""
    merged = [dict(word) for word in primary]
    for candidate in candidates:
        box = tuple(float(candidate[k]) for k in ("left", "top", "right", "bottom"))
        consumed = False
        for idx, existing in enumerate(merged):
            existing_box = tuple(float(existing[k]) for k in ("left", "top", "right", "bottom"))
            overlaps = _rect_intersects(box, existing_box, margin=1.0) or _rect_intersects(
                existing_box, box, margin=1.0
            )
            if not overlaps:
                continue
            same_text = re.sub(r"\W", "", str(existing["text"])).casefold() == re.sub(
                r"\W", "", str(candidate["text"])
            ).casefold()
            cand_conf = float(candidate.get("confidence", 0))
            old_conf = float(existing.get("confidence", 0))
            if cand_conf > old_conf + (0.0 if same_text else 5.0):
                merged[idx] = dict(candidate)
            # Overlapping alternatives represent the same printed area. Keep the
            # stronger recognition when clear; never append duplicate figures/words.
            consumed = True
            break
        if not consumed:
            merged.append(dict(candidate))
    return merged


def run_ocr_with_fallback_detailed(
    image: Image.Image,
    *,
    auto_rotate: bool = False,
    auto_deskew: bool = False,
    selective_preprocess: bool = True,
) -> tuple[list[dict[str, Any]], float, int, dict[str, Any]]:
    """Use PSM 3 first, then sparse/Otsu OCR only when numeric or layout evidence is weak."""
    words, confidence, rotation, details = run_ocr_psm3_detailed(
        image,
        auto_rotate=auto_rotate,
        auto_deskew=auto_deskew,
        selective_preprocess=selective_preprocess,
    )
    numeric_count = sum(bool(re.search(r"\d", str(w["text"]))) for w in words)
    # The numeric gate catches infographic pages whose prose OCR confidence looks healthy.
    card_like = _has_dark_colored_visual_regions(image)
    should_recover = (
        (0 < len(words) < 8 and confidence < 60.0)
        or (numeric_count < 2 and card_like)
    )
    recovered: list[dict[str, Any]] = []
    methods: list[str] = ["psm3"]
    if should_recover:
        sparse, _ = _run_tesseract_pass(image, 11, "tesseract_psm11")
        strong_text_primary = len(words) >= 8 and confidence >= 80.0
        if strong_text_primary:
            sparse = [w for w in sparse if re.search(r"\d|[£$€%]", str(w["text"]))]
        recovered = _merge_ocr_words(recovered, sparse)
        methods.append("psm11")
        from ocr.preprocess_page import binarize_otsu, pil_to_cv2, to_grayscale, cv2_to_pil

        gray = to_grayscale(pil_to_cv2(image))
        otsu = cv2_to_pil(binarize_otsu(gray))
        otsu_words, _ = _run_tesseract_pass(otsu, 6, "tesseract_psm6_otsu")
        if strong_text_primary:
            otsu_words = [w for w in otsu_words if re.search(r"\d|[£$€%]", str(w["text"]))]
        recovered = _merge_ocr_words(recovered, otsu_words)
        methods.append("psm6_otsu")

        # White lettering on dark cards becomes dark foreground after inversion.
        inverted = ImageOps.invert(otsu.convert("RGB"))
        contrast_words, _ = _run_tesseract_pass(inverted, 11, "tesseract_psm11_otsu_inverted")
        if strong_text_primary:
            contrast_words = [w for w in contrast_words if re.search(r"\d|[£$€%]", str(w["text"]))]
        recovered = _merge_ocr_words(recovered, contrast_words)
        methods.append("psm11_otsu_inverted")

        words = _merge_ocr_words(words, recovered)
        details = {
            **details,
            "fallback_methods": methods[1:],
            "fallback_word_count": len(recovered),
            "numeric_count_before": numeric_count,
            "numeric_count_after": sum(bool(re.search(r"\d", str(w["text"]))) for w in words),
        }
        confs = [float(w["confidence"]) for w in words if float(w.get("confidence", 0)) > 0]
        confidence = round(sum(confs) / len(confs), 2) if confs else confidence
    return words, confidence, rotation, details


def _alpha_char_count(words: Sequence[dict[str, Any]]) -> int:
    return sum(sum(1 for ch in str(w["text"]) if ch.isalnum()) for w in words)


def run_ocr_psm3_detailed(
    image: Image.Image,
    *,
    auto_rotate: bool = False,
    auto_deskew: bool = False,
    selective_preprocess: bool = True,
) -> tuple[list[dict[str, Any]], float, int, dict[str, Any]]:
    """Run layout-aware OCR with optional orientation/skew normalization and selective preprocessing."""
    applied_rotation = 0
    skew_angle = 0.0
    working_image = image.convert("RGB")

    if auto_rotate or auto_deskew:
        working_image, applied_rotation, skew_angle, _ = normalize_page_orientation_and_skew(
            working_image,
            allow_osd=auto_rotate,
            allow_deskew=auto_deskew,
        )

    raw_words, raw_conf = _run_tesseract_psm3_pass(working_image)
    raw_alpha = _alpha_char_count(raw_words)

    best_words = raw_words
    best_conf = raw_conf
    best_alpha = raw_alpha
    selected_mode = "raw_rgb"

    ink_ratio = foreground_ink_ratio(working_image)
    needs_retry = selective_preprocess and ink_ratio >= 0.002 and (
        raw_conf < SELECTIVE_PREPROCESS_CONF_THRESHOLD
        or (len(raw_words) <= 4 and ink_ratio >= 0.005)
    )

    if needs_retry:
        # Try fast median-denoised grayscale first; escalate only if text structure is present.
        for idx, mode in enumerate(("grayscale_denoise", "clahe_adaptive")):
            if idx > 0 and best_alpha < 8 and raw_alpha < 8:
                break
            prep_img = preprocess_for_ocr(working_image, mode=mode)
            cand_words, cand_conf = _run_tesseract_psm3_pass(prep_img)
            cand_alpha = _alpha_char_count(cand_words)

            improved_conf = cand_conf > best_conf + 2.0 and cand_alpha >= max(1, int(best_alpha * 0.85))
            improved_yield = len(best_words) <= 4 and cand_alpha > best_alpha and cand_conf >= 35.0
            if improved_conf or improved_yield:
                best_words = cand_words
                best_conf = cand_conf
                best_alpha = cand_alpha
                selected_mode = mode
            if best_conf >= 82.0 and best_alpha >= 10:
                break

    details = {
        "preprocessing": selected_mode,
        "raw_confidence": raw_conf,
        "selected_confidence": best_conf,
        "raw_word_count": len(raw_words),
        "selected_word_count": len(best_words),
        "skew_angle": skew_angle,
    }
    return best_words, best_conf, applied_rotation, details


def run_ocr_psm3(
    image: Image.Image,
    *,
    auto_rotate: bool = False,
    auto_deskew: bool = False,
    selective_preprocess: bool = True,
) -> tuple[list[dict[str, Any]], float, int]:
    """Run Tesseract PSM 3 layout-aware OCR returning raw word dicts, mean confidence, and rotation."""
    words, mean_conf, applied_rotation, _details = run_ocr_psm3_detailed(
        image,
        auto_rotate=auto_rotate,
        auto_deskew=auto_deskew,
        selective_preprocess=selective_preprocess,
    )
    return words, mean_conf, applied_rotation


def run_hybrid_region_ocr(
    page_image: Image.Image,
    ocr_regions: Sequence[Sequence[float]],
    native_tokens: Sequence[dict[str, Any]],
    *,
    selective_preprocess: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run targeted OCR exclusively on un-OCR'd raster regions of hybrid digital+scanned pages."""
    region_words: list[dict[str, Any]] = []
    region_summaries: list[dict[str, Any]] = []
    img_w, img_h = page_image.size
    margin = 8

    for reg_idx, reg_box in enumerate(ocr_regions):
        rx1, ry1, rx2, ry2 = (float(reg_box[0]), float(reg_box[1]), float(reg_box[2]), float(reg_box[3]))
        cx1 = max(0, int(rx1) - margin)
        cy1 = max(0, int(ry1) - margin)
        cx2 = min(img_w, int(round(rx2)) + margin)
        cy2 = min(img_h, int(round(ry2)) + margin)
        if cx2 - cx1 < 24 or cy2 - cy1 < 24:
            continue

        crop = page_image.crop((cx1, cy1, cx2, cy2))
        if foreground_ink_ratio(crop) < 0.0015:
            continue

        crop_words, conf, _rot, details = run_ocr_psm3_detailed(
            crop,
            auto_rotate=False,
            auto_deskew=True,
            selective_preprocess=selective_preprocess,
        )

        kept_for_region = 0
        deduped = 0
        for w in crop_words:
            mapped_left = cx1 + int(w["left"])
            mapped_top = cy1 + int(w["top"])
            mapped_right = mapped_left + int(w["width"])
            mapped_bottom = mapped_top + int(w["height"])
            wb = (float(mapped_left), float(mapped_top), float(mapped_right), float(mapped_bottom))

            # Avoid duplicating native digital text along region edges.
            is_duplicate = any(
                _rect_intersects(
                    wb,
                    (float(nt["left"]), float(nt["top"]), float(nt["right"]), float(nt["bottom"])),
                    margin=2.0,
                )
                for nt in native_tokens
            )
            if is_duplicate:
                deduped += 1
                continue

            kept_for_region += 1
            region_words.append(
                {
                    "text": w["text"],
                    "left": mapped_left,
                    "top": mapped_top,
                    "right": mapped_right,
                    "bottom": mapped_bottom,
                    "width": int(w["width"]),
                    "height": int(w["height"]),
                    "confidence": w["confidence"],
                    # Offset block_num by region index so regions never merge lines accidentally.
                    "block_num": (reg_idx + 1) * 1000 + int(w["block_num"]),
                    "par_num": int(w["par_num"]),
                    "line_num": int(w["line_num"]),
                    "source": "hybrid_region_ocr",
                    "ocr_region_index": reg_idx,
                    "ocr_region_bbox": [round(rx1, 1), round(ry1, 1), round(rx2, 1), round(ry2, 1)],
                }
            )

        region_summaries.append(
            {
                "region_index": reg_idx,
                "bbox": [round(rx1, 1), round(ry1, 1), round(rx2, 1), round(ry2, 1)],
                "confidence": conf,
                "words_kept": kept_for_region,
                "words_deduped": deduped,
                "preprocessing": details["preprocessing"],
                "skew_angle": details["skew_angle"],
            }
        )

    return region_words, region_summaries


def _classify_block_role(
    text: str,
    avg_height: float,
    median_height: float,
    bbox: tuple[float, float, float, float],
    page_width: float,
    page_height: float,
    *,
    is_bold: bool = False,
) -> str:
    clean = text.strip()
    if not clean:
        return "paragraph"

    _, y1, _, y2 = bbox
    if y1 >= page_height * 0.90 and len(clean) <= 90:
        return "footer"

    if y2 <= page_height * 0.07 and len(clean) <= 45 and not clean.endswith("."):
        return "running_header"

    if clean.startswith(("•", "-", "–", "* ")) or re.match(r"^\d+[.)]\s", clean):
        if len(clean) <= 280:
            return "list_item"

    size_ratio = avg_height / max(1.0, median_height)
    word_count = len(clean.split())
    ends_with_sentence_punct = clean.endswith((".", "!", "?", ";"))

    if size_ratio >= 1.32 and word_count <= 20 and not ends_with_sentence_punct:
        return "heading"
    if (
        (size_ratio >= 1.12 or is_bold)
        and word_count <= 14
        and not ends_with_sentence_punct
        and len(clean) <= 120
    ):
        return "subheading"
    if (
        word_count <= 10
        and len(clean) <= 80
        and not ends_with_sentence_punct
        and clean[:1].isupper()
        and not re.search(r"\d{2,},\d{3}", clean)
        and (bbox[2] - bbox[0]) < page_width * 0.55
    ):
        if "\n" not in clean and clean.count(",") == 0:
            return "subheading"

    return "paragraph"


def _extract_pymupdf_blocks(
    page: pymupdf.Page,
    scale: float,
    excluded_bboxes: Sequence[tuple[float, float, float, float]],
) -> tuple[list[dict[str, Any]], float]:
    """Extract structured blocks from PyMuPDF digital text preserving rotated coordinates and order."""
    raw = page.get_text("dict")
    blocks: list[dict[str, Any]] = []
    span_sizes: list[float] = []

    for blk in raw.get("blocks", []):
        if blk.get("type") != 0:
            continue
        raw_lines = []
        for line in blk.get("lines", []):
            lbbox = line.get("bbox")
            disp_lbbox = (
                pdf_rect_to_display_bbox(lbbox, page, scale)
                if lbbox
                else (0.0, 0.0, 0.0, 0.0)
            )
            raw_lines.append((disp_lbbox[1], disp_lbbox[0], line))

        lines_text: list[str] = []
        blk_sizes: list[float] = []
        bold_chars = 0
        total_chars = 0
        for _ly, _lx, line in sorted(raw_lines, key=lambda item: (round(item[0] / 8.0), item[1])):
            line_parts: list[str] = []
            spans = sorted(
                line.get("spans", []),
                key=lambda s: float((s.get("bbox") or [0])[0]),
            )
            for span in spans:
                stext = span.get("text", "")
                if stext.strip():
                    line_parts.append(stext)
                    sz = float(span.get("size", 10.0)) * scale
                    blk_sizes.append(sz)
                    span_sizes.append(sz)
                    if int(span.get("flags", 0)) & 16:
                        bold_chars += len(stext)
                    total_chars += len(stext)
            joined = " ".join(part.strip() for part in line_parts if part.strip())
            if joined:
                lines_text.append(joined)
        if not lines_text:
            continue
        bbox = pdf_rect_to_display_bbox(blk["bbox"], page, scale)
        if any(_rect_intersects(bbox, ex) for ex in excluded_bboxes):
            continue
        text = " ".join(lines_text)
        avg_sz = sum(blk_sizes) / len(blk_sizes) if blk_sizes else 30.0
        blocks.append(
            {
                "text": text,
                "bbox": list(bbox),
                "avg_height": round(avg_sz, 2),
                "is_bold": (bold_chars / max(1, total_chars)) >= 0.6,
                "confidence": 100.0,
                "line_count": len(lines_text),
                "extraction_method": "pymupdf",
            }
        )

    blocks.sort(key=lambda b: (round(b["bbox"][1] / 16.0), b["bbox"][0]))
    median_h = sorted(span_sizes)[len(span_sizes) // 2] if span_sizes else 30.0
    return blocks, median_h


def _build_ocr_blocks(
    words: Sequence[dict[str, Any]],
    excluded_bboxes: Sequence[tuple[float, float, float, float]],
) -> tuple[list[dict[str, Any]], float]:
    """Group Tesseract PSM 3 words by (block_num, par_num, line_num) into narrative blocks."""
    filtered_words: list[dict[str, Any]] = []
    for w in words:
        wb = (float(w["left"]), float(w["top"]), float(w["right"]), float(w["bottom"]))
        if any(_rect_intersects(wb, ex) for ex in excluded_bboxes):
            continue
        if w["confidence"] <= 0:
            continue
        filtered_words.append(w)

    if not filtered_words:
        return [], 28.0

    lines_by_key: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for w in filtered_words:
        key = (w["block_num"], w["par_num"], w["line_num"])
        lines_by_key.setdefault(key, []).append(w)

    line_heights: list[float] = []
    lines_by_par: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for (blk_num, par_num, _line_num), line_words in sorted(lines_by_key.items()):
        ordered_words = sorted(line_words, key=lambda item: item["left"])
        meaningful = [
            item
            for item in ordered_words
            if not (len(item["text"]) == 1 and item["confidence"] < 40 and not item["text"].isalnum())
        ]
        if not meaningful:
            continue
        line_text = " ".join(item["text"] for item in meaningful)
        x1 = min(item["left"] for item in meaningful)
        y1 = min(item["top"] for item in meaningful)
        x2 = max(item["right"] for item in meaningful)
        y2 = max(item["bottom"] for item in meaningful)
        heights = sorted(item["height"] for item in meaningful)
        lh = float(heights[len(heights) // 2])
        line_heights.append(lh)
        lconf = sum(item["confidence"] for item in meaningful) / len(meaningful)
        reg_idx = meaningful[0].get("ocr_region_index")
        reg_bbox = meaningful[0].get("ocr_region_bbox")
        lines_by_par.setdefault((blk_num, par_num), []).append(
            {
                "text": line_text,
                "bbox": (x1, y1, x2, y2),
                "height": lh,
                "confidence": lconf,
                "source": meaningful[0].get("source", "tesseract_psm3"),
                "ocr_region_index": reg_idx,
                "ocr_region_bbox": reg_bbox,
            }
        )

    median_h = sorted(line_heights)[len(line_heights) // 2] if line_heights else 28.0

    blocks: list[dict[str, Any]] = []
    for (_blk_num, _par_num), par_lines in lines_by_par.items():
        sub_groups: list[list[dict[str, Any]]] = [[par_lines[0]]]
        for line in par_lines[1:]:
            prev_bottom = sub_groups[-1][-1]["bbox"][3]
            curr_top = line["bbox"][1]
            if (curr_top - prev_bottom) > max(18.0, median_h * 1.45):
                sub_groups.append([line])
            else:
                sub_groups[-1].append(line)

        for grp in sub_groups:
            joined_lines: list[str] = []
            for idx, ln in enumerate(grp):
                txt = ln["text"].strip()
                if idx > 0 and joined_lines and joined_lines[-1].endswith("-") and txt[:1].islower():
                    joined_lines[-1] = joined_lines[-1][:-1] + txt
                else:
                    joined_lines.append(txt)
            combined_text = " ".join(joined_lines)
            if not combined_text:
                continue
            bx1 = min(item["bbox"][0] for item in grp)
            by1 = min(item["bbox"][1] for item in grp)
            bx2 = max(item["bbox"][2] for item in grp)
            by2 = max(item["bbox"][3] for item in grp)
            avg_h = sum(item["height"] for item in grp) / len(grp)
            avg_c = sum(item["confidence"] for item in grp) / len(grp)
            blk_entry: dict[str, Any] = {
                "text": combined_text,
                "bbox": [float(bx1), float(by1), float(bx2), float(by2)],
                "avg_height": round(avg_h, 2),
                "is_bold": False,
                "confidence": round(avg_c, 2),
                "line_count": len(grp),
                "extraction_method": grp[0].get("source", "tesseract_psm3"),
            }
            if grp[0].get("ocr_region_index") is not None:
                blk_entry["source_region_index"] = grp[0]["ocr_region_index"]
                blk_entry["source_region_bbox"] = grp[0]["ocr_region_bbox"]
            blocks.append(blk_entry)

    if blocks:
        min_x = min(b["bbox"][0] for b in blocks)
        max_x = max(b["bbox"][2] for b in blocks)
        mid_x = (min_x + max_x) / 2.0
        left_col = [b for b in blocks if b["bbox"][2] <= mid_x + 40]
        right_col = [b for b in blocks if b["bbox"][0] >= mid_x - 40]
        if len(left_col) >= 2 and len(right_col) >= 2:
            top_banners = [
                b for b in blocks if b not in left_col and b not in right_col and b["bbox"][1] < 600
            ]
            remaining = [b for b in blocks if b not in left_col and b not in right_col and b not in top_banners]
            blocks = (
                sorted(top_banners, key=lambda b: b["bbox"][1])
                + sorted(left_col, key=lambda b: b["bbox"][1])
                + sorted(right_col, key=lambda b: b["bbox"][1])
                + sorted(remaining, key=lambda b: (b["bbox"][1], b["bbox"][0]))
            )
        else:
            blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))

    return blocks, median_h


def extract_narrative_content(
    page: pymupdf.Page,
    page_number: int,
    *,
    has_extractable_text: bool,
    page_image: Image.Image | None = None,
    ocr_words_psm3: Sequence[dict[str, Any]] | None = None,
    ocr_confidence: float | None = None,
    hybrid_region_words: Sequence[dict[str, Any]] | None = None,
    hybrid_region_summaries: Sequence[dict[str, Any]] | None = None,
    excluded_bboxes: Sequence[tuple[float, float, float, float]] = (),
    preprocessing_details: dict[str, Any] | None = None,
    applied_rotation_override: int | None = None,
    skew_angle: float = 0.0,
    dpi: int = RENDER_DPI,
) -> dict[str, Any]:
    """Extract structured narrative headings and paragraphs with coordinates and provenance."""
    scale = dpi / 72.0
    pixel_width = float(page_image.width) if page_image is not None else float(page.rect.width * scale)
    pixel_height = float(page_image.height) if page_image is not None else float(page.rect.height * scale)
    warnings: list[str] = []
    applied_rotation = (
        int(applied_rotation_override)
        if applied_rotation_override is not None
        else int(page.rotation or 0)
    )

    if has_extractable_text:
        native_blocks, median_h = _extract_pymupdf_blocks(page, scale, excluded_bboxes)
        if hybrid_region_words:
            # Hybrid pages preserve native blocks AND merge region-OCR blocks without full-page OCR.
            ocr_blocks, ocr_med_h = _build_ocr_blocks(hybrid_region_words, excluded_bboxes)
            median_h = median_h or ocr_med_h
            raw_blocks = sorted(
                native_blocks + ocr_blocks,
                key=lambda b: (round(b["bbox"][1] / 16.0), b["bbox"][0]),
            )
            method = "hybrid_native_plus_region_ocr"
            confs = [float(b["confidence"]) for b in raw_blocks if b.get("confidence") is not None]
            mean_conf = round(sum(confs) / len(confs), 2) if confs else 100.0
        else:
            raw_blocks = native_blocks
            method = "pymupdf"
            mean_conf = 100.0
    else:
        if ocr_words_psm3 is not None and ocr_confidence is not None:
            words = list(ocr_words_psm3)
            mean_conf = float(ocr_confidence)
        else:
            img = page_image if page_image is not None else render_page_image(page, dpi=dpi)
            pixel_width = float(img.width)
            pixel_height = float(img.height)
            words, mean_conf, osd_rot = run_ocr_psm3(img)
            if osd_rot:
                applied_rotation = (applied_rotation + osd_rot) % 360
        method = "tesseract_psm3"
        raw_blocks, median_h = _build_ocr_blocks(words, excluded_bboxes)

    if method in {"tesseract_psm3", "hybrid_native_plus_region_ocr"} and mean_conf > 0 and mean_conf < 70.0:
        warnings.append(
            f"Low average narrative OCR confidence ({mean_conf:.1f}%) on page {page_number}."
        )

    structured_blocks: list[dict[str, Any]] = []
    headings: list[dict[str, Any]] = []
    paragraphs: list[dict[str, Any]] = []
    footer_parts: list[str] = []
    printed_page_number: str | None = None

    for idx, blk in enumerate(raw_blocks):
        bbox_tuple = tuple(float(v) for v in blk["bbox"])
        role = _classify_block_role(
            blk["text"],
            blk["avg_height"],
            median_h,
            bbox_tuple,  # type: ignore[arg-type]
            pixel_width,
            pixel_height,
            is_bold=bool(blk.get("is_bold")),
        )
        entry: dict[str, Any] = {
            "block_index": idx,
            "role": role,
            "text": blk["text"],
            "bbox": blk["bbox"],
            "page_number": page_number,
            "extraction_method": blk.get("extraction_method", method),
            "confidence": blk["confidence"],
        }
        if blk.get("source_region_index") is not None:
            entry["source_region_index"] = blk["source_region_index"]
            entry["source_region_bbox"] = blk["source_region_bbox"]

        structured_blocks.append(entry)

        if role in {"heading", "subheading"}:
            headings.append(
                {
                    "level": 1 if role == "heading" else 2,
                    "text": blk["text"],
                    "bbox": blk["bbox"],
                    "confidence": blk["confidence"],
                }
            )
        elif role == "footer":
            footer_parts.append(blk["text"])
            m_page = re.match(r"^(\d{1,3})\b", blk["text"].strip())
            if m_page and not printed_page_number:
                printed_page_number = m_page.group(1)
        elif role in {"paragraph", "list_item"}:
            paragraphs.append(entry)

    return {
        "page_number": page_number,
        "printed_page_number": printed_page_number,
        "extraction_method": method,
        "average_confidence": round(mean_conf, 2),
        "rotation": applied_rotation,
        "skew_angle": skew_angle,
        "preprocessing": preprocessing_details,
        "hybrid_regions": list(hybrid_region_summaries or []),
        "blocks": structured_blocks,
        "headings": headings,
        "paragraphs": paragraphs,
        "footer": " | ".join(footer_parts) if footer_parts else None,
        "warnings": warnings,
    }
