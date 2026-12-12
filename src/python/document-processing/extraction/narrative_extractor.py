"""Narrative text extraction supporting digital PyMuPDF text and OCR fallback."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import pymupdf
import pytesseract
from PIL import Image
from pytesseract import Output


DEFAULT_TESSERACT_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
RENDER_DPI = 300
PDF_TO_PX = RENDER_DPI / 72.0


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


def _detect_osd_rotation(image: Image.Image) -> int:
    """Detect clockwise orientation degrees needed (0, 90, 180, 270) when page text is sideways."""
    _ensure_tesseract()
    try:
        osd = pytesseract.image_to_osd(image, output_type=Output.DICT)
        rotate = int(osd.get("rotate", 0) or 0)
        return rotate if rotate in {90, 180, 270} else 0
    except Exception:
        return 0


def render_page_image(page: pymupdf.Page, dpi: int = RENDER_DPI) -> Image.Image:
    """Render a PyMuPDF page cleanly (PyMuPDF automatically applies page.rotation)."""
    scale = dpi / 72.0
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def run_ocr_psm3(
    image: Image.Image,
    *,
    auto_rotate: bool = False,
) -> tuple[list[dict[str, Any]], float, int]:
    """Run Tesseract PSM 3 layout-aware OCR returning raw word dicts and mean confidence."""
    _ensure_tesseract()
    applied_rotation = 0
    working_image = image
    if auto_rotate:
        applied_rotation = _detect_osd_rotation(image)
        if applied_rotation in {90, 180, 270}:
            working_image = image.rotate(-applied_rotation, expand=True)

    data = pytesseract.image_to_data(
        working_image,
        lang="eng",
        config="--psm 3",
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
            }
        )

    mean_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    return words, mean_conf, applied_rotation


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
    # Page footer band (bottom 8% of page): e.g. printed page numbers / running footer.
    if y1 >= page_height * 0.90 and len(clean) <= 90:
        return "footer"

    # Top running section badge (top 6% right side, short label).
    if y2 <= page_height * 0.07 and len(clean) <= 45 and not clean.endswith("."):
        return "running_header"

    if clean.startswith(("•", "-", "–", "* ")) or re.match(r"^\d+[.)]\s", clean):
        if len(clean) <= 280:
            return "list_item"

    # Heading / subheading detection via scale ratio, boldness, or short title syntax.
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
        # Short standalone title lines without sentence punctuation (e.g. "Defence Spending").
        if "\n" not in clean and clean.count(",") == 0:
            return "subheading"

    return "paragraph"


def _extract_pymupdf_blocks(
    page: pymupdf.Page,
    scale: float,
    excluded_bboxes: Sequence[tuple[float, float, float, float]],
) -> tuple[list[dict[str, Any]], float]:
    """Extract structured blocks directly from PyMuPDF digital text."""
    raw = page.get_text("dict")
    blocks: list[dict[str, Any]] = []
    span_sizes: list[float] = []

    for blk in raw.get("blocks", []):
        if blk.get("type") != 0:
            continue
        lines_text: list[str] = []
        blk_sizes: list[float] = []
        bold_chars = 0
        total_chars = 0
        for line in blk.get("lines", []):
            line_parts: list[str] = []
            for span in line.get("spans", []):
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
        x0, y0, x1, y1 = blk["bbox"]
        bbox = (
            round(x0 * scale, 1),
            round(y0 * scale, 1),
            round(x1 * scale, 1),
            round(y1 * scale, 1),
        )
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
            }
        )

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

    # Group into lines first so each line gets clean left-to-right text and height.
    lines_by_key: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for w in filtered_words:
        key = (w["block_num"], w["par_num"], w["line_num"])
        lines_by_key.setdefault(key, []).append(w)

    line_heights: list[float] = []
    lines_by_par: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for (blk_num, par_num, _line_num), line_words in sorted(lines_by_key.items()):
        ordered_words = sorted(line_words, key=lambda item: item["left"])
        # Filter isolated 1-char vertical/border noise with very low confidence.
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
        lines_by_par.setdefault((blk_num, par_num), []).append(
            {
                "text": line_text,
                "bbox": (x1, y1, x2, y2),
                "height": lh,
                "confidence": lconf,
            }
        )

    median_h = sorted(line_heights)[len(line_heights) // 2] if line_heights else 28.0

    blocks: list[dict[str, Any]] = []
    for (_blk_num, _par_num), par_lines in lines_by_par.items():
        # Split paragraph if internal vertical gap exceeds 1.8 * median line height (subheading vs body).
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
            blocks.append(
                {
                    "text": combined_text,
                    "bbox": [float(bx1), float(by1), float(bx2), float(by2)],
                    "avg_height": round(avg_h, 2),
                    "is_bold": False,
                    "confidence": round(avg_c, 2),
                    "line_count": len(grp),
                }
            )

    # Multi-column reading-order sort: cluster blocks into column bands when wide gap exists,
    # while keeping full-width top banners first.
    if blocks:
        # Approximate visual reading order preserving Tesseract column flow while ordering top-to-bottom within columns.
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
            ordered = (
                sorted(top_banners, key=lambda b: b["bbox"][1])
                + sorted(left_col, key=lambda b: b["bbox"][1])
                + sorted(right_col, key=lambda b: b["bbox"][1])
                + sorted(remaining, key=lambda b: (b["bbox"][1], b["bbox"][0]))
            )
            blocks = ordered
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
    excluded_bboxes: Sequence[tuple[float, float, float, float]] = (),
    dpi: int = RENDER_DPI,
) -> dict[str, Any]:
    """Extract structured narrative headings and paragraphs with coordinates and provenance."""
    scale = dpi / 72.0
    pixel_width = float(page.rect.width * scale)
    pixel_height = float(page.rect.height * scale)
    warnings: list[str] = []
    applied_rotation = int(page.rotation or 0)

    if has_extractable_text:
        method = "pymupdf"
        raw_blocks, median_h = _extract_pymupdf_blocks(page, scale, excluded_bboxes)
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

    if method == "tesseract_psm3" and mean_conf > 0 and mean_conf < 70.0:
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
        entry = {
            "block_index": idx,
            "role": role,
            "text": blk["text"],
            "bbox": blk["bbox"],
            "page_number": page_number,
            "extraction_method": method,
            "confidence": blk["confidence"],
        }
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
        "blocks": structured_blocks,
        "headings": headings,
        "paragraphs": paragraphs,
        "footer": " | ".join(footer_parts) if footer_parts else None,
        "warnings": warnings,
    }
