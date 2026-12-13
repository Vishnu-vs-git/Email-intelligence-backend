"""PDF inspection utilities supporting digital, vector-outlined, scanned, hybrid, and blank pages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pymupdf


RENDER_DPI = 300
PDF_POINTS_PER_INCH = 72.0
DEFAULT_SCALE = RENDER_DPI / PDF_POINTS_PER_INCH
MEANINGFUL_RASTER_MIN_PX = 48
HYBRID_RASTER_MIN_AREA_RATIO = 0.08


@dataclass(frozen=True)
class PageInspection:
    page_number: int
    width: float
    height: float
    pixel_width: int
    pixel_height: int
    rotation: int
    text_length: int
    alnum_length: int
    image_count: int
    image_bboxes: list[list[float]]
    drawing_count: int
    has_extractable_text: bool
    requires_ocr: bool
    has_vector_drawings: bool
    preliminary_type: str
    content_mode: str = "unknown"
    digital_text_ratio: float = 0.0
    image_area_ratio: float = 0.0
    meaningful_image_count: int = 0
    requires_partial_ocr: bool = False
    text_bboxes: list[list[float]] = field(default_factory=list)
    raster_regions: list[dict[str, Any]] = field(default_factory=list)
    ocr_regions: list[list[float]] = field(default_factory=list)
    table_structure_hints: dict[str, Any] = field(default_factory=dict)


def _is_reliable_digital_text(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) <= 50:
        return False
    alnum = sum(1 for ch in stripped if ch.isalnum())
    if alnum < 25:
        return False
    # Guard against garbled font-encoding PDFs (high replacement/control char ratio).
    replacement_chars = stripped.count("\ufffd")
    return (replacement_chars / max(1, len(stripped))) < 0.05


def _bbox_intersection_area(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def _bbox_overlap_ratio(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    return _bbox_intersection_area(box_a, box_b) / area_a


def _transform_pdf_rect_to_pixels(
    rect_coords: Sequence[float],
    page: pymupdf.Page,
    scale: float,
    pixel_width: int,
    pixel_height: int,
) -> list[float] | None:
    rect = pymupdf.Rect(rect_coords[0], rect_coords[1], rect_coords[2], rect_coords[3])
    if rect.is_empty:
        return None
    if int(page.rotation or 0) % 360 != 0:
        rect = rect * page.rotation_matrix
    x0 = max(0.0, min(float(pixel_width), round(float(rect.x0) * scale, 1)))
    y0 = max(0.0, min(float(pixel_height), round(float(rect.y0) * scale, 1)))
    x1 = max(0.0, min(float(pixel_width), round(float(rect.x1) * scale, 1)))
    y1 = max(0.0, min(float(pixel_height), round(float(rect.y1) * scale, 1)))
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def _compute_text_regions(
    page: pymupdf.Page,
    scale: float,
    pixel_width: int,
    pixel_height: int,
) -> tuple[list[list[float]], float]:
    """Collect pixel bounding boxes for native digital text blocks and area coverage."""
    page_area = max(1.0, float(pixel_width * pixel_height))
    text_bboxes: list[list[float]] = []
    covered_area = 0.0

    try:
        raw_blocks = page.get_text("blocks")
    except Exception:
        return [], 0.0

    for blk in raw_blocks:
        if len(blk) < 7 or int(blk[6]) != 0:
            continue
        blk_text = str(blk[4] or "").strip()
        if not any(ch.isalnum() for ch in blk_text):
            continue
        px_box = _transform_pdf_rect_to_pixels(
            (float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3])),
            page,
            scale,
            pixel_width,
            pixel_height,
        )
        if px_box is None:
            continue
        text_bboxes.append(px_box)
        covered_area += (px_box[2] - px_box[0]) * (px_box[3] - px_box[1])

    return text_bboxes, round(min(1.0, covered_area / page_area), 4)


def _analyze_raster_regions(
    page: pymupdf.Page,
    scale: float,
    pixel_width: int,
    pixel_height: int,
    text_bboxes: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[dict[str, Any]], int, float]:
    """Inspect embedded raster image boxes and check overlap with native digital text."""
    page_area = max(1.0, float(pixel_width * pixel_height))
    images = page.get_images(full=True)
    image_bboxes: list[list[float]] = []
    raster_regions: list[dict[str, Any]] = []
    seen_rects: set[tuple[int, int, int, int]] = set()
    meaningful_count = 0
    total_meaningful_area = 0.0

    rot = int(page.rotation or 0) % 360
    rot_matrix = page.rotation_matrix if rot != 0 else None

    for img in images:
        xref = int(img[0])
        try:
            for rect in page.get_image_rects(xref):
                if rect.is_empty:
                    continue
                display_r = (rect * rot_matrix) if rot_matrix is not None else rect
                px1 = max(0.0, min(float(pixel_width), round(display_r.x0 * scale, 1)))
                py1 = max(0.0, min(float(pixel_height), round(display_r.y0 * scale, 1)))
                px2 = max(0.0, min(float(pixel_width), round(display_r.x1 * scale, 1)))
                py2 = max(0.0, min(float(pixel_height), round(display_r.y1 * scale, 1)))
                if px2 <= px1 or py2 <= py1:
                    continue
                px_box = [px1, py1, px2, py2]
                key = (round(px1), round(py1), round(px2), round(py2))
                if key in seen_rects:
                    continue
                seen_rects.add(key)
                image_bboxes.append(px_box)

                box_w = round(px2 - px1, 1)
                box_h = round(py2 - py1, 1)
                area_ratio = round(min(1.0, (box_w * box_h) / page_area), 4)
                is_meaningful = box_w >= MEANINGFUL_RASTER_MIN_PX and box_h >= MEANINGFUL_RASTER_MIN_PX
                if is_meaningful:
                    meaningful_count += 1
                    total_meaningful_area += box_w * box_h

                px_area = max(1.0, box_w * box_h)
                covered_by_text = sum(
                    _bbox_intersection_area(px_box, tb) for tb in text_bboxes
                )
                contained_text_blocks = sum(
                    1 for tb in text_bboxes if _bbox_overlap_ratio(tb, px_box) >= 0.50
                )
                overlaps_digital = (
                    (covered_by_text / px_area) >= 0.04
                    or contained_text_blocks >= 1
                )
                raster_regions.append(
                    {
                        "xref": xref,
                        "bbox": px_box,
                        "width": box_w,
                        "height": box_h,
                        "area_ratio": area_ratio,
                        "is_meaningful": is_meaningful,
                        "overlaps_digital_text": overlaps_digital,
                    }
                )
        except Exception:
            continue

    image_area_ratio = round(min(1.0, total_meaningful_area / page_area), 4)
    return image_bboxes, raster_regions, meaningful_count, image_area_ratio


def _collect_table_structure_hints(
    page: pymupdf.Page,
    drawings: Sequence[dict[str, Any]],
    has_extractable_text: bool,
    scale: float,
) -> dict[str, Any]:
    """Collect lightweight structural table signals without running Phase 2.3 table extraction."""
    h_rules = 0
    v_rules = 0
    for drawing in drawings:
        rect = drawing.get("rect")
        if rect is None:
            continue
        if rect.width >= 25.0 and rect.height <= 4.5:
            h_rules += 1
        elif rect.height >= 25.0 and rect.width <= 4.5:
            v_rules += 1

    digital_candidates: list[dict[str, Any]] = []
    if has_extractable_text and hasattr(page, "find_tables"):
        try:
            finder = page.find_tables()
            for tbl in getattr(finder, "tables", []) or []:
                bbox = getattr(tbl, "bbox", None)
                row_count = int(getattr(tbl, "row_count", 0) or 0)
                col_count = int(getattr(tbl, "col_count", 0) or 0)
                if bbox is None or row_count < 2 or col_count < 2:
                    continue
                digital_candidates.append(
                    {
                        "bbox": [round(float(v) * scale, 1) for v in bbox],
                        "row_count": row_count,
                        "col_count": col_count,
                    }
                )
        except Exception:
            digital_candidates = []

    return {
        "horizontal_rule_count": h_rules,
        "vertical_rule_count": v_rules,
        "digital_table_candidates": digital_candidates,
    }


def inspect_page(page: pymupdf.Page, page_number: int, dpi: int = RENDER_DPI) -> PageInspection:
    """Inspect a single PyMuPDF page at page and region granularity without altering content."""
    scale = dpi / PDF_POINTS_PER_INCH
    text = page.get_text("text") or ""
    stripped = text.strip()
    text_length = len(stripped)
    alnum_length = sum(1 for ch in stripped if ch.isalnum())

    width = float(page.rect.width)
    height = float(page.rect.height)
    pixel_width = round(width * scale)
    pixel_height = round(height * scale)
    rotation = int(page.rotation or 0)

    has_extractable_text = _is_reliable_digital_text(text)
    text_bboxes, digital_text_ratio = _compute_text_regions(
        page, scale, pixel_width, pixel_height
    )

    images = page.get_images(full=True)
    image_count = len(images)
    image_bboxes, raster_regions, meaningful_image_count, image_area_ratio = (
        _analyze_raster_regions(page, scale, pixel_width, pixel_height, text_bboxes)
    )

    drawings = page.get_drawings()
    drawing_count = len(drawings)
    has_vector_drawings = drawing_count > 0
    requires_ocr = not has_extractable_text

    table_structure_hints = _collect_table_structure_hints(
        page, drawings, has_extractable_text, scale
    )

    unocrd_large_rasters = [
        region
        for region in raster_regions
        if region["is_meaningful"]
        and not region["overlaps_digital_text"]
        and region["area_ratio"] >= HYBRID_RASTER_MIN_AREA_RATIO
    ]

    if has_extractable_text and unocrd_large_rasters:
        content_mode = "hybrid_mixed"
        preliminary_type = "hybrid_mixed"
        requires_partial_ocr = True
        ocr_regions = [region["bbox"] for region in unocrd_large_rasters]
    elif has_extractable_text:
        content_mode = "digital"
        preliminary_type = "text_based"
        requires_partial_ocr = False
        ocr_regions = []
    elif image_count > 0 and drawing_count < 100:
        content_mode = "scanned"
        preliminary_type = "image_based"
        requires_partial_ocr = False
        ocr_regions = [[0.0, 0.0, float(pixel_width), float(pixel_height)]]
    elif drawing_count == 0 and image_count == 0:
        content_mode = "blank"
        preliminary_type = "no_detectable_content"
        requires_partial_ocr = False
        ocr_regions = []
    elif has_vector_drawings:
        content_mode = "vector"
        preliminary_type = "vector_based"
        requires_partial_ocr = False
        ocr_regions = [[0.0, 0.0, float(pixel_width), float(pixel_height)]]
    else:
        content_mode = "blank"
        preliminary_type = "no_detectable_content"
        requires_partial_ocr = False
        ocr_regions = []

    return PageInspection(
        page_number=page_number,
        width=width,
        height=height,
        pixel_width=pixel_width,
        pixel_height=pixel_height,
        rotation=rotation,
        text_length=text_length,
        alnum_length=alnum_length,
        image_count=image_count,
        image_bboxes=image_bboxes,
        drawing_count=drawing_count,
        has_extractable_text=has_extractable_text,
        requires_ocr=requires_ocr,
        has_vector_drawings=has_vector_drawings,
        preliminary_type=preliminary_type,
        content_mode=content_mode,
        digital_text_ratio=digital_text_ratio,
        image_area_ratio=image_area_ratio,
        meaningful_image_count=meaningful_image_count,
        requires_partial_ocr=requires_partial_ocr,
        text_bboxes=text_bboxes,
        raster_regions=raster_regions,
        ocr_regions=ocr_regions,
        table_structure_hints=table_structure_hints,
    )


def inspect_document(
    pdf_path: str | Path,
    pages: Sequence[int] | None = None,
    dpi: int = RENDER_DPI,
) -> dict[str, Any]:
    """Return structured inspection metadata for an entire PDF or selected 1-based pages."""
    resolved = Path(pdf_path)
    doc = pymupdf.open(str(resolved))
    try:
        total_pages = len(doc)
        target_pages = (
            [p for p in pages if 1 <= p <= total_pages]
            if pages is not None
            else list(range(1, total_pages + 1))
        )
        inspections: list[dict[str, Any]] = []
        stats = {
            "text_based": 0,
            "hybrid_mixed": 0,
            "image_based": 0,
            "vector_based": 0,
            "no_detectable_content": 0,
        }
        for page_num in target_pages:
            info = inspect_page(doc[page_num - 1], page_num, dpi=dpi)
            stats[info.preliminary_type] = stats.get(info.preliminary_type, 0) + 1
            inspections.append(asdict(info))

        return {
            "pdf_name": resolved.name,
            "pdf_path": str(resolved),
            "total_pages": total_pages,
            "inspected_pages": len(inspections),
            "statistics": stats,
            "pages": inspections,
        }
    finally:
        doc.close()


def inspect_pdf(pdf_path: str) -> None:
    """CLI-compatible inspection report preserving original behavior."""
    doc = pymupdf.open(pdf_path)
    try:
        print("=" * 60)
        print("PDF INSPECTION REPORT")
        print("=" * 60)
        print(f"PDF: {Path(pdf_path).name}")
        print(f"Total pages: {len(doc)}")

        page_statistics = {
            "text_based": 0,
            "hybrid_mixed": 0,
            "image_based": 0,
            "vector_based": 0,
            "no_detectable_content": 0,
        }

        for page_index, page in enumerate(doc):
            info = inspect_page(page, page_index + 1)
            page_statistics[info.preliminary_type] = (
                page_statistics.get(info.preliminary_type, 0) + 1
            )
            print(f"\n{'-' * 50}")
            print(f"Page: {info.page_number}")
            print(f"Width: {info.width}")
            print(f"Height: {info.height}")
            print(f"Rotation: {info.rotation}")
            print(f"Text length: {info.text_length}")
            print(f"Embedded images: {info.image_count}")
            print(f"Vector drawings: {info.drawing_count}")
            print(f"Page type: {info.preliminary_type} ({info.content_mode})")

        print("\n" + "=" * 60)
        print("PAGE CLASSIFICATION SUMMARY")
        print("=" * 60)
        for category, count in page_statistics.items():
            print(f"{category}: {count}")
        print("\nPDF INSPECTION COMPLETED")
    finally:
        doc.close()


if __name__ == "__main__":
    user_path = input("Enter PDF path: ").strip().strip('"')
    try:
        inspect_pdf(user_path)
    except FileNotFoundError:
        print(f"PDF file not found: {user_path}")
