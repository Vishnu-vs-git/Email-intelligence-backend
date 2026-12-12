"""PDF inspection utilities supporting digital, vector-outlined, and scanned pages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import pymupdf


RENDER_DPI = 300
PDF_POINTS_PER_INCH = 72.0
DEFAULT_SCALE = RENDER_DPI / PDF_POINTS_PER_INCH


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


def inspect_page(page: pymupdf.Page, page_number: int, dpi: int = RENDER_DPI) -> PageInspection:
    """Inspect a single PyMuPDF page without altering source content."""
    scale = dpi / PDF_POINTS_PER_INCH
    text = page.get_text("text") or ""
    stripped = text.strip()
    text_length = len(stripped)
    alnum_length = sum(1 for ch in stripped if ch.isalnum())

    images = page.get_images(full=True)
    image_count = len(images)
    image_bboxes: list[list[float]] = []
    seen_rects: set[tuple[int, int, int, int]] = set()
    for img in images:
        xref = img[0]
        try:
            for rect in page.get_image_rects(xref):
                if rect.is_empty:
                    continue
                px_box = [
                    round(rect.x0 * scale, 1),
                    round(rect.y0 * scale, 1),
                    round(rect.x1 * scale, 1),
                    round(rect.y1 * scale, 1),
                ]
                key = (round(px_box[0]), round(px_box[1]), round(px_box[2]), round(px_box[3]))
                if key not in seen_rects:
                    seen_rects.add(key)
                    image_bboxes.append(px_box)
        except Exception:
            continue

    drawings = page.get_drawings()
    drawing_count = len(drawings)
    width = float(page.rect.width)
    height = float(page.rect.height)
    rotation = int(page.rotation or 0)

    has_extractable_text = _is_reliable_digital_text(text)
    has_vector_drawings = drawing_count > 0
    requires_ocr = not has_extractable_text

    if has_extractable_text:
        preliminary_type = "text_based"
    elif image_count > 0 and drawing_count < 100:
        preliminary_type = "image_based"
    elif has_vector_drawings:
        preliminary_type = "vector_based"
    else:
        preliminary_type = "no_detectable_content"

    return PageInspection(
        page_number=page_number,
        width=width,
        height=height,
        pixel_width=round(width * scale),
        pixel_height=round(height * scale),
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
            "image_based": 0,
            "vector_based": 0,
            "no_detectable_content": 0,
        }
        for page_num in target_pages:
            info = inspect_page(doc[page_num - 1], page_num, dpi=dpi)
            stats[info.preliminary_type] += 1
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
            "image_based": 0,
            "vector_based": 0,
            "no_detectable_content": 0,
        }

        for page_index, page in enumerate(doc):
            info = inspect_page(page, page_index + 1)
            page_statistics[info.preliminary_type] += 1
            print(f"\n{'-' * 50}")
            print(f"Page: {info.page_number}")
            print(f"Width: {info.width}")
            print(f"Height: {info.height}")
            print(f"Rotation: {info.rotation}")
            print(f"Text length: {info.text_length}")
            print(f"Embedded images: {info.image_count}")
            print(f"Vector drawings: {info.drawing_count}")
            print(f"Page type: {info.preliminary_type}")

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
        print(f"File not found: {user_path}")
    except Exception as exc:
        print(f"Error inspecting PDF: {exc}")
