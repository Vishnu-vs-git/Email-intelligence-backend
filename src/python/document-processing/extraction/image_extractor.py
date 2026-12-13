"""Embedded PDF image extraction with SHA-256 deduplication and coordinate mapping."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pymupdf


RENDER_DPI = 300
PDF_TO_PX = RENDER_DPI / 72.0
MIN_IMAGE_DIMENSION = 24


def extract_page_images(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    page_number: int,
    *,
    output_dir: Path,
    source_document: str,
    seen_hashes: dict[str, str] | None = None,
    dpi: int = RENDER_DPI,
) -> list[dict[str, Any]]:
    """Extract embedded raster images from a PDF page with coordinate and storage provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scale = dpi / 72.0
    hash_cache = seen_hashes if seen_hashes is not None else {}

    extracted: list[dict[str, Any]] = []
    images = page.get_images(full=True)
    seen_page_xrefs: set[int] = set()

    for img_idx, img_info in enumerate(images, start=1):
        xref = int(img_info[0])
        if xref in seen_page_xrefs:
            continue
        seen_page_xrefs.add(xref)

        try:
            image_dict = doc.extract_image(xref)
        except Exception:
            continue

        if not image_dict or not image_dict.get("image"):
            continue

        width = int(image_dict.get("width", 0) or 0)
        height = int(image_dict.get("height", 0) or 0)
        if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
            continue

        img_bytes: bytes = image_dict["image"]
        ext = str(image_dict.get("ext", "png")).lower()
        sha256 = hashlib.sha256(img_bytes).hexdigest()

        if sha256 in hash_cache:
            storage_path = hash_cache[sha256]
            deduplicated = True
        else:
            filename = f"page_{page_number:03d}_img_{img_idx:02d}_{sha256[:10]}.{ext}"
            target_path = (output_dir / filename).resolve()
            target_path.write_bytes(img_bytes)
            storage_path = str(target_path)
            hash_cache[sha256] = storage_path
            deduplicated = False

        rot = int(page.rotation or 0) % 360
        rot_matrix = page.rotation_matrix if rot != 0 else None
        rects = page.get_image_rects(xref)
        if not rects:
            bboxes = [[0.0, 0.0, float(width), float(height)]]
        else:
            bboxes = []
            for r in rects:
                if r.is_empty:
                    continue
                display_r = (r * rot_matrix) if rot_matrix is not None else r
                bboxes.append(
                    [
                        round(display_r.x0 * scale, 1),
                        round(display_r.y0 * scale, 1),
                        round(display_r.x1 * scale, 1),
                        round(display_r.y1 * scale, 1),
                    ]
                )

        for occ_idx, bbox in enumerate(bboxes, start=1):
            image_id = f"p{page_number}_xref{xref}_{occ_idx}"
            extracted.append(
                {
                    "image_id": image_id,
                    "page_number": page_number,
                    "xref": xref,
                    "bbox": bbox,
                    "format": ext,
                    "width": width,
                    "height": height,
                    "sha256": sha256,
                    "deduplicated": deduplicated,
                    "source_document": source_document,
                    "storage_path": storage_path,
                    "extraction_method": "pymupdf_extract_image",
                    "confidence": 100.0,
                }
            )

    return extracted
