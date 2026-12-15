"""Document extraction orchestrator and hierarchical structure reconstruction."""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import pymupdf

DOC_PROC_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = DOC_PROC_DIR / "tables"
if str(DOC_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(DOC_PROC_DIR))
if str(TABLES_DIR) not in sys.path:
    sys.path.insert(0, str(TABLES_DIR))

from charts.chart_extractor import extract_page_charts  # noqa: E402
from extraction.image_extractor import extract_page_images  # noqa: E402
from extraction.infographic_regions import extract_vector_kpi_tokens  # noqa: E402
from extraction.narrative_extractor import (  # noqa: E402
    extract_narrative_content,
    normalize_page_orientation_and_skew,
    pdf_rect_to_display_bbox,
    render_page_image,
    rotate_pixel_bbox,
    run_hybrid_region_ocr,
    run_ocr_with_fallback_detailed,
)
from extraction.page_classifier import _detect_financial_table_signal, classify_page  # noqa: E402
from extraction.pdf_inspector import RENDER_DPI, inspect_page  # noqa: E402
from digital_table_extractor import (  # noqa: E402
    extract_digital_tables,
    extract_scanned_general_table,
    rect_overlap_ratio,
)
from financial_table_pipeline import (  # noqa: E402
    FinancialTableResult,
    run_financial_table_pipeline,
)


def _compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _pymupdf_words_as_ocr_tokens(page: pymupdf.Page, scale: float) -> list[dict[str, Any]]:
    """Extract PyMuPDF word tuples in display-rotated coordinates formatted as token dicts."""
    tokens: list[dict[str, Any]] = []
    # (x0, y0, x1, y1, "word", block_no, line_no, word_no)
    for item in page.get_text("words"):
        x0, y0, x1, y1, word, block_no, line_no, _word_no = item
        text = str(word).strip()
        if not text:
            continue
        disp = pdf_rect_to_display_bbox((x0, y0, x1, y1), page, scale)
        left = round(disp[0])
        top = round(disp[1])
        right = round(disp[2])
        bottom = round(disp[3])
        tokens.append(
            {
                "text": text,
                "left": left,
                "top": top,
                "right": right,
                "bottom": bottom,
                "width": max(1, right - left),
                "height": max(1, bottom - top),
                "confidence": 100.0,
                "block_num": int(block_no),
                "par_num": 0,
                "line_num": int(line_no),
                "source": "pymupdf_native",
            }
        )
    return tokens


def _serialize_financial_table(
    table_result: FinancialTableResult,
    page_number: int,
    num_headers_tokens: Sequence[dict[str, Any]],
    *,
    table_id: str | None = None,
    document_id: str | None = None,
) -> dict[str, Any]:
    num_cols = len(table_result.column_boundaries) + 1
    top_y, bottom_y = (
        table_result.table_y_bounds
        if table_result.table_y_bounds is not None
        else (0, 3300)
    )

    # Capture compact column header summary immediately above top_y.
    header_lines: dict[int, list[dict[str, Any]]] = {}
    for tok in num_headers_tokens:
        cy = (float(tok["top"]) + float(tok["bottom"])) / 2.0
        if max(0.0, top_y - 220.0) <= cy <= top_y + 6.0:
            row_bucket = round(cy / 24.0)
            header_lines.setdefault(row_bucket, []).append(tok)

    header_rows: list[str] = []
    for bucket in sorted(header_lines):
        ordered = sorted(header_lines[bucket], key=lambda item: item["left"])
        header_rows.append(" ".join(str(item["text"]) for item in ordered))

    # Project OCR header tokens above top_y into exact financial column intervals.
    bounds = list(table_result.column_boundaries)
    col_intervals: list[tuple[float, float]] = []
    min_fin_x = max(0.0, (bounds[0] - 260.0) if bounds else 850.0)
    prev_x = min_fin_x
    for b in bounds:
        col_intervals.append((prev_x, float(b)))
        prev_x = float(b)
    col_intervals.append((prev_x, 9999.0))

    col_token_buckets: list[list[tuple[float, float, str]]] = [[] for _ in range(num_cols)]
    for tok in num_headers_tokens:
        cy = (float(tok["top"]) + float(tok["bottom"])) / 2.0
        if not (max(0.0, top_y - 260.0) <= cy <= top_y + 10.0):
            continue
        t_left = float(tok["left"])
        t_right = float(tok["right"])
        t_text = str(tok["text"]).strip()
        if not t_text or t_right < min_fin_x - 30.0:
            continue
        # Match tokens overlapping each column interval; spanning multi-col date headers match both sub-columns.
        for c_idx, (c_start, c_end) in enumerate(col_intervals):
            overlap = min(t_right, c_end) - max(t_left, c_start)
            width = max(1.0, t_right - t_left)
            if overlap >= 12.0 or (c_start <= (t_left + t_right) / 2.0 <= c_end) or (overlap / width >= 0.25):
                col_token_buckets[c_idx].append((cy, t_left, t_text))

    column_labels: list[str] = []
    for c_idx, bucket_tokens in enumerate(col_token_buckets, start=1):
        ordered = sorted(bucket_tokens, key=lambda item: (round(item[0] / 22.0), item[1]))
        label = " ".join(item[2] for item in ordered).strip()
        column_labels.append(label if label else f"Col{c_idx}")

    serialized_rows: list[dict[str, Any]] = []
    for row in table_result.rows:
        cells: dict[str, dict[str, Any]] = {}
        for col_idx in range(1, num_cols + 1):
            entries = row["columns"].get(col_idx, [])
            if not entries:
                cells[str(col_idx)] = {
                    "text": None,
                    "status": "MISSING",
                    "confidence": None,
                    "source": None,
                }
            else:
                val = entries[0]
                cells[str(col_idx)] = {
                    "text": " ".join(e["text"] for e in entries),
                    "confidence": val.get("confidence"),
                    "source": val.get("source"),
                    "is_dash": val.get("text") == "—",
                    "recovered": val.get("recovered", False),
                    "original_text": val.get("original_text"),
                    "original_confidence": val.get("original_confidence"),
                }

        serialized_rows.append(
            {
                "row_number": row["row_number"],
                "y": row["y"],
                "description": row["description"],
                "notes": [
                    {
                        "text": n.get("normalized_value") or n.get("text"),
                        "original_text": n.get("original_text"),
                        "note_type": n.get("note_type"),
                        "ocr_confidence": n.get("ocr_confidence"),
                        "association_confidence": n.get("association_confidence"),
                        "status": n.get("status"),
                        "needs_review": n.get("needs_review", False),
                    }
                    for n in row.get("note", [])
                ],
                "cells": cells,
                "unassigned_tokens": row.get("unassigned_numbers", []),
                "validation": row.get("validation", {}),
            }
        )

    table_bbox = [
        0,
        int(top_y),
        int(max(table_result.column_boundaries, default=2000) + 350),
        int(bottom_y),
    ]

    summary = dict(table_result.summary)
    summary.setdefault("table_type", "financial")
    if document_id is not None:
        summary["document_id"] = document_id
    summary.setdefault("bbox", table_bbox)

    return {
        "table_id": table_id or f"p{page_number}_table_1",
        "page_number": page_number,
        "document_id": document_id,
        "table_type": "financial",
        "bbox": table_bbox,
        "num_columns": num_cols,
        "column_boundaries": list(table_result.column_boundaries),
        "note_column_band": (
            list(table_result.note_column_band)
            if table_result.note_column_band is not None
            else None
        ),
        "table_y_bounds": [int(top_y), int(bottom_y)],
        "header_lines": header_rows,
        "column_labels": column_labels,
        "rows": serialized_rows,
        "note_associations": table_result.note_associations,
        "review_items": table_result.review_items,
        "summary": summary,
        "extraction_method": "financial_table_pipeline",
    }


def _offset_serialized_table(
    serialized_table: dict[str, Any],
    offset_x: int,
    offset_y: int,
    *,
    table_id: str,
    extraction_method: str,
) -> dict[str, Any]:
    """Map crop-relative financial table coordinates back into full-page pixel coordinates."""
    bx1, by1, bx2, by2 = serialized_table["bbox"]
    ty1, ty2 = serialized_table["table_y_bounds"]
    serialized_table["table_id"] = table_id
    serialized_table["extraction_method"] = extraction_method
    serialized_table["bbox"] = [bx1 + offset_x, by1 + offset_y, bx2 + offset_x, by2 + offset_y]
    serialized_table["table_y_bounds"] = [ty1 + offset_y, ty2 + offset_y]
    serialized_table["column_boundaries"] = [
        round(float(b) + offset_x, 1) for b in serialized_table.get("column_boundaries", [])
    ]
    if serialized_table.get("note_column_band") is not None:
        nb0, nb1 = serialized_table["note_column_band"]
        serialized_table["note_column_band"] = [int(nb0) + offset_x, int(nb1) + offset_x]
    for row in serialized_table.get("rows", []):
        row["y"] = int(row["y"]) + offset_y
    for assoc in serialized_table.get("note_associations", []):
        if assoc.get("x") is not None:
            assoc["x"] = int(assoc["x"]) + offset_x
        if assoc.get("y") is not None:
            assoc["y"] = int(assoc["y"]) + offset_y
        if isinstance(assoc.get("bbox"), list) and len(assoc["bbox"]) == 4:
            ax1, ay1, aw, ah = assoc["bbox"]
            assoc["bbox"] = [ax1 + offset_x, ay1 + offset_y, aw, ah]
    if isinstance(serialized_table.get("summary"), dict):
        serialized_table["summary"]["bbox"] = serialized_table["bbox"]
    return serialized_table


def process_pdf_document(
    pdf_path: str | Path,
    *,
    output_dir: str | Path,
    document_id: str | None = None,
    email_id: str | None = None,
    attachment_id: str | None = None,
    pages: Sequence[int] | None = None,
    dpi: int = RENDER_DPI,
    keep_rendered_pages: bool = False,
) -> dict[str, Any]:
    """Orchestrate multi-page inspection, classification, extraction, and document reconstruction."""
    resolved_pdf = Path(pdf_path).resolve()
    if not resolved_pdf.is_file():
        raise FileNotFoundError(f"PDF not found: {resolved_pdf}")

    out_root = Path(output_dir).resolve()
    images_dir = out_root / "images"
    charts_dir = out_root / "charts"
    renders_dir = out_root / "rendered_pages"
    out_root.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)

    doc_sha256 = _compute_file_sha256(resolved_pdf)
    doc = pymupdf.open(str(resolved_pdf))
    scale = dpi / 72.0

    try:
        total_pages = len(doc)
        if pages is not None:
            target_pages = sorted({p for p in pages if 1 <= p <= total_pages})
        else:
            target_pages = list(range(1, total_pages + 1))

        seen_image_hashes: dict[str, str] = {}
        reconstructed_pages: list[dict[str, Any]] = []
        heading_hierarchy: list[dict[str, Any]] = []
        all_tables: list[dict[str, Any]] = []
        all_charts: list[dict[str, Any]] = []
        all_images: list[dict[str, Any]] = []
        all_warnings: list[str] = []
        all_errors: list[dict[str, Any]] = []

        for page_num in target_pages:
            page_warnings: list[str] = []
            try:
                page = doc[page_num - 1]
                inspection = asdict(inspect_page(page, page_num, dpi=dpi))

                # 1. Extract embedded raster images.
                page_images = extract_page_images(
                    doc,
                    page,
                    page_num,
                    output_dir=images_dir,
                    source_document=resolved_pdf.name,
                    seen_hashes=seen_image_hashes,
                    dpi=dpi,
                )

                # 2. Render once when OCR, hybrid region OCR, or visual/chart/table inspection is needed.
                page_image = None
                rendered_path: Path | None = None
                is_strictly_blank = inspection.get("content_mode") == "blank"
                needs_render = (not is_strictly_blank) and (
                    inspection["requires_ocr"]
                    or inspection.get("requires_partial_ocr")
                    or inspection["drawing_count"] > 40
                    or inspection["image_count"] > 0
                )
                if needs_render:
                    page_image = render_page_image(page, dpi=dpi)
                    rendered_path = renders_dir / f"page_{page_num:03d}_300dpi.png"
                    page_image.save(str(rendered_path), format="PNG")

                # 3. Extract tokens cleanly: native PyMuPDF, hybrid region OCR, or full-page OCR.
                hybrid_region_words: list[dict[str, Any]] = []
                hybrid_region_summaries: list[dict[str, Any]] = []
                vector_kpi_words: list[dict[str, Any]] = []
                prep_details: dict[str, Any] | None = None
                skew_angle = 0.0

                if is_strictly_blank:
                    layout_tokens = []
                    ocr_conf = 0.0
                elif inspection["has_extractable_text"]:
                    layout_tokens = _pymupdf_words_as_ocr_tokens(page, scale)
                    ocr_conf = 100.0
                    if inspection.get("requires_partial_ocr") and page_image is not None:
                        hybrid_region_words, hybrid_region_summaries = run_hybrid_region_ocr(
                            page_image,
                            inspection.get("ocr_regions") or [],
                            layout_tokens,
                        )
                        if hybrid_region_words:
                            layout_tokens = layout_tokens + hybrid_region_words
                    if page_image is not None and inspection.get("drawing_count", 0) >= 40:
                        vector_kpi_words = (
                            extract_vector_kpi_tokens(page, page_image, dpi=dpi)
                        )
                    # Vector infographics often expose their captions as native text while
                    # outlined/embedded figures remain invisible to PyMuPDF text extraction.
                    if page_image is not None and inspection.get("drawing_count", 0) >= 40:
                        token_heights = sorted(float(t["bottom"]) - float(t["top"]) for t in layout_tokens)
                        median_token_height = token_heights[len(token_heights) // 2] if token_heights else 0.0
                        native_numeric = sum(
                            any(ch.isdigit() for ch in str(t["text"]))
                            and float(t["bottom"]) - float(t["top"]) >= median_token_height * 1.45
                            for t in layout_tokens
                        )
                        native_alpha = sum(any(ch.isalpha() for ch in str(t["text"])) for t in layout_tokens)
                        if native_numeric < 6 and native_alpha >= 6:
                            visual_words, visual_conf, _rot, prep_details = run_ocr_with_fallback_detailed(
                                page_image, selective_preprocess=True
                            )
                            for word in visual_words:
                                box = tuple(float(word[k]) for k in ("left", "top", "right", "bottom"))
                                if any(
                                    _rect_overlap_ratio(box, tuple(float(t[k]) for k in ("left", "top", "right", "bottom"))) >= 0.45
                                    for t in layout_tokens
                                ):
                                    continue
                                layout_tokens.append(word)
                            ocr_conf = visual_conf
                else:
                    assert page_image is not None
                    pre_w, pre_h = float(page_image.width), float(page_image.height)
                    norm_img, detected_rot, skew_angle, orient_meta = (
                        normalize_page_orientation_and_skew(
                            page_image,
                            allow_osd=True,
                            allow_deskew=True,
                        )
                    )
                    if detected_rot or abs(skew_angle) >= 0.6:
                        page_image = norm_img
                        if rendered_path is not None:
                            page_image.save(str(rendered_path), format="PNG")
                        if detected_rot:
                            inspection["rotation"] = (inspection["rotation"] + detected_rot) % 360
                            inspection["pixel_width"] = page_image.width
                            inspection["pixel_height"] = page_image.height
                            for img_rec in page_images:
                                img_rec["bbox"] = rotate_pixel_bbox(
                                    img_rec["bbox"], detected_rot, pre_w, pre_h
                                )
                    inspection["skew_angle"] = skew_angle
                    inspection["orientation_details"] = orient_meta

                    layout_tokens, ocr_conf, _unused_rot, prep_details = run_ocr_with_fallback_detailed(
                        page_image,
                        auto_rotate=False,
                        auto_deskew=False,
                        selective_preprocess=True,
                    )
                    if inspection.get("drawing_count", 0) >= 40:
                        vector_kpi_words = (
                            extract_vector_kpi_tokens(page, page_image, dpi=dpi)
                        )

                # 4. Extract chart candidates anchored by Figure/Chart titles.
                page_charts = (
                    extract_page_charts(
                        page_image,
                        page_num,
                        ocr_words_psm3=layout_tokens,
                        output_dir=charts_dir,
                        source_document=resolved_pdf.name,
                    )
                    if page_image is not None
                    else []
                )

                # 5. Classify page multi-label content types.
                classification = classify_page(
                    inspection={**inspection, "page_number": page_num},
                    tokens=layout_tokens + vector_kpi_words,
                    images=page_images,
                    charts=page_charts,
                )

                # 6. Extract financial tables when classified as FINANCIAL_TABLE.
                page_tables: list[dict[str, Any]] = []
                excluded_bboxes: list[tuple[float, float, float, float]] = [
                    tuple(float(v) for v in c["bbox"]) for c in page_charts
                ]
                hybrid_ocr_boxes = [
                    tuple(float(v) for v in r)
                    for r in (inspection.get("ocr_regions") or [])
                ] if inspection.get("requires_partial_ocr") else []
                overlaid_raster_boxes = [
                    tuple(float(v) for v in r["bbox"])
                    for r in (inspection.get("raster_regions") or [])
                    if r.get("overlaps_digital_text")
                ]
                page_area = max(
                    1.0,
                    float(inspection.get("pixel_width", 2550))
                    * float(inspection.get("pixel_height", 3300)),
                )
                is_scanned_mode = inspection.get("content_mode") == "scanned"
                for img_rec in page_images:
                    if int(img_rec.get("width", 0)) >= 48 and int(img_rec.get("height", 0)) >= 48:
                        ib = tuple(float(v) for v in img_rec["bbox"])
                        ib_area = max(0.0, (ib[2] - ib[0]) * (ib[3] - ib[1]))
                        # Keep text extracted from scanned page canvases, hybrid OCR regions, or OCR overlays.
                        is_scanned_canvas = is_scanned_mode and (ib_area / page_area) >= 0.20
                        is_ocr_target = is_scanned_canvas or any(
                            abs(ib[0] - hb[0]) <= 5 and abs(ib[1] - hb[1]) <= 5
                            and abs(ib[2] - hb[2]) <= 5 and abs(ib[3] - hb[3]) <= 5
                            for hb in (hybrid_ocr_boxes + overlaid_raster_boxes)
                        )
                        if not is_ocr_target:
                            excluded_bboxes.append(ib)

                # 6. Extract digital, financial, non-financial, and hybrid tables with unique page IDs.
                labels = set(classification["labels"])
                digital_hints = (inspection.get("table_structure_hints") or {}).get(
                    "digital_table_candidates"
                ) or []
                chart_exclusions = [tuple(float(v) for v in c["bbox"]) for c in page_charts]

                # 6a. Native digital tables (PyMuPDF find_tables) when digital text exists.
                table_hints = inspection.get("table_structure_hints") or {}
                raw_h_rules = int(table_hints.get("horizontal_rule_count", 0) or 0)
                raw_v_rules = int(table_hints.get("vertical_rule_count", 0) or 0)
                if inspection["has_extractable_text"] and (
                    digital_hints
                    or "FINANCIAL_TABLE" in labels
                    or "NON_FINANCIAL_TABLE" in labels
                ):
                    digital_tables, dig_warnings = extract_digital_tables(
                        page,
                        page_num,
                        dpi=dpi,
                        document_id=document_id,
                        excluded_bboxes=chart_exclusions,
                        allow_text_strategy=bool("NON_FINANCIAL_TABLE" in labels),
                        start_index=len(page_tables) + 1,
                    )
                    page_warnings.extend(dig_warnings)
                    all_warnings.extend(dig_warnings)
                    for tbl in digital_tables:
                        page_tables.append(tbl)
                        excluded_bboxes.append(tuple(float(v) for v in tbl["bbox"]))
                elif (
                    inspection["has_extractable_text"]
                    and raw_h_rules >= 3
                    and raw_v_rules >= 3
                    and not digital_hints
                ):
                    msg = f"Skipped empty or header-only ruled table grid on page {page_num}."
                    page_warnings.append(msg)
                    all_warnings.append(msg)

                # 6b. Hybrid-page scanned image regions containing financial or general tables.
                if inspection.get("requires_partial_ocr") and page_image is not None:
                    img_w, img_h = float(page_image.width), float(page_image.height)
                    existing_table_boxes = [t["bbox"] for t in page_tables]
                    for reg_idx, reg_box in enumerate(inspection.get("ocr_regions") or []):
                        if any(rect_overlap_ratio(reg_box, tb) >= 0.35 for tb in existing_table_boxes):
                            continue
                        reg_tokens = [
                            w
                            for w in hybrid_region_words
                            if w.get("ocr_region_index") == reg_idx
                        ]
                        if len(reg_tokens) < 4:
                            continue
                        cw = max(1.0, float(reg_box[2]) - float(reg_box[0]))
                        ch = max(1.0, float(reg_box[3]) - float(reg_box[1]))
                        rel_tokens = [
                            {
                                **w,
                                "left": float(w["left"]) - float(reg_box[0]),
                                "right": float(w["right"]) - float(reg_box[0]),
                                "top": float(w["top"]) - float(reg_box[1]),
                                "bottom": float(w["bottom"]) - float(reg_box[1]),
                            }
                            for w in reg_tokens
                        ]
                        is_reg_fin, _, _ = _detect_financial_table_signal(
                            # Expand vertical band on region crop so top/bottom headers aren't clipped.
                            [
                                {**rt, "top": rt["top"] + ch * 0.10, "bottom": rt["bottom"] + ch * 0.10}
                                for rt in rel_tokens
                            ],
                            cw,
                            ch * 1.25,
                            [],
                        )
                        if is_reg_fin:
                            rx1 = max(0, int(reg_box[0]) - 8)
                            ry1 = max(0, int(reg_box[1]) - 8)
                            rx2 = min(page_image.width, int(round(reg_box[2])) + 8)
                            ry2 = min(page_image.height, int(round(reg_box[3])) + 8)
                            crop_img = page_image.crop((rx1, ry1, rx2, ry2))
                            crop_path = renders_dir / f"page_{page_num:03d}_reg_{reg_idx:02d}.png"
                            crop_img.save(str(crop_path), format="PNG")
                            try:
                                crop_res = run_financial_table_pipeline(
                                    crop_path,
                                    precomputed_image=crop_img,
                                )
                                ser = _serialize_financial_table(
                                    crop_res,
                                    page_num,
                                    rel_tokens,
                                    table_id=f"p{page_num}_table_{len(page_tables) + 1}",
                                    document_id=document_id,
                                )
                                _offset_serialized_table(
                                    ser,
                                    rx1,
                                    ry1,
                                    table_id=f"p{page_num}_table_{len(page_tables) + 1}",
                                    extraction_method="hybrid_region_financial_table_pipeline",
                                )
                                if ser["rows"]:
                                    page_tables.append(ser)
                                    excluded_bboxes.append(tuple(float(v) for v in ser["bbox"]))
                                    existing_table_boxes.append(ser["bbox"])
                            except Exception as hybrid_tbl_exc:
                                msg = f"Hybrid region financial table extraction failed on page {page_num}: {hybrid_tbl_exc}"
                                page_warnings.append(msg)
                                all_warnings.append(msg)
                            finally:
                                if crop_path.exists() and not keep_rendered_pages:
                                    try:
                                        os.remove(crop_path)
                                    except OSError:
                                        pass
                        else:
                            gen_tbl, gen_warn = extract_scanned_general_table(
                                reg_tokens,
                                page_num,
                                image_width=img_w,
                                image_height=img_h,
                                document_id=document_id,
                                region_bbox=reg_box,
                                start_index=len(page_tables) + 1,
                                extraction_method="hybrid_region_general_table",
                            )
                            page_warnings.extend(gen_warn)
                            all_warnings.extend(gen_warn)
                            if gen_tbl is not None:
                                page_tables.append(gen_tbl)
                                excluded_bboxes.append(tuple(float(v) for v in gen_tbl["bbox"]))
                                existing_table_boxes.append(gen_tbl["bbox"])

                # 6c. Scanned financial tables or borderless digital financial tables without find_tables match.
                if "FINANCIAL_TABLE" in labels and not any(
                    t.get("table_type") == "financial" for t in page_tables
                ):
                    if rendered_path is None:
                        page_image = render_page_image(page, dpi=dpi)
                        rendered_path = renders_dir / f"page_{page_num:03d}_300dpi.png"
                        page_image.save(str(rendered_path), format="PNG")
                    try:
                        table_res = run_financial_table_pipeline(
                            rendered_path,
                            precomputed_tokens=(
                                layout_tokens if inspection["has_extractable_text"] else None
                            ),
                            precomputed_image=page_image,
                        )
                        serialized_table = _serialize_financial_table(
                            table_res,
                            page_num,
                            layout_tokens,
                            table_id=f"p{page_num}_table_{len(page_tables) + 1}",
                            document_id=document_id,
                        )
                        page_tables.append(serialized_table)
                        excluded_bboxes.append(
                            tuple(float(v) for v in serialized_table["bbox"])
                        )
                    except Exception as table_exc:
                        msg = f"Financial table extraction failed on page {page_num}: {table_exc}"
                        page_warnings.append(msg)
                        all_warnings.append(msg)

                # 6d. Scanned non-financial general tables.
                if "NON_FINANCIAL_TABLE" in labels and not page_tables:
                    img_w = float(page_image.width) if page_image is not None else float(inspection["pixel_width"])
                    img_h = float(page_image.height) if page_image is not None else float(inspection["pixel_height"])
                    gen_tbl, gen_warn = extract_scanned_general_table(
                        layout_tokens,
                        page_num,
                        image_width=img_w,
                        image_height=img_h,
                        document_id=document_id,
                        excluded_bboxes=excluded_bboxes,
                        start_index=len(page_tables) + 1,
                        extraction_method="ocr_general_table",
                    )
                    page_warnings.extend(gen_warn)
                    all_warnings.extend(gen_warn)
                    if gen_tbl is not None:
                        page_tables.append(gen_tbl)
                        excluded_bboxes.append(tuple(float(v) for v in gen_tbl["bbox"]))

                # 7. Extract narrative text excluding tables, charts, and embedded images.
                narrative = extract_narrative_content(
                    page,
                    page_num,
                    has_extractable_text=inspection["has_extractable_text"],
                    page_image=page_image,
                    ocr_words_psm3=layout_tokens,
                    ocr_confidence=ocr_conf,
                    hybrid_region_words=hybrid_region_words,
                    hybrid_region_summaries=hybrid_region_summaries,
                    excluded_bboxes=excluded_bboxes,
                    preprocessing_details=prep_details,
                    applied_rotation_override=inspection["rotation"],
                    skew_angle=skew_angle,
                    dpi=dpi,
                )
                page_warnings.extend(narrative.get("warnings", []))

                if rendered_path is not None and not keep_rendered_pages and rendered_path.exists():
                    try:
                        os.remove(rendered_path)
                    except OSError:
                        pass

                for h in narrative.get("headings", []):
                    heading_hierarchy.append(
                        {
                            "page_number": page_num,
                            "level": h["level"],
                            "text": h["text"],
                            "bbox": h["bbox"],
                        }
                    )

                all_tables.extend(page_tables)
                all_charts.extend(page_charts)
                all_images.extend(page_images)
                all_warnings.extend(narrative.get("warnings", []))

                reconstructed_pages.append(
                    {
                        "page_number": page_num,
                        "printed_page_number": narrative.get("printed_page_number"),
                        "status": "COMPLETED",
                        "error": None,
                        "inspection": inspection,
                        "classification": classification,
                        "routing": classification.get("routing"),
                        "narrative": narrative,
                        "tables": page_tables,
                        "charts": page_charts,
                        "images": page_images,
                        "warnings": page_warnings,
                    }
                )
            except Exception as page_exc:
                err_rec = {
                    "page_number": page_num,
                    "error": str(page_exc),
                }
                all_errors.append(err_rec)
                reconstructed_pages.append(
                    {
                        "page_number": page_num,
                        "printed_page_number": None,
                        "status": "FAILED",
                        "error": str(page_exc),
                        "inspection": None,
                        "classification": {
                            "labels": ["UNKNOWN"],
                            "primary_label": "UNKNOWN",
                            "confidence": 0.0,
                            "routing": None,
                            "evidence": {},
                        },
                        "routing": None,
                        "narrative": None,
                        "tables": [],
                        "charts": [],
                        "images": [],
                        "warnings": [],
                    }
                )

        if not keep_rendered_pages and renders_dir.exists():
            try:
                renders_dir.rmdir()
            except OSError:
                pass

        doc_meta: dict[str, Any] = {
            "document_id": document_id,
            "file_name": resolved_pdf.name,
            "file_path": str(resolved_pdf),
            "file_sha256": doc_sha256,
            "total_pages": total_pages,
            "processed_pages": sum(
                1 for p in reconstructed_pages if p["status"] == "COMPLETED"
            ),
            "failed_pages": sum(
                1 for p in reconstructed_pages if p["status"] == "FAILED"
            ),
            "pdf_metadata": dict(doc.metadata or {}),
        }
        if email_id is not None:
            doc_meta["email_id"] = email_id
        if attachment_id is not None:
            doc_meta["attachment_id"] = attachment_id

        return {
            "document_metadata": doc_meta,
            "heading_hierarchy": heading_hierarchy,
            "pages": reconstructed_pages,
            "tables": all_tables,
            "charts": all_charts,
            "images": all_images,
            "warnings": all_warnings,
            "errors": all_errors,
        }
    finally:
        doc.close()
