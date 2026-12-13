"""Native digital (PyMuPDF find_tables) and scanned general table extraction (Phase 2.3 MVP)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Sequence

import pymupdf

TABLES_DIR = Path(__file__).resolve().parent
DOC_PROC_DIR = TABLES_DIR.parent
for p in (str(TABLES_DIR), str(DOC_PROC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from note_column_detection import is_numeric_token  # noqa: E402
from table_validation import validate_general_table  # noqa: E402


NUMERIC_CELL_RE = re.compile(
    r"^\s*[-+]?(?:£|\$|€)?\s*\(?\s*\d[\d,]*(?:\.\d+)?%?\)?\s*$"
)
NOTE_HEADER_RE = re.compile(r"^(?:note|notes|ref)\.?$", re.IGNORECASE)
SUBHEADER_KEYWORD_RE = re.compile(
    r"^(?:note|notes|ref|£m|£'000|£000|\$m|€m|%|restated|core|group|total|year)$",
    re.IGNORECASE,
)
DASH_TOKENS = frozenset({"-", "—", "–"})


def rect_overlap_ratio(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Return intersection area divided by the smaller box area."""
    ax1, ay1, ax2, ay2 = (float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3]))
    bx1, by1, bx2, by2 = (float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3]))
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    min_area = max(1.0, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))
    return inter / min_area


def _clean_cell_text(raw: Any) -> str:
    if raw is None:
        return ""
    return re.sub(r"\s+", " ", str(raw)).strip()


def _looks_like_financial_cell(text: str) -> bool:
    clean = text.strip()
    if not clean:
        return False
    if clean in DASH_TOKENS:
        return True
    if is_numeric_token(clean) or NUMERIC_CELL_RE.fullmatch(clean):
        return True
    return False


def _detect_matrix_table_type(
    column_labels: Sequence[str],
    body_rows: Sequence[Sequence[str]],
) -> str:
    """Classify an extracted table matrix as 'financial' or 'non_financial'."""
    if not body_rows or len(column_labels) < 2:
        return "non_financial"

    total_non_empty = 0
    numeric_or_dash = 0
    currency_hits = 0
    for lbl in column_labels:
        if any(tok in lbl.lower() for tok in ("£", "$", "€", "£m", "£'000", "£000")):
            currency_hits += 1

    # Inspect columns 1..N (excluding first column if it holds row descriptions).
    start_col = 1 if len(column_labels) >= 2 else 0
    for row in body_rows:
        for val in row[start_col:]:
            clean = val.strip()
            if not clean:
                continue
            total_non_empty += 1
            if _looks_like_financial_cell(clean):
                numeric_or_dash += 1
            if any(sym in clean for sym in ("£", "$", "€", "(", ",")):
                currency_hits += 1

    if total_non_empty == 0:
        return "non_financial"
    ratio = numeric_or_dash / total_non_empty
    if ratio >= 0.50 and (numeric_or_dash >= 3 or currency_hits >= 1):
        return "financial"
    return "non_financial"


def _is_secondary_header_row(row: Sequence[str], num_cols: int) -> bool:
    """Detect unit/note sub-header rows (e.g. 'Note | £m | £m') directly below primary headers."""
    padded = list(row) + [""] * max(0, num_cols - len(row))
    non_empty = [c.strip() for c in padded if c.strip()]
    if not non_empty:
        return False
    if any(_looks_like_financial_cell(c) for c in non_empty):
        return False
    col0_empty = not padded[0].strip()
    kw_hits = sum(
        1 for c in non_empty if SUBHEADER_KEYWORD_RE.match(c.strip("().:"))
    )
    return (col0_empty and kw_hits >= 1) or (kw_hits >= 2 and all(len(c) <= 18 for c in non_empty))


def _normalize_matrix_rows(
    column_labels: list[str],
    body_rows: list[list[str]],
    *,
    bbox: list[int],
    source: str,
    extraction_method: str,
    document_id: str | None,
    page_number: int,
    table_id: str,
    table_type: str,
    row_y_coords: Sequence[int] | None = None,
    confidence: float = 100.0,
) -> dict[str, Any]:
    """Convert raw header + body cell matrices into ExtractedTable-compatible schema."""
    num_raw_cols = len(column_labels)
    header_tiers: list[str] = [" | ".join(column_labels)] if any(column_labels) else []
    merged_labels = list(column_labels)

    if len(body_rows) >= 2 and _is_secondary_header_row(body_rows[0], num_raw_cols):
        sub_row = list(body_rows[0]) + [""] * max(0, num_raw_cols - len(body_rows[0]))
        header_tiers.append(" | ".join(c.strip() for c in sub_row))
        for idx in range(num_raw_cols):
            sub_val = sub_row[idx].strip()
            if sub_val:
                merged_labels[idx] = (
                    f"{merged_labels[idx]} {sub_val}".strip()
                    if merged_labels[idx]
                    else sub_val
                )
        body_rows = body_rows[1:]

    y1, y2 = bbox[1], bbox[3]
    row_step = max(24.0, (y2 - y1) / max(1, len(body_rows) + 1))

    # For digital financial tables with a text description column, expose description/notes cleanly.
    split_financial_lead = False
    note_col_idx: int | None = None
    if table_type == "financial" and num_raw_cols >= 3:
        col0_vals = [r[0].strip() for r in body_rows if len(r) > 0 and r[0].strip()]
        col0_alpha = sum(1 for v in col0_vals if any(ch.isalpha() for ch in v) and not _looks_like_financial_cell(v))
        if col0_vals and (col0_alpha / len(col0_vals)) >= 0.55:
            split_financial_lead = True
            if num_raw_cols >= 4 and NOTE_HEADER_RE.match(merged_labels[1].strip()):
                note_col_idx = 1

    if split_financial_lead:
        value_col_indices = [
            idx
            for idx in range(1, num_raw_cols)
            if idx != note_col_idx
        ]
    else:
        value_col_indices = list(range(num_raw_cols))

    effective_labels = [
        merged_labels[idx] if merged_labels[idx] else f"Col{pos}"
        for pos, idx in enumerate(value_col_indices, start=1)
    ]
    num_columns = len(effective_labels)

    pre_rows: list[dict[str, Any]] = []
    for row_idx, raw_row in enumerate(body_rows, start=1):
        padded = list(raw_row) + [""] * max(0, num_raw_cols - len(raw_row))
        row_y = (
            int(row_y_coords[row_idx - 1])
            if row_y_coords and row_idx - 1 < len(row_y_coords)
            else int(round(y1 + row_idx * row_step))
        )
        lead_desc = (
            padded[0].strip()
            if split_financial_lead
            else next((c.strip() for c in padded if c.strip()), f"Row {row_idx}")
        )
        notes_list: list[dict[str, Any]] = []
        if note_col_idx is not None:
            ntext = padded[note_col_idx].strip()
            if ntext:
                notes_list.append(
                    {
                        "text": ntext,
                        "original_text": ntext,
                        "note_type": "numeric" if re.fullmatch(r"\d+(?:\.\d+)?", ntext) else "textual",
                        "ocr_confidence": confidence,
                        "association_confidence": 1.0,
                        "status": "MATCHED",
                        "needs_review": False,
                    }
                )

        cells: dict[str, dict[str, Any]] = {}
        for out_pos, src_idx in enumerate(value_col_indices, start=1):
            val = padded[src_idx].strip()
            if not val:
                cells[str(out_pos)] = {
                    "text": None,
                    "status": "EMPTY",
                    "confidence": confidence,
                    "source": source,
                }
            else:
                cells[str(out_pos)] = {
                    "text": val,
                    "confidence": confidence,
                    "source": source,
                    "is_dash": val in DASH_TOKENS,
                }

        pre_rows.append(
            {
                "row_number": row_idx,
                "y": row_y,
                "description": lead_desc or f"Row {row_idx}",
                "notes": notes_list,
                "cells": cells,
                "unassigned_tokens": [],
            }
        )

    validation = validate_general_table(
        num_columns=num_columns,
        rows=pre_rows,
        column_labels=effective_labels,
    )
    for row_obj, row_val in zip(pre_rows, validation["row_validations"]):
        row_obj["validation"] = {
            "status": row_val["status"],
            "issues": row_val["issues"],
        }

    return {
        "table_id": table_id,
        "page_number": page_number,
        "document_id": document_id,
        "table_type": table_type,
        "bbox": bbox,
        "num_columns": num_columns,
        "column_boundaries": [],
        "note_column_band": None,
        "table_y_bounds": [bbox[1], bbox[3]],
        "header_lines": header_tiers,
        "column_labels": effective_labels,
        "rows": pre_rows,
        "note_associations": [],
        "review_items": {
            "table_validation_issues": validation["issues"],
            "is_empty_or_malformed": validation["is_empty_or_malformed"],
        },
        "summary": {
            "logical_rows": len(pre_rows),
            "financial_columns": num_columns if table_type == "financial" else 0,
            "num_columns": num_columns,
            "table_type": table_type,
            "document_id": document_id,
            "bbox": bbox,
            "non_empty_cells": validation["non_empty_cells"],
            "empty_cells": validation["empty_cells"],
            "is_valid": validation["is_valid"],
            "is_empty_or_malformed": validation["is_empty_or_malformed"],
        },
        "extraction_method": extraction_method,
        "_validation": validation,
    }


def _rows_look_like_prose(raw_rows: Sequence[Sequence[str]]) -> bool:
    """Reject borderless text-strategy false positives caused by multi-column prose paragraphs."""
    word_counts: list[int] = []
    for row in raw_rows:
        for cell in row:
            words = cell.strip().split()
            if words:
                word_counts.append(len(words))
    if not word_counts:
        return True
    avg_words = sum(word_counts) / len(word_counts)
    long_cells = sum(1 for c in word_counts if c >= 9)
    return avg_words > 6.5 or (long_cells / len(word_counts)) > 0.35


def extract_digital_tables(
    page: pymupdf.Page,
    page_number: int,
    *,
    dpi: int = 300,
    document_id: str | None = None,
    excluded_bboxes: Sequence[Sequence[float]] = (),
    allow_text_strategy: bool = False,
    start_index: int = 1,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Extract 1..N native digital tables from a PyMuPDF page using Page.find_tables()."""
    if not hasattr(page, "find_tables"):
        return [], []

    scale = dpi / 72.0
    warnings: list[str] = []
    strategy_used = "lines"
    found_tables = []

    try:
        finder = page.find_tables()
        found_tables = list(getattr(finder, "tables", []) or [])
    except Exception as exc:
        warnings.append(f"PyMuPDF line table detection error on page {page_number}: {exc}")
        found_tables = []

    if not found_tables and allow_text_strategy:
        try:
            finder_txt = page.find_tables(
                vertical_strategy="text",
                horizontal_strategy="text",
            )
            candidates = list(getattr(finder_txt, "tables", []) or [])
            for tbl in candidates:
                extracted_probe = tbl.extract() or []
                if (
                    int(getattr(tbl, "col_count", 0) or 0) >= 2
                    and len(extracted_probe) >= 3
                    and not _rows_look_like_prose(extracted_probe)
                ):
                    found_tables.append(tbl)
            if found_tables:
                strategy_used = "text"
        except Exception:
            pass

    # Sort deterministically top-to-bottom, left-to-right.
    found_tables.sort(key=lambda t: (float(t.bbox[1]), float(t.bbox[0])))

    results: list[dict[str, Any]] = []
    next_idx = start_index
    for tbl in found_tables:
        # Note: PyMuPDF find_tables().bbox is already in rotated display points.
        raw_bbox = [
            max(0, round(float(tbl.bbox[0]) * scale)),
            max(0, round(float(tbl.bbox[1]) * scale)),
            max(1, round(float(tbl.bbox[2]) * scale)),
            max(1, round(float(tbl.bbox[3]) * scale)),
        ]
        if any(rect_overlap_ratio(raw_bbox, ex) >= 0.45 for ex in excluded_bboxes):
            continue

        extracted = tbl.extract() or []
        clean_rows = [[_clean_cell_text(cell) for cell in row] for row in extracted]
        # Drop completely empty separator rows at edges.
        clean_rows = [r for r in clean_rows if any(c for c in r)]

        if not clean_rows:
            warnings.append(
                f"Skipped empty table grid at {raw_bbox} on page {page_number}."
            )
            continue

        col_count = max(len(r) for r in clean_rows)
        if col_count < 2:
            warnings.append(
                f"Skipped malformed single-column table candidate at {raw_bbox} on page {page_number}."
            )
            continue

        header_names = []
        hdr_obj = getattr(tbl, "header", None)
        if hdr_obj is not None and getattr(hdr_obj, "names", None):
            header_names = [_clean_cell_text(h) for h in hdr_obj.names]

        has_external_hdr = bool(hdr_obj and getattr(hdr_obj, "external", False))
        if header_names and len(header_names) == col_count and any(header_names):
            column_labels = header_names
            if not has_external_hdr and len(clean_rows) >= 2:
                # Internal header row is clean_rows[0] when not external.
                body_rows = clean_rows[1:]
            elif has_external_hdr:
                body_rows = clean_rows
            else:
                body_rows = clean_rows[1:] if len(clean_rows) >= 2 else clean_rows
        else:
            column_labels = [
                c if c else f"Col{i}" for i, c in enumerate(clean_rows[0], start=1)
            ]
            body_rows = clean_rows[1:] if len(clean_rows) >= 2 else []

        if not body_rows:
            warnings.append(
                f"Skipped empty/header-only table at {raw_bbox} on page {page_number}."
            )
            continue

        table_type = _detect_matrix_table_type(column_labels, body_rows)
        table_dict = _normalize_matrix_rows(
            column_labels=column_labels,
            body_rows=body_rows,
            bbox=raw_bbox,
            source="pymupdf_find_tables",
            extraction_method=(
                "pymupdf_find_tables"
                if strategy_used == "lines"
                else "pymupdf_find_tables_text"
            ),
            document_id=document_id,
            page_number=page_number,
            table_id=f"p{page_number}_table_{next_idx}",
            table_type=table_type,
            confidence=100.0,
        )
        validation = table_dict.pop("_validation")
        if validation["is_empty_or_malformed"]:
            warnings.append(
                f"Skipped empty/malformed digital table on page {page_number}: {'; '.join(validation['issues'])}"
            )
            continue

        results.append(table_dict)
        next_idx += 1

    return results, warnings


def extract_scanned_general_table(
    tokens: Sequence[dict[str, Any]],
    page_number: int,
    *,
    image_width: float,
    image_height: float,
    document_id: str | None = None,
    excluded_bboxes: Sequence[Sequence[float]] = (),
    region_bbox: Sequence[float] | None = None,
    start_index: int = 1,
    extraction_method: str = "ocr_general_table",
) -> tuple[dict[str, Any] | None, list[str]]:
    """Reconstruct a general (non-financial) multi-column table from OCR tokens."""
    warnings: list[str] = []
    body_tokens: list[dict[str, Any]] = []
    rx1, ry1, rx2, ry2 = (
        (float(region_bbox[0]), float(region_bbox[1]), float(region_bbox[2]), float(region_bbox[3]))
        if region_bbox is not None
        else (0.0, image_height * 0.07, image_width, image_height * 0.92)
    )

    for tok in tokens:
        left = float(tok["left"])
        right = float(tok["right"])
        top = float(tok["top"])
        bottom = float(tok["bottom"])
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
            continue
        if any(
            float(ex[0]) <= cx <= float(ex[2]) and float(ex[1]) <= cy <= float(ex[3])
            for ex in excluded_bboxes
        ):
            continue
        txt = str(tok.get("text", "")).strip()
        if txt:
            body_tokens.append(
                {
                    "text": txt,
                    "left": left,
                    "right": right,
                    "top": top,
                    "bottom": bottom,
                    "cy": cy,
                    "confidence": float(tok.get("confidence", 85.0)),
                }
            )

    if len(body_tokens) < 4:
        return None, warnings

    # Group tokens into visual rows.
    rows: list[list[dict[str, Any]]] = []
    for tok in sorted(body_tokens, key=lambda t: (t["cy"], t["left"])):
        if not rows or abs(tok["cy"] - rows[-1][0]["cy"]) > 18.0:
            rows.append([tok])
        else:
            rows[-1].append(tok)

    cell_gap = max(42.0, image_width * 0.022)
    row_cells: list[tuple[int, list[dict[str, Any]]]] = []
    for r in rows:
        ordered = sorted(r, key=lambda t: t["left"])
        cells: list[list[dict[str, Any]]] = [[ordered[0]]]
        for tok in ordered[1:]:
            if (tok["left"] - cells[-1][-1]["right"]) >= cell_gap:
                cells.append([tok])
            else:
                cells[-1].append(tok)
        if len(cells) >= 2:
            merged_cells = [
                {
                    "text": " ".join(x["text"] for x in cell),
                    "left": min(x["left"] for x in cell),
                    "right": max(x["right"] for x in cell),
                    "confidence": sum(x["confidence"] for x in cell) / len(cell),
                }
                for cell in cells
            ]
            row_y = round(sum(x["cy"] for x in ordered) / len(ordered))
            row_cells.append((row_y, merged_cells))

    if len(row_cells) < 2:
        return None, warnings

    # Cluster cell left-edges across rows into column anchors.
    anchor_gap = max(55.0, image_width * 0.035)
    sorted_lefts = sorted(cell["left"] for _y, rcells in row_cells for cell in rcells)
    clusters: list[list[float]] = [[sorted_lefts[0]]]
    for lx in sorted_lefts[1:]:
        if lx - clusters[-1][-1] <= anchor_gap:
            clusters[-1].append(lx)
        else:
            clusters.append([lx])

    col_clusters = [cl for cl in clusters if len(cl) >= 2]
    if len(col_clusters) < 2:
        return None, warnings

    col_centers = [sum(cl) / len(cl) for cl in col_clusters]
    num_cols = len(col_centers)

    matrix: list[list[str]] = []
    row_ys: list[int] = []
    confs: list[float] = []
    for row_y, rcells in row_cells:
        row_arr = [""] * num_cols
        for cell in rcells:
            nearest_idx = min(range(num_cols), key=lambda idx: abs(cell["left"] - col_centers[idx]))
            row_arr[nearest_idx] = (
                f"{row_arr[nearest_idx]} {cell['text']}".strip()
                if row_arr[nearest_idx]
                else cell["text"]
            )
            confs.append(float(cell["confidence"]))
        if any(row_arr):
            matrix.append(row_arr)
            row_ys.append(row_y)

    if len(matrix) < 2:
        return None, warnings

    column_labels = [c if c else f"Col{i}" for i, c in enumerate(matrix[0], start=1)]
    body_rows = matrix[1:]
    body_ys = row_ys[1:]

    bx1 = max(0, round(min(t["left"] for t in body_tokens)) - 10)
    by1 = max(0, round(min(t["top"] for t in body_tokens)) - 10)
    bx2 = min(round(image_width), round(max(t["right"] for t in body_tokens)) + 10)
    by2 = min(round(image_height), round(max(t["bottom"] for t in body_tokens)) + 10)

    avg_conf = round(sum(confs) / len(confs), 2) if confs else 80.0
    table_type = _detect_matrix_table_type(column_labels, body_rows)
    table_dict = _normalize_matrix_rows(
        column_labels=column_labels,
        body_rows=body_rows,
        bbox=[bx1, by1, bx2, by2],
        source="tesseract",
        extraction_method=extraction_method,
        document_id=document_id,
        page_number=page_number,
        table_id=f"p{page_number}_table_{start_index}",
        table_type=table_type,
        row_y_coords=body_ys,
        confidence=avg_conf,
    )
    validation = table_dict.pop("_validation")
    if validation["is_empty_or_malformed"]:
        warnings.append(
            f"Skipped empty/malformed OCR table on page {page_number}: {'; '.join(validation['issues'])}"
        )
        return None, warnings

    return table_dict, warnings
