"""Unified orchestration pipeline for financial table extraction from PDF page images.

Coordinates existing extraction, note-column detection, Y-coordinate row association,
and structural validation components without duplicating extraction logic or running
redundant full-page OCR passes.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, Sequence

import cv2
from PIL import Image
import pytesseract

TABLES_DIR = Path(__file__).resolve().parent
if str(TABLES_DIR) not in sys.path:
    sys.path.insert(0, str(TABLES_DIR))

from dash_detection import detect_horizontal_marks  # noqa: E402
from financial_ocr_recovery import (  # noqa: E402
    recover_financial_cells,
    recover_truncated_descriptions,
)
from note_column_detection import (  # noqa: E402
    BACKEND_ROOT,
    DEFAULT_IMAGE,
    TESSERACT_EXE,
    OCRToken,
    cluster_by_x,
    detect_note_column,
    extract_ocr_tokens,
    is_numeric_token,
)
from note_row_association import (  # noqa: E402
    AssociationRecord,
    associate_notes_to_rows,
)
from table_reconstruction import (  # noqa: E402
    BOUNDARIES as DEFAULT_COLUMN_BOUNDARIES,
    MAX_X as DEFAULT_MAX_X,
    MAX_Y as DEFAULT_MAX_Y,
    MIN_X as DEFAULT_MIN_X,
    MIN_Y as DEFAULT_MIN_Y,
    NOTE_MAX_X as DEFAULT_NOTE_MAX_X,
    NOTE_MIN_X as DEFAULT_NOTE_MIN_X,
    add_detected_dashes,
    extract_words,
    group_visual_rows,
    merge_logical_rows,
)
from table_validation import validate_table  # noqa: E402


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration options for running the financial table extraction pipeline."""

    tesseract_cmd: Path = TESSERACT_EXE
    full_page_psm: int = 11
    enable_dash_detection: bool = True
    suppress_helper_stdout: bool = True
    column_boundaries: tuple[float, ...] | None = None
    financial_min_x: int | None = None
    financial_max_x: int | None = None
    table_y_bounds: tuple[int, int] | None = None


@dataclass(frozen=True)
class FinancialTableResult:
    """Structured output returned by the financial table extraction pipeline."""

    image_path: Path
    note_column_band: tuple[int, int] | None
    table_y_bounds: tuple[int, int] | None
    column_boundaries: tuple[float, ...]
    geometry_info: dict[str, float]
    rows: list[dict[str, Any]]
    note_associations: list[dict[str, Any]]
    association_records: list[AssociationRecord]
    validation_results: list[dict[str, Any]]
    review_items: dict[str, list[Any]] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


def resolve_image_path(image_path: str | Path) -> Path:
    """Resolve an input image path against CWD or the backend root."""
    candidate = Path(image_path)
    if candidate.is_file():
        return candidate.resolve()
    backend_candidate = BACKEND_ROOT / candidate
    if backend_candidate.is_file():
        return backend_candidate.resolve()
    raise FileNotFoundError(f"Input image not found: {image_path}")


@dataclass(frozen=True)
class _ColumnSignal:
    """Multi-source horizontal signal (header, numeric cell, or OpenCV dash)."""

    x_left: int
    x_right: int
    kind: str  # "numeric", "dash", or "header"


def infer_financial_columns(
    image_path: Path,
    image_width: int,
    image_height: int,
    all_tokens: Sequence[OCRToken],
    numeric_tokens: Sequence[OCRToken],
    note_band: tuple[int, int] | None,
    note_tokens: Sequence[OCRToken],
    y_bounds: tuple[int, int] | None,
    config: PipelineConfig,
) -> tuple[tuple[float, ...], int, int, int]:
    """Infer financial column boundaries from headers, body numbers, and OpenCV dashes."""
    top_y, bottom_y = y_bounds if y_bounds is not None else (DEFAULT_MIN_Y, DEFAULT_MAX_Y)
    note_right_edges = [note_band[1]] if note_band is not None else [DEFAULT_NOTE_MAX_X]
    note_right_edges.extend(token.left + token.width for token in note_tokens)
    note_right = max(note_right_edges)

    if config.financial_min_x is not None:
        search_min_x = config.financial_min_x
    elif note_band is not None:
        search_min_x = note_right + 12
    else:
        right_body_numbers = [
            token
            for token in numeric_tokens
            if top_y <= token.center_y <= bottom_y
            and token.center_x > image_width * 0.28
        ]
        num_clusters = cluster_by_x(right_body_numbers, image_width)
        dense_clusters = [c for c in num_clusters if len(c) >= 3]
        if not dense_clusters:
            dense_clusters = [c for c in num_clusters if len(c) >= 2]
        search_min_x = (
            min(token.left for token in dense_clusters[0]) - 25
            if dense_clusters
            else DEFAULT_MIN_X
        )
    search_max_x = (
        config.financial_max_x
        if config.financial_max_x is not None
        else image_width
    )

    if config.column_boundaries is not None:
        boundaries = tuple(float(b) for b in config.column_boundaries)
        return (
            boundaries,
            len(boundaries) + 1,
            search_min_x,
            config.financial_max_x if config.financial_max_x is not None else DEFAULT_MAX_X,
        )

    signals: list[_ColumnSignal] = []

    # 1. Body numeric tokens inside the table body right of the note column.
    for token in numeric_tokens:
        if (
            top_y <= token.center_y <= bottom_y
            and search_min_x <= token.center_x <= search_max_x
        ):
            signals.append(
                _ColumnSignal(token.left, token.left + token.width, "numeric")
            )

    # 2. Bottom-tier column header tokens (right-aligned with data columns).
    header_top = max(0, top_y - 110)
    max_header_width = image_width * 0.14
    for token in all_tokens:
        if (
            header_top <= token.center_y <= top_y
            and search_min_x <= token.center_x <= search_max_x
            and token.width <= max_header_width
        ):
            signals.append(
                _ColumnSignal(token.left, token.left + token.width, "header")
            )

    # 3. OpenCV horizontal dash placeholders inside the table body.
    if config.enable_dash_detection:
        cv_img = cv2.imread(str(image_path))
        if cv_img is not None:
            y1 = min(image_height, max(0, top_y + 10))
            y2 = min(image_height, max(y1 + 1, bottom_y))
            x1 = min(image_width, max(0, search_min_x))
            x2 = min(image_width, max(x1 + 1, search_max_x))
            body_crop = cv_img[y1:y2, x1:x2]
            for mark in detect_horizontal_marks(body_crop):
                if mark["width"] >= 10 and mark["aspect_ratio"] >= 3.0:
                    cx = mark["x"] + x1
                    half_w = mark["width"] / 2
                    signals.append(
                        _ColumnSignal(
                            round(cx - half_w),
                            round(cx + half_w),
                            "dash",
                        )
                    )

    if not signals:
        boundaries = tuple(float(b) for b in DEFAULT_COLUMN_BOUNDARIES)
        return (
            boundaries,
            len(boundaries) + 1,
            config.financial_min_x if config.financial_min_x is not None else DEFAULT_MIN_X,
            config.financial_max_x if config.financial_max_x is not None else DEFAULT_MAX_X,
        )

    # Cluster right-aligned column signals by right edge (x_right).
    max_right_gap = max(35.0, image_width * 0.025)
    ordered = sorted(signals, key=lambda sig: sig.x_right)
    clusters: list[list[_ColumnSignal]] = [[ordered[0]]]
    for sig in ordered[1:]:
        if sig.x_right - clusters[-1][-1].x_right <= max_right_gap:
            clusters[-1].append(sig)
        else:
            clusters.append([sig])

    # Keep genuine column clusters supported by body tokens (numeric or dash) or >=3 signals.
    column_clusters = [
        cluster
        for cluster in clusters
        if len(cluster) >= 3
        and sum(1 for sig in cluster if sig.kind in {"numeric", "dash"}) >= 2
    ]

    if len(column_clusters) < 2:
        boundaries = tuple(float(b) for b in DEFAULT_COLUMN_BOUNDARIES)
        return (
            boundaries,
            len(boundaries) + 1,
            config.financial_min_x if config.financial_min_x is not None else DEFAULT_MIN_X,
            config.financial_max_x if config.financial_max_x is not None else DEFAULT_MAX_X,
        )

    def _body_bounds(cluster: Sequence[_ColumnSignal]) -> tuple[int, int]:
        body = [sig for sig in cluster if sig.kind in {"numeric", "dash"}]
        items = body if body else cluster
        return min(sig.x_left for sig in items), max(sig.x_right for sig in items)

    col_bounds = [_body_bounds(cluster) for cluster in column_clusters]
    boundaries_list = [
        round((col_bounds[i][1] + col_bounds[i + 1][0]) / 2, 1)
        for i in range(len(col_bounds) - 1)
    ]

    inferred_min_x = max(
        note_right + 12 if note_band is not None else 0,
        col_bounds[0][0] - 25,
    )
    inferred_max_x = col_bounds[-1][1] + 30

    final_min_x = (
        config.financial_min_x if config.financial_min_x is not None else inferred_min_x
    )
    final_max_x = (
        config.financial_max_x if config.financial_max_x is not None else inferred_max_x
    )
    return tuple(boundaries_list), len(column_clusters), final_min_x, final_max_x


def _reconstruct_rows_from_tokens(
    image_path: Path,
    ocr_tokens: Sequence[OCRToken],
    *,
    min_y: int,
    max_y: int,
    min_x: int,
    max_x: int,
    column_boundaries: Sequence[float],
    num_columns: int,
    note_min_x: int | None,
    note_max_x: int | None,
    note_tokens: Sequence[OCRToken] = (),
    enable_dash_detection: bool,
    suppress_stdout: bool,
) -> list[dict[str, Any]]:
    """Reuse table_reconstruction helpers without repeating full-page OCR."""
    words = extract_words(
        str(image_path),
        ocr_tokens=ocr_tokens,
        min_y=min_y,
        max_y=max_y,
        min_x=min_x,
        max_x=max_x,
        column_boundaries=column_boundaries,
    )
    if note_tokens:
        for word in words:
            if any(
                abs(word["y"] - nt.center_y) <= 12
                and (nt.left - 4) <= word["x"] <= (nt.left + nt.width + 4)
                for nt in note_tokens
            ):
                word["is_note"] = True
    has_note_column = note_min_x is not None and note_max_x is not None
    if enable_dash_detection:
        prelim_rows = group_visual_rows(words)
        value_row_ys = [
            row["center_y"]
            for row in prelim_rows
            if any(
                word["column"] is not None
                or (
                    has_note_column
                    and note_min_x <= word["x"] <= note_max_x
                )
                or word["text"].strip().upper() == "SOCTE"
                for word in row["words"]
            )
        ]
        scan_row_ys = list(value_row_ys)
        for row in prelim_rows:
            if row["center_y"] in value_row_ys:
                continue
            has_desc_text = any(
                word["x"] < min_x
                and len(word["text"].strip()) >= 2
                and word["text"].strip().lower().rstrip(":")
                not in {"in", "£m", "£'000", "£000", "note", "notes"}
                for word in row["words"]
            )
            if has_desc_text and all(
                abs(row["center_y"] - vy) > 34 for vy in value_row_ys
            ):
                scan_row_ys.append(row["center_y"])
        context = redirect_stdout(StringIO()) if suppress_stdout else nullcontext()
        with context:
            words = add_detected_dashes(
                words,
                str(image_path),
                row_ys=scan_row_ys if scan_row_ys else None,
                column_boundaries=column_boundaries,
                min_x=min_x,
                max_x=max_x,
                min_dash_width=10,
                suppress_output=suppress_stdout,
            )
    visual_rows = group_visual_rows(words)
    return merge_logical_rows(
        visual_rows,
        num_columns=num_columns,
        note_min_x=note_min_x,
        note_max_x=note_max_x,
        financial_min_x=min_x,
        financial_max_x=max_x,
    )


def _attach_provenance_to_rows(
    logical_rows: Sequence[dict[str, Any]],
    enriched_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine reconstructed logical rows with associated note references and provenance."""
    combined_rows: list[dict[str, Any]] = []
    for row_number, (base_row, assoc_row) in enumerate(
        zip(logical_rows, enriched_rows), start=1
    ):
        notes_with_provenance = [
            {
                "text": item["normalized_value"],
                "original_text": item["original_text"],
                "normalized_value": item["normalized_value"],
                "note_type": item["note_type"],
                "x": item["x"],
                "y": item["y"],
                "bbox": item["bbox"],
                "confidence": item["ocr_confidence"],
                "ocr_confidence": item["ocr_confidence"],
                "source": item["source"],
                "psm": item["psm"],
                "status": item["status"],
                "association_confidence": item["association_confidence"],
                "vertical_distance": item["vertical_distance"],
                "needs_review": item["needs_review"],
            }
            for item in assoc_row["associated_notes"]
        ]

        combined_rows.append(
            {
                "row_number": row_number,
                "y": base_row["y"],
                "description": base_row["description"],
                "original_description": base_row.get(
                    "original_description", base_row["description"]
                ),
                "description_recovery": base_row.get("description_recovery"),
                "note": notes_with_provenance,
                "columns": base_row["columns"],
                "unassigned_numbers": base_row.get("unassigned_numbers", []),
                "ambiguous_descriptions": base_row.get("ambiguous_descriptions", []),
                "ambiguous_notes": assoc_row.get("ambiguous_notes", []),
                "cell_recovery_attempts": base_row.get("cell_recovery_attempts", []),
            }
        )
    return combined_rows


def _serialize_association_record(rec: AssociationRecord) -> dict[str, Any]:
    """Serialize an AssociationRecord with matched-row and candidate-row details."""
    meta = rec.to_metadata_dict()
    meta["matched_row_index"] = (
        rec.matched_row.row_index if rec.matched_row is not None else None
    )
    meta["matched_row_description"] = (
        rec.matched_row.description if rec.matched_row is not None else None
    )
    meta["reason"] = rec.reason
    meta["candidate_rows"] = [
        {
            "row_index": cand.row_index,
            "row_y": cand.row_y,
            "description": cand.description,
            "distance": round(cand.distance, 1),
        }
        for cand in rec.candidate_rows
    ]
    return meta


def _coerce_precomputed_tokens(
    precomputed_tokens: Sequence[Any],
) -> list[OCRToken]:
    """Convert raw token dicts or OCRToken instances into normalized OCRToken objects."""
    coerced: list[OCRToken] = []
    for tok in precomputed_tokens:
        if isinstance(tok, OCRToken):
            coerced.append(tok)
            continue
        text = str(tok.get("text", "")).strip()
        if not text:
            continue
        coerced.append(
            OCRToken(
                text=text,
                left=int(tok["left"]),
                top=int(tok["top"]),
                width=max(1, int(tok.get("width", int(tok.get("right", 0)) - int(tok["left"])))),
                height=max(1, int(tok.get("height", int(tok.get("bottom", 0)) - int(tok["top"])))),
                confidence=float(tok.get("confidence", 100.0)),
                source=str(tok.get("source", "pymupdf_native")),
                psm=int(tok.get("psm", 0)),
            )
        )
    return coerced


def run_financial_table_pipeline(
    image_path: str | Path,
    config: PipelineConfig | None = None,
    *,
    precomputed_tokens: Sequence[Any] | None = None,
    precomputed_image: Image.Image | None = None,
) -> FinancialTableResult:
    """Execute the full financial table extraction pipeline for a single page image."""
    cfg = config or PipelineConfig()
    resolved_path = resolve_image_path(image_path)

    if cfg.tesseract_cmd.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(cfg.tesseract_cmd)

    # Reuse provided rendered image and native tokens when available to avoid redundant OCR.
    image = (
        precomputed_image.convert("RGB")
        if precomputed_image is not None
        else Image.open(resolved_path).convert("RGB")
    )
    if precomputed_tokens is not None:
        all_tokens = _coerce_precomputed_tokens(precomputed_tokens)
    else:
        _, all_tokens = extract_ocr_tokens(
            image, psm=cfg.full_page_psm, source="full_page_ocr"
        )
    numeric_tokens = [token for token in all_tokens if is_numeric_token(token.text)]

    note_column_band, detected_y_bounds, note_tokens, _ = detect_note_column(
        image, all_tokens, numeric_tokens
    )
    table_y_bounds = (
        cfg.table_y_bounds if cfg.table_y_bounds is not None else detected_y_bounds
    )
    top_y, bottom_y = (
        table_y_bounds if table_y_bounds is not None else (DEFAULT_MIN_Y, DEFAULT_MAX_Y)
    )
    column_boundaries, num_columns, fin_min_x, fin_max_x = infer_financial_columns(
        resolved_path,
        image.width,
        image.height,
        all_tokens,
        numeric_tokens,
        note_column_band,
        note_tokens,
        table_y_bounds,
        cfg,
    )
    note_min_x = note_column_band[0] if note_column_band is not None else None
    note_max_x = note_column_band[1] if note_column_band is not None else None

    logical_rows = _reconstruct_rows_from_tokens(
        resolved_path,
        all_tokens,
        min_y=top_y,
        max_y=bottom_y,
        min_x=fin_min_x,
        max_x=fin_max_x,
        column_boundaries=column_boundaries,
        num_columns=num_columns,
        note_min_x=note_min_x,
        note_max_x=note_max_x,
        note_tokens=note_tokens,
        enable_dash_detection=cfg.enable_dash_detection,
        suppress_stdout=cfg.suppress_helper_stdout,
    )
    cell_recovery_records = recover_financial_cells(
        image,
        logical_rows,
        column_boundaries=column_boundaries,
        min_x=fin_min_x,
        max_x=fin_max_x,
    )
    desc_max_x = (
        note_column_band[0] - 10
        if note_column_band is not None
        else fin_min_x - 10
    )
    description_recovery_records = recover_truncated_descriptions(
        image,
        logical_rows,
        desc_min_x=0,
        desc_max_x=desc_max_x,
    )
    enriched_rows, records, geometry_info = associate_notes_to_rows(
        note_tokens, logical_rows
    )
    rows = _attach_provenance_to_rows(logical_rows, enriched_rows)
    validation_results = validate_table(rows)

    for row, validation in zip(rows, validation_results):
        row["validation"] = {
            "status": validation["status"],
            "issues": list(validation["issues"]),
            "statistics": dict(validation["statistics"]),
        }

    note_associations = [_serialize_association_record(rec) for rec in records]
    ambiguous_items = [
        item for item in note_associations if item["status"] == "AMBIGUOUS"
    ]
    unmatched_items = [
        item for item in note_associations if item["status"] == "UNMATCHED"
    ]
    low_confidence_notes = [
        item
        for item in note_associations
        if item["status"] == "MATCHED_LOW_CONFIDENCE" or item["needs_review"]
    ]
    validation_flags = [
        {
            "row_number": item["row_number"],
            "description": item["description"],
            "status": item["status"],
            "issues": list(item["issues"]),
        }
        for item in validation_results
        if item["issues"]
    ]

    matched_notes = [
        item
        for item in note_associations
        if item["status"] in {"MATCHED", "MATCHED_LOW_CONFIDENCE"}
    ]
    tesseract_values = sum(
        item["statistics"]["tesseract_values"] for item in validation_results
    )
    opencv_values = sum(
        item["statistics"]["opencv_values"] for item in validation_results
    )
    passed_rows = sum(
        1 for item in validation_results if item["status"] == "PASSED"
    )

    original_ocr_values = sum(
        1
        for row in rows
        for values in row["columns"].values()
        for val in values
        if val.get("source") == "tesseract"
    )
    recovered_ocr_values = sum(
        1
        for row in rows
        for values in row["columns"].values()
        for val in values
        if val.get("source") == "tesseract_cell_crop" and val.get("recovered")
    )

    summary = {
        "logical_rows": len(rows),
        "financial_columns": num_columns,
        "financial_values": tesseract_values + opencv_values,
        "original_ocr_values": original_ocr_values,
        "recovered_ocr_values": recovered_ocr_values,
        "tesseract_values": tesseract_values,
        "opencv_values": opencv_values,
        "recovered_cells": sum(
            1 for item in cell_recovery_records if item["decision"] == "RECOVERED"
        ),
        "unrecovered_cells": sum(
            1 for item in cell_recovery_records if item["decision"] == "UNRECOVERED"
        ),
        "recovered_descriptions": sum(
            1 for item in description_recovery_records if item["decision"] == "RECOVERED"
        ),
        "unrecovered_descriptions": sum(
            1 for item in description_recovery_records if item["decision"] == "UNRECOVERED"
        ),
        "numeric_notes": sum(
            1 for item in matched_notes if item["note_type"] == "numeric"
        ),
        "textual_notes": sum(
            1 for item in matched_notes if item["note_type"] == "textual"
        ),
        "total_note_associations": len(matched_notes),
        "ambiguous_notes": len(ambiguous_items),
        "unmatched_notes": len(unmatched_items),
        "low_confidence_notes": len(low_confidence_notes),
        "validation_passed_rows": passed_rows,
        "validation_review_rows": len(validation_results) - passed_rows,
    }

    return FinancialTableResult(
        image_path=resolved_path,
        note_column_band=note_column_band,
        table_y_bounds=table_y_bounds,
        column_boundaries=column_boundaries,
        geometry_info=geometry_info,
        rows=rows,
        note_associations=note_associations,
        association_records=records,
        validation_results=validation_results,
        review_items={
            "ambiguous": ambiguous_items,
            "unmatched": unmatched_items,
            "low_confidence_notes": low_confidence_notes,
            "validation_flags": validation_flags,
            "cell_recovery": cell_recovery_records,
            "description_recovery": description_recovery_records,
        },
        summary=summary,
    )


def format_pipeline_summary(result: FinancialTableResult) -> str:
    """Format a human-readable summary of the pipeline extraction output."""
    lines = [
        "=" * 100,
        "FINANCIAL TABLE EXTRACTION PIPELINE RESULT",
        "=" * 100,
        f"Image: {result.image_path}",
        f"Detected note-column band: {result.note_column_band}",
        f"Inferred table Y bounds: {result.table_y_bounds}",
        f"Financial column boundaries ({result.summary.get('financial_columns')} cols): {result.column_boundaries}",
        (
            "Summary: "
            f"rows={result.summary['logical_rows']}, "
            f"columns={result.summary.get('financial_columns')}, "
            f"financial_values={result.summary['financial_values']} "
            f"(orig_ocr={result.summary['original_ocr_values']}, "
            f"recovered_ocr={result.summary['recovered_ocr_values']}, "
            f"opencv={result.summary['opencv_values']}), "
            f"cell_recovery=(recovered={result.summary['recovered_cells']}, "
            f"unrecovered={result.summary['unrecovered_cells']}), "
            f"desc_recovery=(recovered={result.summary['recovered_descriptions']}, "
            f"unrecovered={result.summary['unrecovered_descriptions']}), "
            f"notes={result.summary['total_note_associations']} "
            f"(numeric={result.summary['numeric_notes']}, "
            f"textual={result.summary['textual_notes']}), "
            f"validation_passed={result.summary['validation_passed_rows']}, "
            f"validation_review={result.summary['validation_review_rows']}"
        ),
        "",
        "EXTRACTED LOGICAL ROWS",
        "-" * 100,
    ]

    for row in result.rows:
        notes = ", ".join(
            f"{n['normalized_value']} [{n['note_type']}, ocr={n['ocr_confidence']}%, "
            f"assoc={n['association_confidence']:.3f}]"
            for n in row["note"]
        )
        col_vals = [
            ", ".join(val["text"] for val in row["columns"][col])
            if row["columns"][col]
            else "[MISSING]"
            for col in sorted(row["columns"].keys())
        ]
        lines.append(
            f"Row {row['row_number']:2d} | Y={row['y']:4d} | {row['validation']['status']:15s} | "
            f"note=[{notes or 'None'}] | vals={col_vals} | {row['description']}"
        )

    lines.extend(["", "MANUAL REVIEW ITEMS", "-" * 100])
    for flag in result.review_items["validation_flags"]:
        lines.append(
            f"  [validation] Row {flag['row_number']} ({flag['description']}): "
            + "; ".join(flag["issues"])
        )
    for rec in result.review_items.get("cell_recovery", []):
        sel = rec["selected_candidate"]
        sel_text = f"{sel['text']!r} ({sel['confidence']}%, {sel['preprocessing']} psm={sel['psm']})" if sel else "None"
        lines.append(
            f"  [cell_recovery:{rec['decision']}] Row {rec['row_number']} Col {rec['column']} "
            f"({rec['trigger_reason']}, {rec['description']}): orig={rec['original_value']!r} "
            f"selected={sel_text} crop={rec['crop_box']}"
        )
    for drec in result.review_items.get("description_recovery", []):
        lines.append(
            f"  [desc_recovery:{drec['decision']}] Row {drec['row_number']}: "
            f"orig={drec['original_description']!r} -> recovered={drec['recovered_description']!r} "
            f"(conf={drec['min_confidence']}%, {drec['preprocessing']} psm={drec['psm']})"
        )
    for label, key in (
        ("ambiguous", "ambiguous"),
        ("unmatched", "unmatched"),
        ("low_confidence_note", "low_confidence_notes"),
    ):
        for item in result.review_items[key]:
            lines.append(
                f"  [{label}] orig={item['original_text']!r} norm={item['normalized_value']!r} "
                f"at ({item['x']}, {item['y']}) | {item['reason']}"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument(
        "--no-dashes",
        action="store_true",
        help="Disable OpenCV dash detection during row reconstruction.",
    )
    args = parser.parse_args()

    config = PipelineConfig(enable_dash_detection=not args.no_dashes)
    result = run_financial_table_pipeline(args.image, config=config)
    print(format_pipeline_summary(result))


if __name__ == "__main__":
    main()
