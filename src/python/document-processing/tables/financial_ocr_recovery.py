"""Reusable targeted OCR recovery for missing, unbalanced, or truncated table values.

Provides cell-level numeric recovery and description-region recovery using
justified OpenCV/PIL preprocessing and Tesseract PSM modes without guessing or
hardcoding page-specific values.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

TABLES_DIR = Path(__file__).resolve().parent
if str(TABLES_DIR) not in sys.path:
    sys.path.insert(0, str(TABLES_DIR))

from note_column_detection import OCRToken, extract_ocr_tokens  # noqa: E402
from table_reconstruction import is_number  # noqa: E402
from table_validation import CONFIDENCE_THRESHOLD  # noqa: E402


CELL_RECOVERY_CONFIGS: tuple[tuple[str, int], ...] = (
    ("gray_2x_pad", 7),
    ("rgb_1x", 7),
    ("otsu_2x_pad", 7),
    ("gray_2x_pad", 6),
    ("up3_otsu_pad", 7),
)

DESCRIPTION_RECOVERY_CONFIGS: tuple[tuple[str, int], ...] = (
    ("gray_2x_pad", 7),
    ("rgb_1x", 7),
    ("gray_2x_pad", 6),
    ("rgb_1x", 6),
)


def column_x_intervals(
    column_boundaries: Sequence[float],
    min_x: int,
    max_x: int,
) -> list[tuple[int, int]]:
    """Convert column boundary midpoints into [x1, x2] intervals per column."""
    if not column_boundaries:
        return [(min_x, max_x)]
    edges = [min_x, *(round(boundary) for boundary in column_boundaries), max_x]
    return [(edges[idx], edges[idx + 1]) for idx in range(len(edges) - 1)]


def preprocess_crop(
    crop: Image.Image,
    variant: str,
) -> tuple[Image.Image, int, int]:
    """Apply a named preprocessing/scaling configuration and return (image, scale, border_px)."""
    if variant == "rgb_1x":
        return crop.convert("RGB"), 1, 0

    gray = np.array(crop.convert("L"))
    if variant == "gray_2x_pad":
        scale, border = 2, 16
        resized = Image.fromarray(gray).resize(
            (gray.shape[1] * scale, gray.shape[0] * scale),
            Image.Resampling.BICUBIC,
        )
        return ImageOps.expand(resized, border=border, fill=255), scale, border

    if variant == "otsu_2x_pad":
        scale, border = 2, 16
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        resized = Image.fromarray(otsu).resize(
            (gray.shape[1] * scale, gray.shape[0] * scale),
            Image.Resampling.NEAREST,
        )
        return ImageOps.expand(resized, border=border, fill=255), scale, border

    if variant == "up3_otsu_pad":
        scale, border = 3, 24
        upscaled = cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
        _, otsu = cv2.threshold(
            upscaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return ImageOps.expand(Image.fromarray(otsu), border=border, fill=255), scale, border

    raise ValueError(f"Unsupported preprocessing variant: {variant}")


def _has_unbalanced_parentheses(text: str) -> bool:
    return text.count("(") != text.count(")")


def _map_crop_token_to_page(
    tok: OCRToken,
    crop_box: tuple[int, int, int, int],
    scale: int,
    border_px: int,
    *,
    psm: int,
    source: str,
) -> OCRToken:
    """Map coordinates from a preprocessed/padded crop back to original page pixels."""
    left = crop_box[0] + round((tok.left - border_px) / scale)
    top = crop_box[1] + round((tok.top - border_px) / scale)
    width = max(1, round(tok.width / scale))
    height = max(1, round(tok.height / scale))
    return OCRToken(
        text=tok.text,
        left=left,
        top=top,
        width=width,
        height=height,
        confidence=tok.confidence,
        source=source,
        psm=psm,
    )


def recover_financial_cells(
    image: Image.Image,
    logical_rows: Sequence[dict[str, Any]],
    *,
    column_boundaries: Sequence[float],
    min_x: int,
    max_x: int,
    min_confidence: float = CONFIDENCE_THRESHOLD,
    configs: Sequence[tuple[str, int]] = CELL_RECOVERY_CONFIGS,
) -> list[dict[str, Any]]:
    """Run targeted cell OCR on empty or unbalanced-parenthesis financial cells.

    Accepts a candidate only when it is a single valid numeric token with balanced
    parentheses and OCR confidence >= ``min_confidence``. Never appends missing
    parentheses programmatically or discards original OCR provenance.
    """
    intervals = column_x_intervals(column_boundaries, min_x, max_x)
    half_height = 22
    pad_x = 12
    recovery_records: list[dict[str, Any]] = []

    for row_idx, row in enumerate(logical_rows, start=1):
        row_y = int(row["y"])
        y1 = max(0, row_y - half_height)
        y2 = min(image.height, row_y + half_height)
        row.setdefault("cell_recovery_attempts", [])

        for col_num in sorted(row["columns"].keys()):
            cell_values = row["columns"][col_num]
            needs_recovery = (not cell_values) or any(
                val.get("source", "tesseract") == "tesseract"
                and _has_unbalanced_parentheses(str(val.get("text", "")))
                for val in cell_values
            )
            if not needs_recovery or col_num - 1 >= len(intervals):
                continue

            x1, x2 = intervals[col_num - 1]
            crop_box = (
                max(0, x1 - pad_x),
                y1,
                min(image.width, x2 + pad_x),
                y2,
            )
            cell_crop = image.crop(crop_box)

            original_value = cell_values[0]["text"] if len(cell_values) == 1 else None
            original_confidence = (
                cell_values[0].get("confidence") if len(cell_values) == 1 else None
            )
            original_source = (
                cell_values[0].get("source") if len(cell_values) == 1 else None
            )
            trigger_reason = (
                "missing_cell" if not cell_values else "unbalanced_parentheses"
            )
            original_unassigned = [
                item
                for item in row.get("unassigned_numbers", [])
                if x1 <= item["x"] <= x2
            ]

            attempts: list[dict[str, Any]] = []
            selected_token: OCRToken | None = None
            selected_meta: dict[str, Any] | None = None

            for variant, psm in configs:
                processed_img, scale, border_px = preprocess_crop(cell_crop, variant)
                _, tokens = extract_ocr_tokens(
                    processed_img,
                    psm=psm,
                    source="tesseract_cell_crop",
                )
                candidates_summary = [
                    {
                        "text": tok.text,
                        "confidence": round(tok.confidence, 1),
                    }
                    for tok in tokens
                ]
                attempts.append(
                    {
                        "preprocessing": variant,
                        "psm": psm,
                        "scale": scale,
                        "border_px": border_px,
                        "crop_box": crop_box,
                        "candidates": candidates_summary,
                    }
                )

                if len(tokens) == 1:
                    tok = tokens[0]
                    if (
                        is_number(tok.text)
                        and not _has_unbalanced_parentheses(tok.text)
                        and tok.confidence >= min_confidence
                    ):
                        selected_token = _map_crop_token_to_page(
                            tok,
                            crop_box,
                            scale,
                            border_px,
                            psm=psm,
                            source="tesseract_cell_crop",
                        )
                        selected_meta = {
                            "text": selected_token.text,
                            "confidence": round(selected_token.confidence, 1),
                            "preprocessing": variant,
                            "psm": psm,
                            "scale": scale,
                            "bbox": (
                                selected_token.left,
                                selected_token.top,
                                selected_token.left + selected_token.width,
                                selected_token.top + selected_token.height,
                            ),
                        }
                        break

            if selected_token is not None and selected_meta is not None:
                recovered_entry = {
                    "text": selected_token.text,
                    "confidence": round(selected_token.confidence, 1),
                    "x": round(selected_token.center_x),
                    "y": round(selected_token.center_y),
                    "bbox": selected_meta["bbox"],
                    "source": "tesseract_cell_crop",
                    "psm": selected_meta["psm"],
                    "scale": selected_meta["scale"],
                    "preprocessing": selected_meta["preprocessing"],
                    "crop_box": crop_box,
                    "recovered": True,
                    "recovery_decision": "RECOVERED",
                    "trigger_reason": trigger_reason,
                    "original_value": original_value,
                    "original_confidence": original_confidence,
                    "original_source": original_source,
                    "original_unassigned": original_unassigned,
                }
                row["columns"][col_num] = [recovered_entry]
                record = {
                    "row_number": row_idx,
                    "column": col_num,
                    "description": row["description"],
                    "trigger_reason": trigger_reason,
                    "crop_box": crop_box,
                    "original_value": original_value,
                    "original_confidence": original_confidence,
                    "original_source": original_source,
                    "original_unassigned": original_unassigned,
                    "attempts": attempts,
                    "selected_candidate": selected_meta,
                    "decision": "RECOVERED",
                    "status": "RECOVERED",
                    "needs_review": False,
                }
            else:
                if cell_values:
                    for val in cell_values:
                        val["recovery_decision"] = "UNRECOVERED"
                        val["needs_review"] = True
                record = {
                    "row_number": row_idx,
                    "column": col_num,
                    "description": row["description"],
                    "trigger_reason": trigger_reason,
                    "crop_box": crop_box,
                    "original_value": original_value,
                    "original_confidence": original_confidence,
                    "original_source": original_source,
                    "original_unassigned": original_unassigned,
                    "attempts": attempts,
                    "selected_candidate": None,
                    "decision": "UNRECOVERED",
                    "status": "UNRECOVERED",
                    "needs_review": True,
                }

            row["cell_recovery_attempts"].append(record)
            recovery_records.append(record)

    return recovery_records


def recover_truncated_descriptions(
    image: Image.Image,
    logical_rows: Sequence[dict[str, Any]],
    *,
    desc_min_x: int = 0,
    desc_max_x: int,
    min_confidence: float = CONFIDENCE_THRESHOLD,
    configs: Sequence[tuple[str, int]] = DESCRIPTION_RECOVERY_CONFIGS,
) -> list[dict[str, Any]]:
    """Recover descriptions whose leading character appears truncated by full-page OCR."""
    half_height = 24
    recovery_records: list[dict[str, Any]] = []

    for row_idx, row in enumerate(logical_rows, start=1):
        original_desc = str(row.get("description", "")).strip()
        starts_lowercase = bool(original_desc) and original_desc[0].islower()
        if original_desc and not starts_lowercase:
            continue

        row_y = int(row["y"])
        crop_box = (
            max(0, desc_min_x),
            max(0, row_y - half_height),
            min(image.width, desc_max_x),
            min(image.height, row_y + half_height),
        )
        desc_crop = image.crop(crop_box)
        attempts: list[dict[str, Any]] = []
        selected_candidate: dict[str, Any] | None = None

        for variant, psm in configs:
            processed_img, scale, border_px = preprocess_crop(desc_crop, variant)
            _, tokens = extract_ocr_tokens(
                processed_img,
                psm=psm,
                source="tesseract_description_crop",
            )
            ordered = sorted(tokens, key=lambda tok: tok.left)
            candidate_text = " ".join(tok.text for tok in ordered).strip()
            min_tok_conf = (
                min(tok.confidence for tok in ordered) if ordered else 0.0
            )
            attempts.append(
                {
                    "preprocessing": variant,
                    "psm": psm,
                    "scale": scale,
                    "border_px": border_px,
                    "crop_box": crop_box,
                    "candidate_text": candidate_text,
                    "min_confidence": round(min_tok_conf, 1),
                    "candidates": [
                        {"text": tok.text, "confidence": round(tok.confidence, 1)}
                        for tok in ordered
                    ],
                }
            )

            if (
                ordered
                and candidate_text
                and min_tok_conf >= min_confidence
                and candidate_text != original_desc
                and not candidate_text[0].islower()
            ):
                selected_candidate = {
                    "text": candidate_text,
                    "min_confidence": round(min_tok_conf, 1),
                    "preprocessing": variant,
                    "psm": psm,
                    "scale": scale,
                }
                break

        if selected_candidate is not None:
            row["original_description"] = original_desc
            row["description"] = selected_candidate["text"]
            record = {
                "row_number": row_idx,
                "crop_box": crop_box,
                "original_description": original_desc,
                "recovered_description": selected_candidate["text"],
                "min_confidence": selected_candidate["min_confidence"],
                "preprocessing": selected_candidate["preprocessing"],
                "psm": selected_candidate["psm"],
                "scale": selected_candidate["scale"],
                "attempts": attempts,
                "selected_candidate": selected_candidate,
                "decision": "RECOVERED",
                "needs_review": False,
            }
        else:
            row["original_description"] = original_desc
            record = {
                "row_number": row_idx,
                "crop_box": crop_box,
                "original_description": original_desc,
                "recovered_description": None,
                "min_confidence": None,
                "preprocessing": None,
                "psm": None,
                "scale": None,
                "attempts": attempts,
                "selected_candidate": None,
                "decision": "UNRECOVERED",
                "needs_review": True,
            }

        row["description_recovery"] = record
        recovery_records.append(record)

    return recovery_records
