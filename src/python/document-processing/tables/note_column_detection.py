"""Experimentally locate a numeric note-reference column from OCR positions.

Run from the backend root with:
    python src/python/document-processing/tables/note_column_detection.py
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pytesseract
from PIL import Image, ImageDraw
from pytesseract import Output


BACKEND_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_IMAGE = BACKEND_ROOT / "pdf_inspection_output" / "page_143_300dpi.png"
DEFAULT_DEBUG_DIR = BACKEND_ROOT / "tmp" / "note_column_debug"
TESSERACT_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

# These are scale/quality heuristics, not page-specific coordinates.
MIN_CONFIDENCE = 35.0
MAX_REFERENCE_DIGITS = 2
MIN_CLUSTER_TOKENS = 2
MIN_AMOUNT_COLUMN_TOKENS = 3


def normalize_note_text(text: str) -> str:
    """Normalize raw OCR text without turning parenthesized negative amounts into note digits."""
    return text.strip().rstrip(".,:")


@dataclass(frozen=True)
class OCRToken:
    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float
    source: str = "full_page_ocr"
    psm: int = 11
    normalized_text: str = ""

    def __post_init__(self) -> None:
        if not self.normalized_text:
            object.__setattr__(self, "normalized_text", normalize_note_text(self.text))

    @property
    def center_x(self) -> float:
        return self.left + self.width / 2

    @property
    def center_y(self) -> float:
        return self.top + self.height / 2

    @property
    def is_short_integer(self) -> bool:
        return (
            self.normalized_text.isdigit()
            and 1 <= len(self.normalized_text) <= MAX_REFERENCE_DIGITS
        )


def extract_ocr_tokens(
    image: Image.Image,
    *,
    psm: int = 11,
    offset_x: int = 0,
    offset_y: int = 0,
    source: str = "full_page_ocr",
) -> tuple[int, list[OCRToken]]:
    """Return non-empty token count and valid OCR tokens mapped to full-page coordinates."""
    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config=f"--oem 3 --psm {psm}",
        output_type=Output.DICT,
    )
    total_nonempty = 0
    tokens: list[OCRToken] = []

    for index, raw_text in enumerate(data.get("text", [])):
        text = str(raw_text).strip()
        if not text:
            continue
        total_nonempty += 1
        try:
            confidence = float(data["conf"][index])
            left = int(data["left"][index]) + offset_x
            top = int(data["top"][index]) + offset_y
            width = int(data["width"][index])
            height = int(data["height"][index])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if confidence < 0 or width <= 0 or height <= 0:
            continue
        tokens.append(
            OCRToken(
                text=text,
                left=left,
                top=top,
                width=width,
                height=height,
                confidence=confidence,
                source=source,
                psm=psm,
                normalized_text=normalize_note_text(text),
            )
        )

    return total_nonempty, tokens


def is_numeric_token(text: str) -> bool:
    """Include financial amounts for distribution analysis, not just references."""
    return bool(re.fullmatch(r"\(?-?\d[\d,]*(?:\.\d+)?\)?", text))


def cluster_by_x(tokens: Sequence[OCRToken], image_width: int) -> list[list[OCRToken]]:
    """Group numeric tokens whose centers fall within an image-scaled X gap."""
    if not tokens:
        return []
    max_gap = max(24.0, image_width * 0.025)
    ordered = sorted(tokens, key=lambda token: token.center_x)
    clusters: list[list[OCRToken]] = [[ordered[0]]]
    for token in ordered[1:]:
        if token.center_x - clusters[-1][-1].center_x <= max_gap:
            clusters[-1].append(token)
        else:
            clusters.append([token])
    return clusters


def group_rows_by_y(tokens: Sequence[OCRToken]) -> list[list[OCRToken]]:
    """Group OCR tokens into visual horizontal rows using median token height."""
    if not tokens:
        return []
    heights = sorted(token.height for token in tokens)
    median_height = heights[len(heights) // 2]
    row_tolerance = max(12.0, median_height * 0.8)

    rows: list[list[OCRToken]] = []
    for token in sorted(tokens, key=lambda item: (item.center_y, item.left)):
        if not rows:
            rows.append([token])
            continue
        row_center_y = sum(item.center_y for item in rows[-1]) / len(rows[-1])
        if abs(token.center_y - row_center_y) <= row_tolerance:
            rows[-1].append(token)
        else:
            rows.append([token])
    return rows


def row_has_other_number(token: OCRToken, numbers: Sequence[OCRToken]) -> bool:
    """Financial values usually share a visual row with several other amounts."""
    row_tolerance = max(12.0, token.height * 0.8)
    return sum(
        other is not token and abs(other.center_y - token.center_y) <= row_tolerance
        for other in numbers
    ) >= 2


def detect_note_band(
    numeric_tokens: Sequence[OCRToken], image_width: int
) -> tuple[tuple[int, int] | None, list[OCRToken]]:
    """Automatically infer the horizontal X band of the note-reference column."""
    short_tokens = [
        token for token in numeric_tokens
        if token.is_short_integer and token.confidence >= MIN_CONFIDENCE
    ]
    clusters = cluster_by_x(short_tokens, image_width)
    eligible = [cluster for cluster in clusters if len(cluster) >= MIN_CLUSTER_TOKENS]

    if not eligible:
        return None, []

    # Note references form a repeated short-integer band before the financial
    # amount columns. Prefer the largest compact cluster, with the leftmost
    # cluster winning ties.
    def cluster_score(cluster: list[OCRToken]) -> tuple[int, float, float]:
        compactness = max(token.center_x for token in cluster) - min(
            token.center_x for token in cluster
        )
        return len(cluster), -compactness, -min(token.center_x for token in cluster)

    best_cluster = max(eligible, key=cluster_score)
    pad = max(8, round(image_width * 0.004))
    left = max(0, min(token.left for token in best_cluster) - pad)
    right = min(
        image_width,
        max(token.left + token.width for token in best_cluster) + pad,
    )
    return (left, right), best_cluster


def detect_table_y_bounds(
    all_tokens: Sequence[OCRToken],
    numeric_tokens: Sequence[OCRToken],
    note_band: tuple[int, int],
    image_width: int,
    image_height: int,
) -> tuple[int, int]:
    """Infer the financial table's vertical Y bounds from OCR column/row structure."""
    band_left, band_right = note_band
    right_numeric = [token for token in numeric_tokens if token.center_x > band_right]
    amount_clusters = [
        cluster
        for cluster in cluster_by_x(right_numeric, image_width)
        if len(cluster) >= MIN_AMOUNT_COLUMN_TOKENS
    ]
    amount_tokens = [token for cluster in amount_clusters for token in cluster]
    tabular_rows = [row for row in group_rows_by_y(amount_tokens) if len(row) >= 2]

    if not tabular_rows:
        return 0, image_height - 1

    heights = sorted(token.height for token in amount_tokens)
    median_height = heights[len(heights) // 2]
    pad_y = max(12, round(median_height * 0.9))

    # Anchor table top below the 'Note'/'Notes' column header when present.
    header_pad = max(10, round((band_right - band_left) * 0.2))
    note_headers = [
        token
        for token in all_tokens
        if token.text.strip().lower().rstrip(":") in {"note", "notes"}
        and (band_left - header_pad) <= token.center_x <= (band_right + header_pad)
    ]

    max_tabular_y = max(
        sum(item.center_y for item in row) / len(row) for row in tabular_rows
    )
    valid_headers = [
        header for header in note_headers if header.top + header.height < max_tabular_y
    ]

    if valid_headers:
        header = max(valid_headers, key=lambda item: item.top + item.height)
        header_bottom = header.top + header.height
        body_rows = [
            row
            for row in tabular_rows
            if (sum(item.center_y for item in row) / len(row)) > header_bottom
        ]
        if body_rows:
            tabular_rows = body_rows
            table_top = max(0, header_bottom + 2)
        else:
            table_top = max(0, min(item.top for item in tabular_rows[0]) - pad_y)
    else:
        # Without an explicit header token, split on large vertical gaps to drop
        # isolated date/title numbers above the table body.
        max_row_gap = max(200.0, median_height * 14.0)
        segments: list[list[list[OCRToken]]] = [[tabular_rows[0]]]
        for row in tabular_rows[1:]:
            prev_y = sum(item.center_y for item in segments[-1][-1]) / len(segments[-1][-1])
            curr_y = sum(item.center_y for item in row) / len(row)
            if curr_y - prev_y > max_row_gap:
                segments.append([row])
            else:
                segments[-1].append(row)
        tabular_rows = max(segments, key=len)
        table_top = max(0, min(item.top for item in tabular_rows[0]) - pad_y)

    last_row_bottom = max(item.top + item.height for item in tabular_rows[-1])
    table_bottom = min(image_height - 1, last_row_bottom + pad_y)
    return table_top, table_bottom


def clean_horizontal_rules(crop: Image.Image) -> Image.Image:
    """Erase full-width horizontal table lines on a crop copy so PSM 6 does not merge them with digits."""
    rgb = np.array(crop.convert("RGB"))
    gray = np.array(crop.convert("L"))
    dark_fraction = (gray < 220).mean(axis=1)
    uniform_rows = gray.std(axis=1) < 25.0
    rule_mask = (dark_fraction >= 0.85) & uniform_rows
    if rule_mask.any():
        rgb[rule_mask] = 255
    return Image.fromarray(rgb)


def is_valid_note_candidate(
    token: OCRToken,
    band: tuple[int, int],
    y_bounds: tuple[int, int],
) -> bool:
    """Validate note candidates using center coordinates, table Y-bounds, and short-integer rules."""
    left, right = band
    top_y, bottom_y = y_bounds
    return (
        token.is_short_integer
        and token.confidence >= MIN_CONFIDENCE
        and left <= token.center_x <= right
        and top_y <= token.center_y <= bottom_y
    )


def deduplicate_candidates(
    tokens: Sequence[OCRToken], band: tuple[int, int]
) -> list[OCRToken]:
    """Merge duplicate OCR detections of the same physical note reference across passes."""
    if not tokens:
        return []
    band_width = band[1] - band[0]
    x_tolerance = max(16.0, band_width * 0.5)

    # Prefer higher confidence, breaking ties in favor of targeted PSM 6 crop detections.
    ordered = sorted(
        tokens,
        key=lambda item: (item.confidence, 1 if item.psm == 6 else 0),
        reverse=True,
    )
    kept: list[OCRToken] = []
    for candidate in ordered:
        duplicate = any(
            abs(existing.center_y - candidate.center_y)
            <= max(12.0, min(existing.height, candidate.height) * 0.6)
            and abs(existing.center_x - candidate.center_x) <= x_tolerance
            for existing in kept
        )
        if not duplicate:
            kept.append(candidate)

    return sorted(kept, key=lambda item: (item.center_y, item.left))


def detect_note_column(
    image: Image.Image,
    all_tokens: Sequence[OCRToken],
    numeric_tokens: Sequence[OCRToken],
) -> tuple[tuple[int, int] | None, tuple[int, int] | None, list[OCRToken], dict[int, str]]:
    """Locate the note band, restrict to table Y-bounds, and run targeted PSM 6 OCR."""
    band, best_cluster = detect_note_band(numeric_tokens, image.width)
    if band is None:
        return None, None, [], {}

    y_bounds = detect_table_y_bounds(
        all_tokens, numeric_tokens, band, image.width, image.height
    )
    left, right = band
    top_y, bottom_y = y_bounds

    # Targeted OCR on the cropped note column using PSM 6 recovers isolated single digits
    # missed by full-page PSM 11; crop coordinates are mapped back to full-page coordinates.
    crop_box = (left, top_y, right, min(image.height, bottom_y + 1))
    cleaned_crop = clean_horizontal_rules(image.crop(crop_box))
    _, crop_tokens = extract_ocr_tokens(
        cleaned_crop,
        psm=6,
        offset_x=left,
        offset_y=top_y,
        source="note_column_crop_ocr",
    )

    cluster_ids = {id(token) for token in best_cluster}
    raw_candidates = [
        token
        for token in (*numeric_tokens, *crop_tokens)
        if is_valid_note_candidate(token, band, y_bounds)
    ]
    candidates = deduplicate_candidates(raw_candidates, band)

    reasons: dict[int, str] = {}
    for token in candidates:
        cluster_note = (
            "initial short-integer cluster member"
            if id(token) in cluster_ids
            else "recovered inside detected note column"
        )
        row_note = (
            "other numeric tokens share its row"
            if row_has_other_number(token, numeric_tokens)
            else "no other numeric tokens share its row"
        )
        reasons[id(token)] = (
            f"short integer ({len(token.normalized_text)} digit(s), {token.confidence:.0f}% OCR, "
            f"source={token.source}, psm={token.psm}); {cluster_note}; "
            f"center ({token.center_x:.1f}, {token.center_y:.1f}) inside "
            f"X={left}..{right}, Y={top_y}..{bottom_y}; {row_note}"
        )

    return band, y_bounds, candidates, reasons


def print_results(
    total_tokens: int,
    valid_tokens: int,
    numeric_tokens: Sequence[OCRToken],
    boundaries: tuple[int, int] | None,
    y_bounds: tuple[int, int] | None,
    candidates: Sequence[OCRToken],
    reasons: dict[int, str],
) -> None:
    print(f"Total OCR tokens (non-empty): {total_tokens}")
    print(f"Valid OCR tokens with usable coordinates/confidence: {valid_tokens}")
    print(f"Numeric tokens detected (full-page pass): {len(numeric_tokens)}")
    if boundaries is None or y_bounds is None:
        print("Potential note-column boundaries: not found (no repeated numeric X cluster)")
        return
    print(f"Potential note-column boundaries: X={boundaries[0]}..{boundaries[1]} px")
    print(f"Inferred table Y boundaries: Y={y_bounds[0]}..{y_bounds[1]} px")
    print(f"Note references detected: {len(candidates)}")
    for token in sorted(candidates, key=lambda item: (item.center_y, item.left)):
        print(
            f"  original={token.text!r} normalized={token.normalized_text!r} | "
            f"X={token.left}..{token.left + token.width} (center {token.center_x:.1f}), "
            f"Y={token.top}..{token.top + token.height} (center {token.center_y:.1f}), "
            f"confidence={token.confidence:.1f}%, source={token.source}, psm={token.psm}"
        )
        print(f"    Why: {reasons[id(token)]}")


def save_debug_image(
    image: Image.Image,
    output_dir: Path,
    boundaries: tuple[int, int] | None,
    y_bounds: tuple[int, int] | None,
    numeric_tokens: Sequence[OCRToken],
    candidates: Sequence[OCRToken],
) -> Path:
    """Save a separate annotated copy; the source image is never modified."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "page_143_note_column_debug.png"
    annotated = image.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    if boundaries:
        top_y, bottom_y = y_bounds if y_bounds else (0, image.height - 1)
        draw.rectangle(
            (boundaries[0], top_y, boundaries[1], bottom_y),
            outline="cyan",
            width=4,
        )
    candidate_ids = {id(token) for token in candidates}
    for token in numeric_tokens:
        if id(token) in candidate_ids:
            continue
        draw.rectangle(
            (token.left, token.top, token.left + token.width, token.top + token.height),
            outline="orange",
            width=2,
        )
        draw.text((token.left, max(0, token.top - 14)), token.text, fill="orange")
    for token in candidates:
        draw.rectangle(
            (token.left, token.top, token.left + token.width, token.top + token.height),
            outline="red",
            width=2,
        )
        draw.text((token.left, max(0, token.top - 14)), token.normalized_text, fill="red")
    annotated.save(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--debug-dir", type=Path, default=DEFAULT_DEBUG_DIR)
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")
    if TESSERACT_EXE.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_EXE)

    image = Image.open(args.image).convert("RGB")
    total_tokens, tokens = extract_ocr_tokens(image, psm=11, source="full_page_ocr")
    numeric_tokens = [token for token in tokens if is_numeric_token(token.text)]
    boundaries, y_bounds, candidates, reasons = detect_note_column(
        image, tokens, numeric_tokens
    )
    print(f"Input image: {args.image}")
    print_results(
        total_tokens,
        len(tokens),
        numeric_tokens,
        boundaries,
        y_bounds,
        candidates,
        reasons,
    )
    output_path = save_debug_image(
        image, args.debug_dir, boundaries, y_bounds, numeric_tokens, candidates
    )
    print(f"Annotated debug image: {output_path}")


if __name__ == "__main__":
    main()
