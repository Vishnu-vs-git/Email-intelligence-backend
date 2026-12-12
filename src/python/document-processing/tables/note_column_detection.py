"""Experimentally locate the note-reference column and detect numeric & textual notes.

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
LOW_CONFIDENCE_THRESHOLD = 65.0
MAX_REFERENCE_DIGITS = 2
MIN_TEXTUAL_LENGTH = 2
MAX_TEXTUAL_LENGTH = 16
MIN_CLUSTER_TOKENS = 2
MIN_AMOUNT_COLUMN_TOKENS = 3

# Generic table/prose words that should not be treated as textual note codes.
IGNORED_TEXTUAL_WORDS = frozenset(
    {
        "note",
        "notes",
        "ref",
        "total",
        "subtotal",
        "restated",
        "core",
        "group",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "will",
        "not",
        "net",
        "tax",
        "year",
        "items",
        "assets",
        "income",
        "costs",
        "other",
        "before",
        "after",
    }
)


def normalize_note_text(text: str) -> str:
    """Normalize raw OCR text without turning parenthesized negative amounts into note digits."""
    return text.strip().rstrip(".,:")


def normalize_textual_note_text(text: str) -> tuple[str, bool]:
    """Normalize a textual note candidate and report whether OCR char repair was needed."""
    cleaned = text.strip().strip(".,:;()[]{}")
    # Repair digit-for-letter OCR substitutions only when flanked by letters.
    repaired = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", "O", cleaned)
    repaired = re.sub(r"(?<=[A-Z])1(?=[A-Z])", "I", repaired)
    return repaired, (repaired != cleaned)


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
    note_type: str = "unknown"
    needs_review: bool = False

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


def is_dotted_note_reference(text: str) -> bool:
    """Match subsection-style numeric note references such as '12.2'."""
    return bool(re.fullmatch(r"\d{1,2}\.\d{1,2}", text))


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


def detect_table_y_bounds(
    all_tokens: Sequence[OCRToken],
    numeric_tokens: Sequence[OCRToken],
    note_band: tuple[int, int] | None,
    image_width: int,
    image_height: int,
) -> tuple[int, int]:
    """Infer the financial table's vertical Y bounds from OCR column/row structure."""
    min_amount_x = (
        note_band[1] if note_band is not None else round(image_width * 0.28)
    )
    right_numeric = [token for token in numeric_tokens if token.center_x > min_amount_x]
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

    # Split on large vertical gaps to isolate the main table body from page titles,
    # callout boxes, and post-table footnotes.
    max_row_gap = max(360.0, median_height * 14.0)
    segments: list[list[list[OCRToken]]] = [[tabular_rows[0]]]
    for row in tabular_rows[1:]:
        prev_y = sum(item.center_y for item in segments[-1][-1]) / len(segments[-1][-1])
        curr_y = sum(item.center_y for item in row) / len(row)
        if curr_y - prev_y > max_row_gap:
            segments.append([row])
        else:
            segments[-1].append(row)
    tabular_rows = max(segments, key=len)

    first_row_y = sum(item.center_y for item in tabular_rows[0]) / len(tabular_rows[0])
    last_row_y = sum(item.center_y for item in tabular_rows[-1]) / len(tabular_rows[-1])
    # Anchor table top below the 'Note'/'Notes' or unit ('£m') column header when nearby.
    # On multi-tier date tables (e.g. '31 March 2025' above 'Note | Group | £m'),
    # the 'Note'/'£m' header row sits below the date numbers, so scan slightly below first_row_y too.
    max_header_below = min(last_row_y - 100.0, first_row_y + max(240.0, median_height * 9.0))
    header_tokens = [
        token
        for token in all_tokens
        if (
            (
                token.text.strip().lower().rstrip(":") in {"note", "notes"}
                and token.center_x > image_width * 0.20
            )
            or (
                token.text.strip().lower() in {"£m", "£'000", "£000"}
                and token.center_x > image_width * 0.12
            )
        )
        and (first_row_y - max(250.0, median_height * 9.0)) <= (token.top + token.height) <= max_header_below
    ]
    if note_band is not None:
        band_left, band_right = note_band
        header_pad = max(10, round((band_right - band_left) * 0.2))
        note_header_candidates = [
            token
            for token in header_tokens
            if token.text.strip().lower().rstrip(":") in {"note", "notes"}
            and (band_left - header_pad) <= token.center_x <= (band_right + header_pad)
        ]
        if note_header_candidates:
            header_tokens = note_header_candidates

    if header_tokens:
        header = max(header_tokens, key=lambda item: item.top + item.height)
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

    last_row_bottom = max(item.top + item.height for item in tabular_rows[-1])
    table_bottom = min(image_height - 1, last_row_bottom + pad_y)
    return table_top, table_bottom


def detect_note_band(
    numeric_tokens: Sequence[OCRToken],
    image_width: int,
    *,
    all_tokens: Sequence[OCRToken] | None = None,
    y_bounds: tuple[int, int] | None = None,
) -> tuple[tuple[int, int] | None, list[OCRToken]]:
    """Automatically infer the horizontal X band of the note-reference column, if present."""
    pad = max(8, round(image_width * 0.004))
    top_y, bottom_y = y_bounds if y_bounds is not None else (0, 10**9)

    body_numeric = [
        token for token in numeric_tokens if top_y <= token.center_y <= bottom_y
    ]

    # 1. Prefer an explicit 'Note'/'Notes' column header immediately above the table body.
    if all_tokens is not None and y_bounds is not None:
        header_band_top = max(0, top_y - 120)
        note_headers = [
            token
            for token in all_tokens
            if token.text.strip().lower().rstrip(":") in {"note", "notes"}
            and header_band_top <= token.center_y <= top_y + 10
            and token.center_x > image_width * 0.20
        ]
        if note_headers:
            header = max(note_headers, key=lambda item: item.top + item.height)
            hx1, hx2, hcx = header.left, header.left + header.width, header.center_x
            align_tol = max(45.0, image_width * 0.025)
            aligned_short = [
                token
                for token in body_numeric
                if (token.is_short_integer or is_dotted_note_reference(token.normalized_text))
                and token.confidence >= MIN_CONFIDENCE
                and abs(token.center_x - hcx) <= align_tol
            ]
            if len(aligned_short) >= MIN_CLUSTER_TOKENS:
                left = max(0, min(token.left for token in aligned_short) - pad)
                right = min(
                    image_width,
                    max(token.left + token.width for token in aligned_short) + pad,
                )
                return (left, right), aligned_short
            return (max(0, hx1 - pad), min(image_width, hx2 + pad)), aligned_short

        # 2. Without a 'Note' header, only accept a left-side short-integer cluster that
        #    sits in its own clear inter-column gutter (not inside prose descriptions,
        #    no financial header above it, and no comma/negative/>=100 amounts in the same X-band).
        short_tokens = [
            token
            for token in body_numeric
            if token.is_short_integer and token.confidence >= MIN_CONFIDENCE
        ]
        clusters = cluster_by_x(short_tokens, image_width)
        eligible = [cluster for cluster in clusters if len(cluster) >= MIN_CLUSTER_TOKENS]
        if not eligible:
            return None, []

        max_gap = max(24.0, image_width * 0.025)
        all_amount_clusters = [
            cl
            for cl in cluster_by_x(body_numeric, image_width)
            if len(cl) >= MIN_CLUSTER_TOKENS
        ]
        non_financial_candidates: list[list[OCRToken]] = []
        for cluster in eligible:
            c_min_x = min(t.center_x for t in cluster)
            c_max_x = max(t.center_x for t in cluster)
            band_nums = [
                t
                for t in body_numeric
                if (c_min_x - max_gap) <= t.center_x <= (c_max_x + max_gap)
            ]
            has_financial_amount = any(
                ("," in t.text or "(" in t.text or len(t.normalized_text) >= 3)
                for t in band_nums
            )
            has_col_header = any(
                header_band_top <= t.center_y <= top_y
                and (c_min_x - max_gap) <= t.center_x <= (c_max_x + max_gap)
                and t.text.strip().lower().rstrip(":") not in {"note", "notes"}
                for t in all_tokens
            )
            right_fin_clusters = [
                cl
                for cl in all_amount_clusters
                if min(t.center_x for t in cl) > c_max_x + max_gap
            ]
            first_fin_x = (
                min(t.left for t in right_fin_clusters[0])
                if right_fin_clusters
                else image_width
            )
            inline_right_count = sum(
                1
                for tok in cluster
                if any(
                    not is_numeric_token(w.text)
                    and abs(w.center_y - tok.center_y) <= 18
                    and (tok.left + tok.width + 4) <= w.center_x <= (first_fin_x - 15)
                    for w in all_tokens
                    if top_y <= w.center_y <= bottom_y
                )
            )
            gap_text_rows = group_rows_by_y(
                [
                    w
                    for w in all_tokens
                    if top_y <= w.center_y <= bottom_y
                    and not is_numeric_token(w.text)
                    and (c_max_x + 12) <= w.center_x <= (first_fin_x - 20)
                ]
            )
            inside_prose_column = inline_right_count >= 2 or len(gap_text_rows) >= 3
            if not has_financial_amount and not has_col_header and not inside_prose_column:
                non_financial_candidates.append(cluster)

        if not non_financial_candidates:
            return None, []
        eligible = non_financial_candidates
    else:
        short_tokens = [
            token for token in numeric_tokens
            if token.is_short_integer and token.confidence >= MIN_CONFIDENCE
        ]
        clusters = cluster_by_x(short_tokens, image_width)
        eligible = [cluster for cluster in clusters if len(cluster) >= MIN_CLUSTER_TOKENS]
        if not eligible:
            return None, []

    def cluster_score(cluster: list[OCRToken]) -> tuple[int, float, float]:
        compactness = max(token.center_x for token in cluster) - min(
            token.center_x for token in cluster
        )
        return len(cluster), -compactness, -min(token.center_x for token in cluster)

    best_cluster = max(eligible, key=cluster_score)
    left = max(0, min(token.left for token in best_cluster) - pad)
    right = min(
        image_width,
        max(token.left + token.width for token in best_cluster) + pad,
    )
    return (left, right), best_cluster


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


def row_has_right_amount(
    token: OCRToken, numbers: Sequence[OCRToken], band_right: int
) -> bool:
    """True when at least one right-hand numeric column token shares this visual row."""
    row_tolerance = max(14.0, token.height * 0.9)
    return any(
        other is not token
        and other.center_x > band_right
        and abs(other.center_y - token.center_y) <= row_tolerance
        for other in numbers
    )


def compute_note_crop_x_bounds(
    all_tokens: Sequence[OCRToken],
    band: tuple[int, int],
    y_bounds: tuple[int, int],
    image_width: int,
) -> tuple[int, int]:
    """Expand the crop into safe inter-column whitespace so wide textual notes are not clipped."""
    band_left, band_right = band
    top_y, bottom_y = y_bounds
    table_tokens = [
        token for token in all_tokens if top_y <= token.center_y <= bottom_y
    ]

    left_edges = [
        token.left + token.width
        for token in table_tokens
        if token.center_x < band_left and (token.left + token.width) < band_left
    ]
    right_edges = [
        token.left
        for token in table_tokens
        if token.center_x > band_right and token.left > band_right
    ]

    left_neighbor_right = max(left_edges) if left_edges else 0
    right_neighbor_left = min(right_edges) if right_edges else image_width

    gutter_margin = max(2, round(image_width * 0.0015))
    max_expand = max(40, round((band_right - band_left) * 1.0))

    crop_left = min(
        band_left,
        max(left_neighbor_right + gutter_margin, band_left - max_expand),
    )
    crop_right = max(
        band_right,
        min(right_neighbor_left - gutter_margin, band_right + max_expand),
    )
    return max(0, crop_left), min(image_width, crop_right)


def is_textual_note_candidate(
    token: OCRToken,
    band: tuple[int, int],
    y_bounds: tuple[int, int],
    numeric_tokens: Sequence[OCRToken],
) -> tuple[bool, str, bool]:
    """Determine if a non-numeric token in the note column is a textual note reference."""
    left, right = band
    top_y, bottom_y = y_bounds

    if token.confidence < MIN_CONFIDENCE:
        return False, "", False
    if not (left <= token.center_x <= right and top_y <= token.center_y <= bottom_y):
        return False, "", False
    if is_numeric_token(token.text):
        return False, "", False

    normalized, repaired = normalize_textual_note_text(token.text)
    if not (MIN_TEXTUAL_LENGTH <= len(normalized) <= MAX_TEXTUAL_LENGTH):
        return False, "", False
    if normalized.isdigit():
        return False, "", False
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/.\- ]*", normalized):
        return False, "", False
    if not any(ch.isalpha() for ch in normalized):
        return False, "", False
    if normalized.lower() in IGNORED_TEXTUAL_WORDS:
        return False, "", False
    if not row_has_right_amount(token, numeric_tokens, right):
        return False, "", False

    needs_review = repaired or token.confidence < LOW_CONFIDENCE_THRESHOLD
    return True, normalized, needs_review


def classify_note_candidate(
    token: OCRToken,
    band: tuple[int, int],
    y_bounds: tuple[int, int],
    numeric_tokens: Sequence[OCRToken],
) -> OCRToken | None:
    """Classify and enrich a token if it is a valid numeric or textual note reference."""
    left, right = band
    top_y, bottom_y = y_bounds

    if (
        (token.is_short_integer or is_dotted_note_reference(token.normalized_text))
        and token.confidence >= MIN_CONFIDENCE
        and left <= token.center_x <= right
        and top_y <= token.center_y <= bottom_y
    ):
        return OCRToken(
            text=token.text,
            left=token.left,
            top=token.top,
            width=token.width,
            height=token.height,
            confidence=token.confidence,
            source=token.source,
            psm=token.psm,
            normalized_text=token.normalized_text,
            note_type="numeric",
            needs_review=token.confidence < LOW_CONFIDENCE_THRESHOLD,
        )

    is_textual, normalized, needs_review = is_textual_note_candidate(
        token, band, y_bounds, numeric_tokens
    )
    if is_textual:
        return OCRToken(
            text=token.text,
            left=token.left,
            top=token.top,
            width=token.width,
            height=token.height,
            confidence=token.confidence,
            source=token.source,
            psm=token.psm,
            normalized_text=normalized,
            note_type="textual",
            needs_review=needs_review,
        )

    return None


def canonicalize_textual_notes(tokens: Sequence[OCRToken]) -> list[OCRToken]:
    """Unify case variations (e.g. 'SOCTE' vs 'SoCTE') across detected textual notes."""
    grouped: dict[str, list[OCRToken]] = {}
    for token in tokens:
        if token.note_type == "textual":
            grouped.setdefault(token.normalized_text.upper(), []).append(token)

    canonical_by_key: dict[str, str] = {}
    for key, members in grouped.items():
        mixed_case = [
            m
            for m in members
            if any(c.islower() for c in m.normalized_text)
            and any(c.isupper() for c in m.normalized_text)
        ]
        if mixed_case:
            best = max(mixed_case, key=lambda item: item.confidence)
            canonical_by_key[key] = best.normalized_text
        elif all(m.normalized_text.islower() for m in members):
            canonical_by_key[key] = key
        else:
            best = max(members, key=lambda item: item.confidence)
            canonical_by_key[key] = best.normalized_text

    result: list[OCRToken] = []
    for token in tokens:
        if token.note_type != "textual":
            result.append(token)
            continue
        canonical = canonical_by_key[token.normalized_text.upper()]
        result.append(
            OCRToken(
                text=token.text,
                left=token.left,
                top=token.top,
                width=token.width,
                height=token.height,
                confidence=token.confidence,
                source=token.source,
                psm=token.psm,
                normalized_text=canonical,
                note_type=token.note_type,
                needs_review=token.needs_review,
            )
        )
    return result


def deduplicate_candidates(
    tokens: Sequence[OCRToken], band: tuple[int, int]
) -> list[OCRToken]:
    """Merge duplicate OCR detections of the same physical note reference across passes."""
    if not tokens:
        return []
    band_width = band[1] - band[0]
    x_tolerance = max(16.0, band_width * 0.5)

    # Prefer higher confidence, composite multi-token references, and targeted PSM 6 crop detections.
    ordered = sorted(
        tokens,
        key=lambda item: (
            1 if (" " in item.normalized_text and not any(ch in item.text for ch in "[]{}")) else 0,
            round(item.confidence, 1),
            1 if item.psm == 6 else 0,
        ),
        reverse=True,
    )
    kept: list[OCRToken] = []
    for candidate in ordered:
        cand_right = candidate.left + candidate.width
        duplicate = any(
            abs(existing.center_y - candidate.center_y)
            <= max(12.0, min(existing.height, candidate.height) * 0.6)
            and (
                abs(existing.center_x - candidate.center_x) <= x_tolerance
                or min(existing.left + existing.width, cand_right)
                > max(existing.left, candidate.left) - 10
            )
            for existing in kept
        )
        if not duplicate:
            kept.append(candidate)

    return sorted(kept, key=lambda item: (item.center_y, item.left))


def merge_adjacent_note_tokens(
    tokens: Sequence[OCRToken],
    crop_left: int,
    crop_right: int,
    y_bounds: tuple[int, int],
) -> list[OCRToken]:
    """Merge multi-token note codes (e.g. 'SOPS' + '4.1') on the same row inside the note gutter."""
    top_y, bottom_y = y_bounds
    in_gutter = [
        tok
        for tok in tokens
        if crop_left <= tok.center_x <= crop_right
        and top_y <= tok.center_y <= bottom_y
    ]
    rows = group_rows_by_y(in_gutter)
    merged: list[OCRToken] = []
    for row in rows:
        ordered = sorted(row, key=lambda item: item.left)
        idx = 0
        while idx < len(ordered):
            curr = ordered[idx]
            if idx + 1 < len(ordered):
                nxt = ordered[idx + 1]
                gap = nxt.left - (curr.left + curr.width)
                max_gap = max(24.0, curr.height * 1.2)
                if (
                    0 <= gap <= max_gap
                    and any(ch.isalpha() for ch in curr.text)
                    and not is_numeric_token(curr.text)
                ):
                    combined_text = f"{curr.text} {nxt.text}".strip()
                    merged.append(
                        OCRToken(
                            text=combined_text,
                            left=curr.left,
                            top=min(curr.top, nxt.top),
                            width=(nxt.left + nxt.width) - curr.left,
                            height=max(curr.top + curr.height, nxt.top + nxt.height)
                            - min(curr.top, nxt.top),
                            confidence=min(curr.confidence, nxt.confidence),
                            source=curr.source,
                            psm=curr.psm,
                            normalized_text=combined_text,
                        )
                    )
                    idx += 2
                    continue
            merged.append(curr)
            idx += 1
    return merged


def detect_note_column(
    image: Image.Image,
    all_tokens: Sequence[OCRToken],
    numeric_tokens: Sequence[OCRToken],
) -> tuple[tuple[int, int] | None, tuple[int, int] | None, list[OCRToken], dict[int, str]]:
    """Locate the note band (if present), restrict to table Y-bounds, and detect numeric & textual notes."""
    y_bounds = detect_table_y_bounds(
        all_tokens, numeric_tokens, None, image.width, image.height
    )
    band, best_cluster = detect_note_band(
        numeric_tokens, image.width, all_tokens=all_tokens, y_bounds=y_bounds
    )
    if band is None:
        return None, y_bounds, [], {}

    # Refine Y-bounds excluding the confirmed note band.
    y_bounds = detect_table_y_bounds(
        all_tokens, numeric_tokens, band, image.width, image.height
    )
    left, right = band
    top_y, bottom_y = y_bounds
    crop_left, crop_right = compute_note_crop_x_bounds(
        all_tokens, band, y_bounds, image.width
    )

    # Targeted OCR on the inter-column note gutter using PSM 6 recovers both isolated
    # single digits missed by full-page PSM 11 and wider textual references without clipping.
    crop_box = (crop_left, top_y, crop_right, min(image.height, bottom_y + 1))
    cleaned_crop = clean_horizontal_rules(image.crop(crop_box))
    _, crop_tokens = extract_ocr_tokens(
        cleaned_crop,
        psm=6,
        offset_x=crop_left,
        offset_y=top_y,
        source="note_column_crop_ocr",
    )

    merged_full = merge_adjacent_note_tokens(all_tokens, crop_left, crop_right, y_bounds)
    merged_crop = merge_adjacent_note_tokens(crop_tokens, crop_left, crop_right, y_bounds)

    cluster_centers = [(t.center_x, t.center_y) for t in best_cluster]
    raw_candidates: list[OCRToken] = []
    for token in (*all_tokens, *crop_tokens, *merged_full, *merged_crop):
        classified = classify_note_candidate(token, band, y_bounds, numeric_tokens)
        if classified is not None:
            raw_candidates.append(classified)

    candidates = canonicalize_textual_notes(deduplicate_candidates(raw_candidates, band))

    reasons: dict[int, str] = {}
    for token in candidates:
        in_initial_cluster = any(
            abs(token.center_x - cx) <= 4.0 and abs(token.center_y - cy) <= 4.0
            for cx, cy in cluster_centers
        )
        if token.note_type == "numeric":
            origin_note = (
                "initial short-integer cluster member"
                if in_initial_cluster
                else "recovered inside detected note column"
            )
            kind_desc = (
                f"dotted numeric reference ({token.normalized_text}"
                if is_dotted_note_reference(token.normalized_text)
                else f"short integer ({len(token.normalized_text)} digit(s)"
            )
        else:
            origin_note = "textual note reference aligned with note column"
            kind_desc = f"textual reference (len={len(token.normalized_text)}"

        row_note = (
            "other numeric tokens share its row"
            if row_has_other_number(token, numeric_tokens)
            else "no other numeric tokens share its row"
        )
        review_note = "; LOW_CONFIDENCE/REVIEW" if token.needs_review else ""
        reasons[id(token)] = (
            f"{kind_desc}, {token.confidence:.0f}% OCR, "
            f"source={token.source}, psm={token.psm}); {origin_note}; "
            f"center ({token.center_x:.1f}, {token.center_y:.1f}) inside "
            f"X={left}..{right}, Y={top_y}..{bottom_y}; {row_note}{review_note}"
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
            f"  [{token.note_type}] original={token.text!r} normalized={token.normalized_text!r} | "
            f"X={token.left}..{token.left + token.width} (center {token.center_x:.1f}), "
            f"Y={token.top}..{token.top + token.height} (center {token.center_y:.1f}), "
            f"confidence={token.confidence:.1f}%, source={token.source}, psm={token.psm}, "
            f"needs_review={token.needs_review}"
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
