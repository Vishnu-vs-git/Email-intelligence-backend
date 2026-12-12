"""Standalone experiment to associate detected note references with logical rows.

Reuses logical row reconstruction from ``table_reconstruction.py`` and automatic
note-column detection from ``note_column_detection.py`` without modifying either
file or integrating into the main pipeline.

Run from the backend root with:
    python src/python/document-processing/tables/note_row_association.py
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any, Sequence

from PIL import Image
import pytesseract

TABLES_DIR = Path(__file__).resolve().parent
if str(TABLES_DIR) not in sys.path:
    sys.path.insert(0, str(TABLES_DIR))

from note_column_detection import (  # noqa: E402
    BACKEND_ROOT,
    DEFAULT_IMAGE,
    TESSERACT_EXE,
    OCRToken,
    detect_note_column,
    extract_ocr_tokens,
    is_numeric_token,
)
from table_reconstruction import (  # noqa: E402
    add_detected_dashes,
    extract_words,
    group_visual_rows,
    merge_logical_rows,
)


@dataclass(frozen=True)
class RowCandidate:
    row_index: int
    row_y: float
    description: str
    distance: float


@dataclass(frozen=True)
class AssociationRecord:
    token: OCRToken
    status: str  # "MATCHED", "AMBIGUOUS", or "UNMATCHED"
    matched_row: RowCandidate | None
    candidate_rows: tuple[RowCandidate, ...]
    tolerance_used: float
    ambiguity_margin: float
    association_confidence: float
    reason: str

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize the token and association metadata in original image coordinates."""
        return {
            "original_text": self.token.text,
            "normalized_value": self.token.normalized_text,
            "note_type": self.token.note_type,
            "x": round(self.token.center_x, 1),
            "y": round(self.token.center_y, 1),
            "bbox": (
                self.token.left,
                self.token.top,
                self.token.left + self.token.width,
                self.token.top + self.token.height,
            ),
            "ocr_confidence": round(self.token.confidence, 1),
            "source": self.token.source,
            "psm": self.token.psm,
            "needs_review": self.token.needs_review,
            "status": self.status,
            "vertical_distance": (
                round(self.matched_row.distance, 1) if self.matched_row else None
            ),
            "association_confidence": round(self.association_confidence, 3),
        }


def reconstruct_logical_rows(image_path: Path) -> list[dict[str, Any]]:
    """Reuse existing logical row reconstruction from table_reconstruction.py."""
    previous_cwd = Path.cwd()
    os.chdir(BACKEND_ROOT)
    try:
        # Suppress verbose dash-detection stdout from the helper module.
        with redirect_stdout(StringIO()):
            words = extract_words(str(image_path))
            words = add_detected_dashes(words, str(image_path))
        visual_rows = group_visual_rows(words)
        return merge_logical_rows(visual_rows)
    finally:
        os.chdir(previous_cwd)


def compute_geometry_tolerances(
    note_tokens: Sequence[OCRToken],
    logical_rows: Sequence[dict[str, Any]],
) -> tuple[float, float, float, float]:
    """Derive adaptive vertical matching and ambiguity tolerances from OCR/row geometry."""
    heights = sorted(token.height for token in note_tokens) if note_tokens else [24]
    median_height = float(heights[len(heights) // 2])

    row_ys = sorted(float(row["y"]) for row in logical_rows)
    gaps = [b - a for a, b in zip(row_ys, row_ys[1:]) if b > a]
    min_row_gap = float(min(gaps)) if gaps else median_height * 2.5

    # Allow alignment offsets up to roughly one token height while staying
    # strictly below half of the tightest inter-row spacing.
    match_tolerance = max(14.0, min(median_height * 1.1, min_row_gap * 0.48))
    ambiguity_margin = max(6.0, min(median_height * 0.35, match_tolerance * 0.4))
    return median_height, min_row_gap, match_tolerance, ambiguity_margin


def compute_association_confidence(
    token: OCRToken, distance: float, tolerance: float
) -> float:
    """Combine OCR confidence and normalized vertical alignment proximity into [0, 1]."""
    ocr_score = max(0.0, min(1.0, token.confidence / 100.0))
    proximity_score = max(0.0, 1.0 - (distance / max(tolerance, 1.0)))
    return 0.5 * ocr_score + 0.5 * proximity_score


def associate_notes_to_rows(
    note_tokens: Sequence[OCRToken],
    logical_rows: Sequence[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[AssociationRecord],
    dict[str, float],
]:
    """Associate detected note tokens with logical rows using vertical Y-proximity."""
    median_height, min_row_gap, base_tolerance, base_ambiguity = (
        compute_geometry_tolerances(note_tokens, logical_rows)
    )
    geometry_info = {
        "median_note_height": median_height,
        "min_row_gap": min_row_gap,
        "match_tolerance": base_tolerance,
        "ambiguity_margin": base_ambiguity,
    }

    # Build a shallow copy of logical rows so existing row structures are preserved
    # without mutating upstream data.
    enriched_rows: list[dict[str, Any]] = []
    for index, row in enumerate(logical_rows):
        enriched_rows.append(
            {
                "row_index": index,
                "y": row["y"],
                "description": row["description"],
                "existing_notes": list(row.get("note", [])),
                "associated_notes": [],
                "ambiguous_notes": [],
                "columns": row["columns"],
            }
        )

    # Step 1: For each distinct detected token, collect candidate rows within adaptive tolerance.
    token_candidates: dict[int, list[RowCandidate]] = {}
    token_tolerances: dict[int, tuple[float, float]] = {}

    for token_idx, token in enumerate(note_tokens):
        token_tol = max(
            base_tolerance,
            min(max(token.height, median_height) * 1.1, min_row_gap * 0.48),
        )
        token_amb = max(base_ambiguity, token.height * 0.35)
        token_tolerances[token_idx] = (token_tol, token_amb)

        candidates = [
            RowCandidate(
                row_index=row["row_index"],
                row_y=float(row["y"]),
                description=row["description"],
                distance=abs(token.center_y - float(row["y"])),
            )
            for row in enriched_rows
            if abs(token.center_y - float(row["y"])) <= token_tol
        ]
        candidates.sort(key=lambda item: item.distance)
        token_candidates[token_idx] = candidates

    # Step 2: Check per-token row ties and group clear primary proposals by target row.
    records_by_token: dict[int, AssociationRecord] = {}
    proposals_by_row: dict[int, list[tuple[int, RowCandidate]]] = {}

    for token_idx, token in enumerate(note_tokens):
        candidates = token_candidates[token_idx]
        token_tol, token_amb = token_tolerances[token_idx]

        if not candidates:
            records_by_token[token_idx] = AssociationRecord(
                token=token,
                status="UNMATCHED",
                matched_row=None,
                candidate_rows=(),
                tolerance_used=token_tol,
                ambiguity_margin=token_amb,
                association_confidence=0.0,
                reason=f"no logical row within adaptive tolerance ({token_tol:.1f} px)",
            )
            continue

        if len(candidates) >= 2 and (candidates[1].distance - candidates[0].distance) <= token_amb:
            records_by_token[token_idx] = AssociationRecord(
                token=token,
                status="AMBIGUOUS",
                matched_row=None,
                candidate_rows=tuple(candidates),
                tolerance_used=token_tol,
                ambiguity_margin=token_amb,
                association_confidence=0.0,
                reason=(
                    f"multiple rows within ambiguity margin ({token_amb:.1f} px): "
                    + ", ".join(
                        f"row {c.row_index + 1} (d={c.distance:.1f}px)"
                        for c in candidates[:2]
                    )
                ),
            )
            continue

        best_row = candidates[0]
        proposals_by_row.setdefault(best_row.row_index, []).append((token_idx, best_row))

    # Step 3: Resolve row conflicts without ever assigning the same token twice or
    # silently forcing near-tied tokens onto the same row.
    assigned_tokens: set[int] = set()
    assigned_rows: set[int] = set()

    for row_index, contenders in sorted(proposals_by_row.items()):
        contenders.sort(key=lambda pair: pair[1].distance)
        best_token_idx, best_candidate = contenders[0]
        token = note_tokens[best_token_idx]
        token_tol, token_amb = token_tolerances[best_token_idx]

        if len(contenders) > 1:
            second_token_idx, second_candidate = contenders[1]
            if (second_candidate.distance - best_candidate.distance) <= token_amb:
                for t_idx, cand in contenders:
                    t_tol, t_amb = token_tolerances[t_idx]
                    rec = AssociationRecord(
                        token=note_tokens[t_idx],
                        status="AMBIGUOUS",
                        matched_row=None,
                        candidate_rows=tuple(token_candidates[t_idx]),
                        tolerance_used=t_tol,
                        ambiguity_margin=t_amb,
                        association_confidence=0.0,
                        reason=(
                            f"multiple note tokens compete closely for row {row_index + 1} "
                            f"(d={cand.distance:.1f} px)"
                        ),
                    )
                    records_by_token[t_idx] = rec
                    enriched_rows[row_index]["ambiguous_notes"].append(rec.to_metadata_dict())
                continue

        # Assign the unambiguous winning token to this logical row.
        assert best_token_idx not in assigned_tokens
        assigned_tokens.add(best_token_idx)
        assigned_rows.add(row_index)
        assoc_conf = compute_association_confidence(
            token, best_candidate.distance, token_tol
        )
        match_status = "MATCHED_LOW_CONFIDENCE" if token.needs_review else "MATCHED"
        review_suffix = "; low OCR confidence/repaired text flagged for review" if token.needs_review else ""
        rec = AssociationRecord(
            token=token,
            status=match_status,
            matched_row=best_candidate,
            candidate_rows=tuple(token_candidates[best_token_idx]),
            tolerance_used=token_tol,
            ambiguity_margin=token_amb,
            association_confidence=assoc_conf,
            reason=(
                f"unique nearest logical row within tolerance ({token_tol:.1f} px), "
                f"|dy|={best_candidate.distance:.1f} px{review_suffix}"
            ),
        )
        records_by_token[best_token_idx] = rec
        enriched_rows[row_index]["associated_notes"].append(rec.to_metadata_dict())

        # Any remaining non-winning contenders on this row are flagged for review
        # rather than forced silently.
        for displaced_idx, displaced_cand in contenders[1:]:
            d_tol, d_amb = token_tolerances[displaced_idx]
            fallback = [
                cand
                for cand in token_candidates[displaced_idx]
                if cand.row_index not in assigned_rows
            ]
            rec_displaced = AssociationRecord(
                token=note_tokens[displaced_idx],
                status="AMBIGUOUS" if fallback else "UNMATCHED",
                matched_row=None,
                candidate_rows=tuple(token_candidates[displaced_idx]),
                tolerance_used=d_tol,
                ambiguity_margin=d_amb,
                association_confidence=0.0,
                reason=(
                    f"row {row_index + 1} claimed by closer token "
                    f"(|dy|={best_candidate.distance:.1f} vs {displaced_cand.distance:.1f} px)"
                ),
            )
            records_by_token[displaced_idx] = rec_displaced
            if rec_displaced.status == "AMBIGUOUS":
                enriched_rows[row_index]["ambiguous_notes"].append(
                    rec_displaced.to_metadata_dict()
                )

    ordered_records = [records_by_token[idx] for idx in range(len(note_tokens))]
    return enriched_rows, ordered_records, geometry_info


def display_association_results(
    image_path: Path,
    band: tuple[int, int] | None,
    y_bounds: tuple[int, int] | None,
    geometry_info: dict[str, float],
    enriched_rows: Sequence[dict[str, Any]],
    records: Sequence[AssociationRecord],
) -> None:
    print(f"Input image: {image_path}")
    print(f"Detected note-column band: {band}")
    print(f"Inferred table Y bounds: {y_bounds}")
    print(
        "Adaptive geometry: "
        f"median_note_height={geometry_info['median_note_height']:.1f}px, "
        f"min_row_gap={geometry_info['min_row_gap']:.1f}px, "
        f"match_tolerance={geometry_info['match_tolerance']:.1f}px, "
        f"ambiguity_margin={geometry_info['ambiguity_margin']:.1f}px"
    )

    print("\nLOGICAL ROW -> NOTE REFERENCE ASSOCIATIONS")
    print("=" * 110)
    for row in enriched_rows:
        row_num = row["row_index"] + 1
        desc = row["description"] or "[No description]"
        assoc = row["associated_notes"]
        existing_non_numeric = [
            item["text"]
            for item in row["existing_notes"]
            if not item["text"].strip().isdigit()
        ]
        if assoc:
            for item in assoc:
                print(
                    f"Row {row_num:2d} | Y={row['y']:4d} | {desc:<52s} | "
                    f"[{item['note_type']}] note={item['normalized_value']!r} (raw={item['original_text']!r}) | "
                    f"X={item['x']:5.1f}, Y={item['y']:6.1f} | |dy|={item['vertical_distance']:4.1f}px | "
                    f"status={item['status']} (assoc_conf={item['association_confidence']:.3f}, "
                    f"ocr_conf={item['ocr_confidence']:.1f}%, source={item['source']}, psm={item['psm']})"
                )
        elif existing_non_numeric:
            print(
                f"Row {row_num:2d} | Y={row['y']:4d} | {desc:<52s} | "
                f"existing_note={', '.join(existing_non_numeric)!r} | status=EXISTING_NON_NUMERIC"
            )
        else:
            print(
                f"Row {row_num:2d} | Y={row['y']:4d} | {desc:<52s} | "
                "note=[None] | status=NO_NOTE"
            )

    matched_records = [
        rec for rec in records if rec.status in {"MATCHED", "MATCHED_LOW_CONFIDENCE"}
    ]
    numeric_count = sum(1 for rec in matched_records if rec.token.note_type == "numeric")
    textual_count = sum(1 for rec in matched_records if rec.token.note_type == "textual")
    print(
        f"\nSummary: total_matched={len(matched_records)} "
        f"(numeric={numeric_count}, textual={textual_count})"
    )

    review_needed = [
        rec
        for rec in records
        if rec.status in {"AMBIGUOUS", "UNMATCHED", "MATCHED_LOW_CONFIDENCE"}
    ]
    print("\nAMBIGUOUS, LOW-CONFIDENCE, OR UNMATCHED REFERENCES")
    print("=" * 110)
    if not review_needed:
        print("None (all detected numeric and textual note references matched cleanly).")
    else:
        for rec in review_needed:
            tok = rec.token
            print(
                f"  status={rec.status} | [{tok.note_type}] original={tok.text!r} normalized={tok.normalized_text!r} | "
                f"X={tok.center_x:.1f}, Y={tok.center_y:.1f}, "
                f"ocr_conf={tok.confidence:.1f}%, source={tok.source}, psm={tok.psm} | "
                f"reason={rec.reason}"
            )
            for cand in rec.candidate_rows:
                print(
                    f"    candidate row {cand.row_index + 1}: Y={cand.row_y:.0f}, "
                    f"|dy|={cand.distance:.1f}px, desc={cand.description!r}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE)
    args = parser.parse_args()

    image_path = args.image if args.image.is_absolute() else BACKEND_ROOT / args.image
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if TESSERACT_EXE.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_EXE)

    image = Image.open(image_path).convert("RGB")
    _, tokens = extract_ocr_tokens(image, psm=11, source="full_page_ocr")
    numeric_tokens = [token for token in tokens if is_numeric_token(token.text)]
    band, y_bounds, note_tokens, _ = detect_note_column(image, tokens, numeric_tokens)

    logical_rows = reconstruct_logical_rows(image_path)
    enriched_rows, records, geometry_info = associate_notes_to_rows(
        note_tokens, logical_rows
    )
    display_association_results(
        image_path, band, y_bounds, geometry_info, enriched_rows, records
    )


if __name__ == "__main__":
    main()
