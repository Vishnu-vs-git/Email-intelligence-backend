"""Standalone end-to-end ground-truth validation for page 143 table extraction.

Validates the output of ``financial_table_pipeline.run_financial_table_pipeline``
against ``ground_truth.py`` using ``table_comparison.py`` without mixing
ground-truth logic into the extraction pipeline.

Run from the backend root with:
    python src/python/document-processing/tables/end_to_end_validation.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

TABLES_DIR = Path(__file__).resolve().parent
if str(TABLES_DIR) not in sys.path:
    sys.path.insert(0, str(TABLES_DIR))

from financial_table_pipeline import (  # noqa: E402
    resolve_image_path,
    run_financial_table_pipeline,
)
from ground_truth import GROUND_TRUTH  # noqa: E402
from note_column_detection import (  # noqa: E402
    DEFAULT_IMAGE,
    LOW_CONFIDENCE_THRESHOLD,
)
from note_row_association import AssociationRecord  # noqa: E402
from table_comparison import compare_table, normalize_note  # noqa: E402
from table_validation import CONFIDENCE_THRESHOLD as TABLE_CONFIDENCE_THRESHOLD  # noqa: E402


ASSOCIATION_CONFIDENCE_THRESHOLD = 0.70
REQUIRED_PROVENANCE_FIELDS = (
    "original_text",
    "normalized_value",
    "note_type",
    "x",
    "y",
    "bbox",
    "ocr_confidence",
    "source",
    "psm",
    "status",
    "association_confidence",
)


def find_missing_provenance_fields(meta: dict[str, Any]) -> list[str]:
    """Return any missing, empty, or malformed required provenance fields."""
    missing: list[str] = []
    for field in REQUIRED_PROVENANCE_FIELDS:
        if field not in meta or meta[field] is None:
            missing.append(field)
            continue
        value = meta[field]
        if isinstance(value, str) and not value.strip():
            missing.append(field)
        elif field == "note_type" and value == "unknown":
            missing.append(field)
        elif field == "bbox":
            if (
                not isinstance(value, (tuple, list))
                or len(value) != 4
                or value[2] <= value[0]
                or value[3] <= value[1]
            ):
                missing.append(field)
    return missing


def evaluate_note_quality(
    validated_rows: Sequence[dict[str, Any]],
    records: Sequence[AssociationRecord],
    ground_truth: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute numeric/textual accuracy, association correctness, and quality diagnostics."""
    expected_numeric: list[tuple[int, str, str]] = []
    expected_textual: list[tuple[int, str, str]] = []

    for idx, gt_row in enumerate(ground_truth):
        gt_note = gt_row.get("note")
        if gt_note is None:
            continue
        norm_gt = normalize_note(gt_note)
        entry = (idx + 1, gt_row["description"], norm_gt)
        if norm_gt.isdigit():
            expected_numeric.append(entry)
        else:
            expected_textual.append(entry)

    matched_records = [
        rec for rec in records if rec.status in {"MATCHED", "MATCHED_LOW_CONFIDENCE"}
    ]
    ambiguous_records = [rec for rec in records if rec.status == "AMBIGUOUS"]
    unmatched_records = [rec for rec in records if rec.status == "UNMATCHED"]
    low_conf_ocr = [
        rec for rec in records if rec.token.confidence < LOW_CONFIDENCE_THRESHOLD
    ]
    low_conf_assoc = [
        rec
        for rec in matched_records
        if rec.association_confidence < ASSOCIATION_CONFIDENCE_THRESHOLD
        or rec.status == "MATCHED_LOW_CONFIDENCE"
    ]

    # Check duplicate token assignments (same physical token object) or multiple notes on a row.
    seen_token_ids: set[int] = set()
    duplicate_tokens: list[AssociationRecord] = []
    for rec in matched_records:
        tid = id(rec.token)
        if tid in seen_token_ids:
            duplicate_tokens.append(rec)
        seen_token_ids.add(tid)

    multi_note_rows = [
        (idx + 1, row["description"], [n["normalized_value"] for n in row["note"]])
        for idx, row in enumerate(validated_rows)
        if len(row["note"]) > 1
    ]

    # Row-by-row ground-truth note matching, false positives, and missed notes.
    numeric_matched_correctly = 0
    textual_matched_correctly = 0
    missed_references: list[tuple[int, str, str]] = []
    false_positives: list[tuple[int, str, list[str]]] = []

    common_rows = min(len(validated_rows), len(ground_truth))
    for idx in range(common_rows):
        gt_note = normalize_note(ground_truth[idx].get("note"))
        extracted_notes = [
            normalize_note(n["normalized_value"]) for n in validated_rows[idx]["note"]
        ]
        if gt_note is None:
            if extracted_notes:
                false_positives.append(
                    (idx + 1, ground_truth[idx]["description"], extracted_notes)
                )
        else:
            if extracted_notes == [gt_note]:
                if gt_note.isdigit():
                    numeric_matched_correctly += 1
                else:
                    textual_matched_correctly += 1
            else:
                missed_references.append(
                    (idx + 1, ground_truth[idx]["description"], gt_note)
                )
                extra = [n for n in extracted_notes if n != gt_note]
                if extra:
                    false_positives.append(
                        (idx + 1, ground_truth[idx]["description"], extra)
                    )

    for idx in range(common_rows, len(ground_truth)):
        gt_note = normalize_note(ground_truth[idx].get("note"))
        if gt_note is not None:
            missed_references.append((idx + 1, ground_truth[idx]["description"], gt_note))

    for idx in range(common_rows, len(validated_rows)):
        extra = [normalize_note(n["normalized_value"]) for n in validated_rows[idx]["note"]]
        if extra:
            false_positives.append((idx + 1, validated_rows[idx]["description"], extra))

    # Verify all provenance fields are populated on every detected reference
    # (both AssociationRecord serialization and serialized logical-row note entries).
    provenance_gaps: list[tuple[str, str]] = []
    for idx, rec in enumerate(records, start=1):
        meta = rec.to_metadata_dict()
        missing = find_missing_provenance_fields(meta)
        if missing:
            provenance_gaps.append((f"record #{idx}", ", ".join(missing)))

    for row_idx, row in enumerate(validated_rows, start=1):
        for note_idx, note_item in enumerate(row.get("note", []), start=1):
            missing = find_missing_provenance_fields(note_item)
            if missing:
                provenance_gaps.append(
                    (f"row {row_idx} note #{note_idx}", ", ".join(missing))
                )

    return {
        "expected_numeric_count": len(expected_numeric),
        "matched_numeric_count": numeric_matched_correctly,
        "expected_textual_count": len(expected_textual),
        "matched_textual_count": textual_matched_correctly,
        "detected_total": len(records),
        "matched_total": len(matched_records),
        "false_positives": false_positives,
        "missed_references": missed_references,
        "duplicate_tokens": duplicate_tokens,
        "multi_note_rows": multi_note_rows,
        "ambiguous_records": ambiguous_records,
        "unmatched_records": unmatched_records,
        "low_conf_ocr": low_conf_ocr,
        "low_conf_assoc": low_conf_assoc,
        "provenance_gaps": provenance_gaps,
    }


def display_full_validation_report(
    image_path: Path,
    band: tuple[int, int] | None,
    y_bounds: tuple[int, int] | None,
    validated_rows: Sequence[dict[str, Any]],
    records: Sequence[AssociationRecord],
    table_validation_results: Sequence[dict[str, Any]],
    comparison_results: Sequence[dict[str, Any]],
    note_quality: dict[str, Any],
) -> None:
    print("=" * 100)
    print("END-TO-END FINANCIAL TABLE VALIDATION REPORT")
    print("=" * 100)
    print(f"Input image: {image_path}")
    print(f"Detected note-column band: {band}")
    print(f"Inferred table Y bounds: {y_bounds}")
    print(f"Logical rows reconstructed: {len(validated_rows)} (expected {len(GROUND_TRUTH)})")

    # 1-5. Per-row comparison summary (descriptions, financial values, notes)
    print("\n1-5. ROW-BY-ROW GROUND-TRUTH VALIDATION")
    print("-" * 100)
    total_desc = 0
    matched_desc = 0
    total_vals = 0
    matched_vals = 0
    value_mismatches: list[str] = []
    desc_mismatches: list[str] = []

    for comp in comparison_results:
        row_num = comp["row_number"]
        if "value_results" not in comp:
            print(f"Row {row_num:2d} | {comp['status']} | {comp['description']} | issues={comp['issues']}")
            continue

        total_desc += 1
        if comp["description_match"]:
            matched_desc += 1
        else:
            desc_mismatches.append(
                f"Row {row_num}: expected={comp['description']!r}, "
                f"actual={validated_rows[row_num - 1]['description']!r}"
            )

        row_val_matches = 0
        for v in comp["value_results"]:
            total_vals += 1
            if v["match"]:
                matched_vals += 1
                row_val_matches += 1
            else:
                value_mismatches.append(
                    f"Row {row_num} Col {v['column']}: expected={v['expected']!r}, actual={v['actual']!r}"
                )

        print(
            f"Row {row_num:2d} | {comp['status']:8s} | desc_ok={str(comp['description_match']):5s} | "
            f"vals={row_val_matches}/4 | note_ok={str(comp['note_match']):5s} "
            f"(exp={comp['expected_note']!r}, got={comp['extracted_note']!r}) | "
            f"{comp['description']}"
        )

    # Structural & OCR-confidence summary from table_validation.py
    tesseract_count = sum(r["statistics"]["tesseract_values"] for r in table_validation_results)
    opencv_count = sum(r["statistics"]["opencv_values"] for r in table_validation_results)
    table_review_issues = [
        (r["row_number"], r["description"], r["issues"])
        for r in table_validation_results
        if r["issues"]
    ]

    print("\nSUMMARY METRICS")
    print("-" * 100)
    print(f"1. Description validation : {matched_desc}/{total_desc} ({matched_desc / total_desc * 100:.2f}%)")
    if desc_mismatches:
        for msg in desc_mismatches:
            print(f"   - Mismatch: {msg}")
    print(
        f"2. Financial value validation : {matched_vals}/{total_vals} "
        f"({matched_vals / total_vals * 100:.2f}%) | "
        f"sources: Tesseract={tesseract_count}, OpenCV={opencv_count}"
    )
    if value_mismatches:
        for msg in value_mismatches:
            print(f"   - Mismatch: {msg}")
    print(
        f"3. Numeric note references    : {note_quality['matched_numeric_count']}/"
        f"{note_quality['expected_numeric_count']} "
        f"({note_quality['matched_numeric_count'] / note_quality['expected_numeric_count'] * 100:.2f}%)"
    )
    print(
        f"4. Textual note references    : {note_quality['matched_textual_count']}/"
        f"{note_quality['expected_textual_count']} "
        f"({note_quality['matched_textual_count'] / note_quality['expected_textual_count'] * 100:.2f}%)"
    )
    total_exp_notes = (
        note_quality["expected_numeric_count"] + note_quality["expected_textual_count"]
    )
    total_ok_notes = (
        note_quality["matched_numeric_count"] + note_quality["matched_textual_count"]
    )
    print(
        f"5. Total note row associations: {total_ok_notes}/{total_exp_notes} "
        f"({total_ok_notes / total_exp_notes * 100:.2f}%)"
    )

    print("\n6. DETECTION & TABLE QUALITY DIAGNOSTICS")
    print("-" * 100)
    print(f"False positives               : {len(note_quality['false_positives'])}")
    for fp in note_quality["false_positives"]:
        print(f"  - Row {fp[0]} ({fp[1]}): {fp[2]}")
    print(f"Missed references             : {len(note_quality['missed_references'])}")
    for miss in note_quality["missed_references"]:
        print(f"  - Row {miss[0]} ({miss[1]}): expected {miss[2]!r}")
    print(
        f"Duplicate detections          : {len(note_quality['duplicate_tokens'])} "
        f"(multi-note rows: {len(note_quality['multi_note_rows'])})"
    )
    print(f"Ambiguous associations        : {len(note_quality['ambiguous_records'])}")
    print(f"Unmatched references          : {len(note_quality['unmatched_records'])}")
    print(
        f"Low-confidence note OCR (<{LOW_CONFIDENCE_THRESHOLD:.0f}%): "
        f"{len(note_quality['low_conf_ocr'])}"
    )
    print(
        f"Low-confidence associations (<{ASSOCIATION_CONFIDENCE_THRESHOLD:.2f}): "
        f"{len(note_quality['low_conf_assoc'])}"
    )
    print(
        f"table_validation.py row flags (<{TABLE_CONFIDENCE_THRESHOLD:.0f}% financial OCR / issues): "
        f"{len(table_review_issues)}"
    )
    for r_num, r_desc, issues in table_review_issues:
        print(f"  - Row {r_num} ({r_desc}): {'; '.join(issues)}")

    print("\n7. NOTE REFERENCE PROVENANCE")
    print("-" * 100)
    print(f"Missing provenance fields     : {len(note_quality['provenance_gaps'])}")
    for location, fields in note_quality["provenance_gaps"]:
        print(f"  - {location}: {fields}")
    for idx, rec in enumerate(records, start=1):
        meta = rec.to_metadata_dict()
        row_info = (
            f"Row {rec.matched_row.row_index + 1:2d}"
            if rec.matched_row is not None
            else "Unassigned"
        )
        print(
            f"  #{idx:2d} [{meta['note_type']:7s}] {row_info} | "
            f"orig={meta['original_text']!r:7s} norm={meta['normalized_value']!r:7s} | "
            f"center=({meta['x']:5.1f}, {meta['y']:6.1f}) bbox={meta['bbox']} | "
            f"ocr_conf={meta['ocr_confidence']:5.1f}% source={meta['source']:20s} psm={meta['psm']:2d} | "
            f"status={meta['status']:7s} assoc_conf={meta['association_confidence']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE)
    args = parser.parse_args()

    image_path = resolve_image_path(args.image)
    pipeline_result = run_financial_table_pipeline(image_path)

    validated_rows = pipeline_result.rows
    records = pipeline_result.association_records
    table_validation_results = pipeline_result.validation_results
    comparison_results = compare_table(validated_rows)
    note_quality = evaluate_note_quality(validated_rows, records, GROUND_TRUTH)

    display_full_validation_report(
        pipeline_result.image_path,
        pipeline_result.note_column_band,
        pipeline_result.table_y_bounds,
        validated_rows,
        records,
        table_validation_results,
        comparison_results,
        note_quality,
    )


if __name__ == "__main__":
    main()
