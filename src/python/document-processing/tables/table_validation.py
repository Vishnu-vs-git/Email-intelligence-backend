
import re
from typing import Any, Sequence

CONFIDENCE_THRESHOLD = 85.0


# --------------------------------------------------
# VALIDATE RECONSTRUCTED TABLE
# --------------------------------------------------

def validate_table(logical_rows):

    validation_results = []

    for index, row in enumerate(logical_rows, start=1):

        issues = []

        tesseract_values = 0
        opencv_values = 0
        note_count = 0

        # 1. Validate description.
        if not row["description"].strip():
            issues.append("Missing row description")

        # 2. Validate note references.
        notes = row.get("note", [])

        for note in notes:

            note_text = str(note.get("text", "")).strip()

            if not note_text:
                issues.append("Empty note reference")
                continue

            note_count += 1

            # Accept integer, dotted numeric (e.g. 12.2), and textual references (e.g. SoCTE).
            if not (
                note_text.isdigit()
                or bool(re.fullmatch(r"\d{1,2}\.\d{1,2}", note_text))
                or note.get("note_type") == "textual"
                or note_text.upper() == "SOCTE"
            ):
                issues.append(
                    f"Unexpected note reference: {note_text}"
                )

            if (
                note.get("needs_review")
                or note.get("status") == "MATCHED_LOW_CONFIDENCE"
            ):
                note_conf = note.get("ocr_confidence", note.get("confidence"))
                issues.append(
                    f"Low-confidence or uncertain note reference requires review: "
                    f"{note_text} ({note_conf})"
                )

        # 3. Validate financial values.
        all_values = []
        missing_columns = []

        for column_number in sorted(row["columns"].keys()):
            values = row["columns"][column_number]

            if not values:
                missing_columns.append(column_number)
                continue

            for value in values:

                all_values.append(value)

                source = value.get("source", "tesseract")

                # Validate Tesseract OCR or native PyMuPDF confidence.
                if source in {"tesseract", "tesseract_cell_crop", "pymupdf_native"}:

                    tesseract_values += 1
                    value_text = str(value.get("text", ""))

                    if value_text.count("(") != value_text.count(")"):
                        issues.append(
                            f"Unbalanced parentheses in Column "
                            f"{column_number}: {value_text}"
                        )

                    confidence = value.get("confidence")

                    if confidence is None:

                        issues.append(
                            f"Missing OCR confidence in Column "
                            f"{column_number}: {value_text}"
                        )

                    elif confidence < CONFIDENCE_THRESHOLD:

                        issues.append(
                            f"Low OCR confidence in Column "
                            f"{column_number}: {value_text} "
                            f"({confidence})"
                        )

                    if value.get("recovery_decision") == "UNRECOVERED":
                        issues.append(
                            f"Unrecovered financial value in Column "
                            f"{column_number}: {value_text}"
                        )

                # Validate OpenCV-detected marks separately.
                elif source == "opencv":

                    opencv_values += 1

                    if value["text"] != "—":

                        issues.append(
                            f"Unexpected OpenCV symbol in Column "
                            f"{column_number}: {value['text']}"
                        )

                else:

                    issues.append(
                        f"Unknown detection source in Column "
                        f"{column_number}: {source}"
                    )

        # 4. Check whether financial columns are blank (all or individual missing cells).
        if not all_values:

            issues.append("No financial values detected")

        else:

            for column_number in missing_columns:
                issues.append(
                    f"Missing financial value in Column {column_number}"
                )

        # 5. Check unassigned numbers.
        if row["unassigned_numbers"]:

            unassigned_values = ", ".join(
                item["text"]
                for item in row["unassigned_numbers"]
            )

            issues.append(
                "Unassigned numbers require review: "
                + unassigned_values
            )

        # 6. Check ambiguous descriptions and failed recovery attempts.
        if row.get("ambiguous_descriptions"):

            issues.append(
                "Ambiguous descriptions require review: "
                + ", ".join(row["ambiguous_descriptions"])
            )

        desc_recovery = row.get("description_recovery")
        if desc_recovery and desc_recovery.get("needs_review"):
            issues.append(
                "Truncated description recovery failed; manual review required: "
                + str(desc_recovery.get("original_description", ""))
            )

        for rec in row.get("cell_recovery_attempts", []):
            if rec.get("needs_review") and rec.get("trigger_reason") == "missing_cell":
                low_candidates = [
                    f"{cand['text']} ({cand['confidence']}%)"
                    for attempt in rec.get("attempts", [])
                    for cand in attempt.get("candidates", [])
                ]
                if low_candidates:
                    issues.append(
                        f"Low-confidence/unaccepted recovery candidates in Column "
                        f"{rec['column']}: {', '.join(low_candidates[:3])}"
                    )

        # 7. Store validation result.
        validation_results.append({

            "row_number": index,

            "description": row["description"],

            "status": (
                "REVIEW_REQUIRED"
                if issues
                else "PASSED"
            ),

            "issues": issues,

            "statistics": {
                "tesseract_values": tesseract_values,
                "opencv_values": opencv_values,
                "note_count": note_count
            }

        })

    return validation_results


# --------------------------------------------------
# DISPLAY VALIDATION RESULTS
# --------------------------------------------------

def display_validation_results(results):

    print("\nFINANCIAL TABLE VALIDATION")
    print("=" * 90)

    passed = 0
    review_required = 0

    total_tesseract = 0
    total_opencv = 0
    total_notes = 0

    for result in results:

        print(
            f"\nRow {result['row_number']}: "
            f"{result['description']}"
        )

        print(f"Status: {result['status']}")

        statistics = result["statistics"]

        print(
            f"  Tesseract values: "
            f"{statistics['tesseract_values']}"
        )

        print(
            f"  OpenCV values: "
            f"{statistics['opencv_values']}"
        )

        print(
            f"  Note references: "
            f"{statistics['note_count']}"
        )

        total_tesseract += statistics["tesseract_values"]
        total_opencv += statistics["opencv_values"]
        total_notes += statistics["note_count"]

        if result["issues"]:

            for issue in result["issues"]:
                print(f"  - {issue}")

            review_required += 1

        else:

            print("  No validation issues detected.")
            passed += 1

    # --------------------------------------------------
    # VALIDATION SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 90)

    print("VALIDATION SUMMARY")

    print(f"Passed: {passed}")
    print(f"Review required: {review_required}")
    print(f"Total rows: {len(results)}")

    print("\nDETECTION SOURCE SUMMARY")

    print(f"Tesseract values: {total_tesseract}")
    print(f"OpenCV values: {total_opencv}")

    print(
        f"Total financial values: "
        f"{total_tesseract + total_opencv}"
    )

    print(f"Total note references: {total_notes}")


def validate_general_table(
    *,
    num_columns: int,
    rows: Sequence[dict[str, Any]] | list[dict[str, Any]],
    column_labels: Sequence[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Validate structure and cell integrity for digital or non-financial tables.

    Preserves legitimate empty cells without error while rejecting empty/malformed grids.
    Never modifies numerical values.
    """
    issues: list[str] = []
    if num_columns < 2:
        issues.append(f"Table has fewer than 2 columns ({num_columns})")
    if not rows:
        issues.append("Table contains no data rows")

    non_empty_cells = 0
    empty_cells = 0
    ragged_rows = 0
    row_validations: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        row_issues: list[str] = []
        cells = row.get("cells") or {}
        if len(cells) != num_columns:
            ragged_rows += 1
            row_issues.append(
                f"Expected {num_columns} columns, found {len(cells)}"
            )

        row_non_empty = 0
        for col_idx in range(1, num_columns + 1):
            cell = cells.get(str(col_idx)) or cells.get(col_idx) or {}
            txt = cell.get("text")
            if txt is not None and str(txt).strip():
                row_non_empty += 1
                non_empty_cells += 1
            else:
                empty_cells += 1

        desc = str(row.get("description") or "").strip()
        if row_non_empty == 0 and not desc:
            row_issues.append("Row contains no extractable text or values")

        row_validations.append(
            {
                "row_number": idx,
                "status": "REVIEW_REQUIRED" if row_issues else "PASSED",
                "issues": row_issues,
            }
        )

    if rows and non_empty_cells == 0:
        issues.append("All table body cells are empty")
    if ragged_rows > 0:
        issues.append(f"{ragged_rows} row(s) have inconsistent column counts")

    has_meaningful_labels = bool(
        column_labels
        and any(str(lbl).strip() and not str(lbl).strip().startswith("Col") for lbl in column_labels)
    )
    if not has_meaningful_labels and len(rows) < 2 and non_empty_cells <= 2:
        issues.append("Malformed table without headers or sufficient rows")

    is_empty_or_malformed = bool(
        num_columns < 2
        or not rows
        or non_empty_cells == 0
    )

    return {
        "is_valid": len(issues) == 0,
        "is_empty_or_malformed": is_empty_or_malformed,
        "issues": issues,
        "non_empty_cells": non_empty_cells,
        "empty_cells": empty_cells,
        "ragged_rows": ragged_rows,
        "row_validations": row_validations,
    }
