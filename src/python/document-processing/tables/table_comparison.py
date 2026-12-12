
import re

from ground_truth import GROUND_TRUTH


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def normalize_value(value):

    if value is None:
        return None

    value = str(value).strip()

    # Remove commas and spaces.
    value = value.replace(",", "")
    value = value.replace(" ", "")

    # Normalize dash characters.
    if value in {"—", "–", "-", "_"}:
        return "—"

    return value


def normalize_description(description):

    description = description.lower().strip()

    # Normalize whitespace.
    description = re.sub(r"\s+", " ", description)

    # Normalize slash spacing.
    description = description.replace("/ ", "/")
    description = description.replace(" /", "/")

    return description


def normalize_note(note):

    if note is None:
        return None

    return str(note).strip().upper()


# --------------------------------------------------
# EXTRACT RECONSTRUCTED VALUES
# --------------------------------------------------

def get_extracted_values(row):

    extracted_values = []

    for column_number in sorted(row["columns"].keys()):

        values = row["columns"][column_number]

        if len(values) == 1:

            extracted_values.append(
                normalize_value(values[0]["text"])
            )

        elif len(values) == 0:

            extracted_values.append(None)

        else:

            # Multiple values in one column require review.
            extracted_values.append(
                [
                    normalize_value(value["text"])
                    for value in values
                ]
            )

    return extracted_values


def get_extracted_note(row):

    notes = row.get("note", [])

    # Always return a list, even when no note is detected.
    return [
        normalize_note(note.get("text"))
        for note in notes
    ]


# --------------------------------------------------
# COMPARE ONE ROW
# --------------------------------------------------

def compare_row(extracted_row, expected_row, row_number):

    issues = []

    # 1. Compare descriptions.
    extracted_description = normalize_description(
        extracted_row["description"]
    )

    expected_description = normalize_description(
        expected_row["description"]
    )

    description_match = (
        extracted_description == expected_description
    )

    if not description_match:

        issues.append("Description mismatch")

    # 2. Compare note references.
    extracted_note = get_extracted_note(extracted_row)

    expected_note = normalize_note(
        expected_row["note"]
    )

    # Exact comparison: both the content and number of notes
    # must match the expected reference.
    note_match = (
        extracted_note == [expected_note]
        if expected_note is not None
        else extracted_note == []
    )

    if not note_match:

        issues.append(
            f"Note mismatch: expected {expected_note}, "
            f"found {extracted_note}"
        )

    # 3. Compare financial values.
    extracted_values = get_extracted_values(extracted_row)

    expected_values = [
        normalize_value(value)
        for value in expected_row["values"]
    ]

    value_results = []

    for index, expected_value in enumerate(expected_values):

        actual_value = (
            extracted_values[index]
            if index < len(extracted_values)
            else None
        )

        match = actual_value == expected_value

        value_results.append({

            "column": index + 1,

            "expected": expected_value,

            "actual": actual_value,

            "match": match

        })

        if not match:

            issues.append(
                f"Column {index + 1} mismatch: "
                f"expected {expected_value}, "
                f"found {actual_value}"
            )

    return {

        "row_number": row_number,

        "description": expected_row["description"],

        "description_match": description_match,

        "note_match": note_match,

        "expected_note": expected_note,

        "extracted_note": extracted_note,

        "value_results": value_results,

        "issues": issues,

        "status": "MATCHED" if not issues else "MISMATCH"

    }


# --------------------------------------------------
# COMPARE COMPLETE TABLE
# --------------------------------------------------

def compare_table(logical_rows):

    results = []

    expected_count = len(GROUND_TRUTH)
    extracted_count = len(logical_rows)

    common_count = min(
        expected_count,
        extracted_count
    )

    for index in range(common_count):

        result = compare_row(
            logical_rows[index],
            GROUND_TRUTH[index],
            index + 1
        )

        results.append(result)

    # Report missing rows.
    for index in range(common_count, expected_count):

        results.append({

            "row_number": index + 1,

            "description": GROUND_TRUTH[index]["description"],

            "status": "MISSING_ROW",

            "issues": ["Expected row was not extracted"]

        })

    # Report extra rows.
    for index in range(common_count, extracted_count):

        results.append({

            "row_number": index + 1,

            "description": logical_rows[index]["description"],

            "status": "EXTRA_ROW",

            "issues": ["Unexpected extra row detected"]

        })

    return results


# --------------------------------------------------
# DISPLAY COMPARISON RESULTS
# --------------------------------------------------

def display_comparison_results(results):

    total_values = 0
    correct_values = 0

    total_descriptions = 0
    correct_descriptions = 0

    total_expected_notes = 0
    correct_notes = 0

    matched_rows = 0
    mismatched_rows = 0

    print("\nGROUND-TRUTH COMPARISON")
    print("=" * 90)

    for result in results:

        print(
            f"\nRow {result['row_number']}: "
            f"{result['description']}"
        )

        print(f"Status: {result['status']}")

        if "value_results" not in result:

            mismatched_rows += 1

            for issue in result["issues"]:
                print(f"  - {issue}")

            continue

        if result["status"] == "MATCHED":
            matched_rows += 1
        else:
            mismatched_rows += 1

        # Description comparison.
        total_descriptions += 1

        if result["description_match"]:
            correct_descriptions += 1

        print(
            f"Description match: "
            f"{result['description_match']}"
        )

        # Note comparison.
        expected_note = result["expected_note"]

        if expected_note is not None:

            total_expected_notes += 1

            if result["note_match"]:
                correct_notes += 1

        print(
            f"Expected note: {expected_note}"
        )

        print(
            f"Extracted note: {result['extracted_note']}"
        )

        print(
            f"Note match: {result['note_match']}"
        )

        # Financial value comparison.
        for value in result["value_results"]:

            total_values += 1

            if value["match"]:
                correct_values += 1

            print(
                f"  Column {value['column']}: "
                f"Expected={value['expected']} | "
                f"Actual={value['actual']} | "
                f"Match={value['match']}"
            )

        # Display issues.
        for issue in result["issues"]:
            print(f"  - {issue}")

    # --------------------------------------------------
    # ACCURACY SUMMARY
    # --------------------------------------------------

    financial_accuracy = (
        correct_values / total_values * 100
        if total_values
        else 0
    )

    description_accuracy = (
        correct_descriptions / total_descriptions * 100
        if total_descriptions
        else 0
    )

    note_accuracy = (
        correct_notes / total_expected_notes * 100
        if total_expected_notes
        else 0
    )

    print("\n" + "=" * 90)

    print("COMPARISON SUMMARY")

    print(f"Matched rows: {matched_rows}")
    print(f"Mismatched rows: {mismatched_rows}")

    print("\nFINANCIAL VALUE ACCURACY")

    print(f"Correct values: {correct_values}")
    print(f"Total values compared: {total_values}")
    print(f"Accuracy: {financial_accuracy:.2f}%")

    print("\nDESCRIPTION ACCURACY")

    print(f"Correct descriptions: {correct_descriptions}")
    print(f"Total descriptions: {total_descriptions}")
    print(f"Accuracy: {description_accuracy:.2f}%")

    print("\nNOTE REFERENCE ACCURACY")

    print(f"Correct references: {correct_notes}")
    print(f"Expected references: {total_expected_notes}")
    print(f"Accuracy: {note_accuracy:.2f}%")

    print("=" * 90)
