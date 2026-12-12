
import re
from difflib import SequenceMatcher

from ground_truth import GROUND_TRUTH
from table_reconstruction import (
    extract_words,
    group_visual_rows,
    merge_logical_rows,
)

IMAGE_PATH = "pdf_inspection_output/page_143_300dpi.png"


def normalize_value(value):
    """Normalize formatting without changing financial meaning."""

    if value is None:
        return ""

    value = str(value).strip()
    value = value.replace(",", "")
    value = value.replace("−", "-")
    value = value.replace("—", "-")
    value = value.replace("–", "-")
    value = re.sub(r"\s+", "", value)

    return value


def normalize_description(description):
    """Normalize spacing and case for description comparison."""

    description = description.lower().strip()
    description = re.sub(r"\s+", " ", description)
    description = re.sub(r"\s*/\s*", "/", description)

    return description


def calculate_cer(reference, extracted):
    """Calculate Character Error Rate."""

    reference = str(reference)
    extracted = str(extracted)

    if not reference:
        return 0.0 if not extracted else 1.0

    matcher = SequenceMatcher(
        None,
        reference,
        extracted
    )

    matching_characters = sum(
        block.size for block in matcher.get_matching_blocks()
    )

    errors = len(reference) - matching_characters

    return errors / len(reference)


def compare_tables(reference_rows, extracted_rows):

    total_cells = 0
    matching_cells = 0
    total_cer = 0.0

    print("\nGROUND-TRUTH COMPARISON")
    print("=" * 100)

    if len(reference_rows) != len(extracted_rows):
        print(
            f"WARNING: Reference has {len(reference_rows)} rows, "
            f"but OCR produced {len(extracted_rows)} rows."
        )

    for index, reference_row in enumerate(reference_rows):

        print(f"\nRow {index + 1}: {reference_row['description']}")

        if index >= len(extracted_rows):
            print("  OCR row missing.")
            continue

        extracted_row = extracted_rows[index]

        # Compare descriptions.
        reference_description = normalize_description(
            reference_row["description"]
        )

        extracted_description = normalize_description(
            extracted_row["description"]
        )

        description_match = (
            reference_description == extracted_description
        )

        print(
            f"  Description match: "
            f"{'YES' if description_match else 'NO'}"
        )

        if not description_match:
            print(f"  OCR description: {extracted_row['description']}")

        # Compare four financial columns.
        for column_number in range(1, 5):

            reference_value = reference_row["values"][
                column_number - 1
            ]

            extracted_values = extracted_row["columns"][
                column_number
            ]

            # Multiple OCR detections in one cell are ambiguous.
            if len(extracted_values) == 1:
                extracted_value = extracted_values[0]["text"]
            elif len(extracted_values) == 0:
                extracted_value = ""
            else:
                extracted_value = "MULTIPLE_VALUES"

            normalized_reference = normalize_value(reference_value)
            normalized_extracted = normalize_value(extracted_value)

            is_match = (
                normalized_reference == normalized_extracted
            )

            total_cells += 1

            if is_match:
                matching_cells += 1

            cer = calculate_cer(
                normalized_reference,
                normalized_extracted
            )

            total_cer += cer

            print(
                f"  Column {column_number}: "
                f"Reference={reference_value} | "
                f"OCR={extracted_value or '[MISSING]'} | "
                f"{'MATCH' if is_match else 'MISMATCH'}"
            )

    accuracy = (
        matching_cells / total_cells * 100
        if total_cells else 0
    )

    average_cer = (
        total_cer / total_cells
        if total_cells else 0
    )

    print("\n" + "=" * 100)
    print("ACCURACY SUMMARY")
    print(f"Total financial cells: {total_cells}")
    print(f"Exact matches: {matching_cells}")
    print(f"Mismatches: {total_cells - matching_cells}")
    print(f"Exact cell accuracy: {accuracy:.2f}%")
    print(f"Average cell CER: {average_cer:.4f}")


def main():

    print("Extracting OCR words...")

    words = extract_words(IMAGE_PATH)

    print("Grouping visual rows...")

    visual_rows = group_visual_rows(words)

    print("Reconstructing logical rows...")

    logical_rows = merge_logical_rows(visual_rows)

    compare_tables(
        GROUND_TRUTH,
        logical_rows
    )


if __name__ == "__main__":
    main()
