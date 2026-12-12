
import re
import pytesseract
from pytesseract import Output
from PIL import Image

from dash_detection import detect_dashes

from table_validation import (
    validate_table,
    display_validation_results
)

from collections import Counter
# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

IMAGE_PATH = "pdf_inspection_output/page_143_300dpi.png"

# Financial column boundaries.
BOUNDARIES = [1435, 1725, 2015]

# Financial table region.
MIN_Y = 700
MAX_Y = 2600

# Financial values region.
MIN_X = 1100
MAX_X = 2350

# Numeric note-reference column.
# Based on observed coordinates on page 143.
NOTE_MIN_X = 950
NOTE_MAX_X = 1050

# Maximum vertical distance for grouping visual rows.
ROW_TOLERANCE = 18


# --------------------------------------------------
# NUMBER DETECTION
# --------------------------------------------------

def is_number(text: str) -> bool:
    """Check whether OCR text looks like a financial number."""

    return bool(
        re.fullmatch(
            r"\(?-?\d[\d,]*(?:\.\d+)?\)?",
            text
        )
    )


# --------------------------------------------------
# POSSIBLE DASH DETECTION
# --------------------------------------------------

def is_possible_dash(text: str) -> bool:
    """Identify symbols that OCR may have mistaken for dashes."""

    return text in {"—", "–", "-", "_", "="}


# --------------------------------------------------
# COLUMN DETECTION
# --------------------------------------------------

def detect_column(center_x: float, boundaries=None) -> int:
    active_boundaries = BOUNDARIES if boundaries is None else boundaries
    for index, boundary in enumerate(active_boundaries, start=1):
        if center_x < boundary:
            return index
    return len(active_boundaries) + 1


# --------------------------------------------------
# OCR WORD EXTRACTION
# --------------------------------------------------

def extract_words(
    image_path: str,
    ocr_tokens=None,
    *,
    min_y: int | None = None,
    max_y: int | None = None,
    min_x: int | None = None,
    max_x: int | None = None,
    column_boundaries=None,
):
    """Extract and classify OCR words, reusing precomputed tokens when provided."""
    active_min_y = MIN_Y if min_y is None else min_y
    active_max_y = MAX_Y if max_y is None else max_y
    active_min_x = MIN_X if min_x is None else min_x
    active_max_x = MAX_X if max_x is None else max_x
    active_boundaries = BOUNDARIES if column_boundaries is None else list(column_boundaries)

    if ocr_tokens is None:
        image = Image.open(image_path)

        data = pytesseract.image_to_data(
            image,
            lang="eng",
            config="--oem 3 --psm 11",
            output_type=Output.DICT
        )

        raw_entries = (
            (
                str(text).strip(),
                float(data["conf"][i]),
                data["left"][i],
                data["top"][i],
                data["width"][i],
                data["height"][i],
            )
            for i, text in enumerate(data["text"])
        )
    else:
        raw_entries = (
            (
                str(token.text).strip(),
                float(token.confidence),
                token.left,
                token.top,
                token.width,
                token.height,
            )
            for token in ocr_tokens
        )

    words = []

    for text, confidence, x, y, width, height in raw_entries:

        if not text:
            continue

        if confidence < 0:
            continue

        center_x = x + width / 2
        center_y = y + height / 2

        # Keep only words inside the financial table region.
        if not active_min_y <= center_y <= active_max_y:
            continue

        # Identify possible dash misrecognitions.
        possible_dash = is_possible_dash(text)

        # Ignore possible dash symbols inside financial columns.
        # OpenCV will detect the actual horizontal marks.
        if (
            possible_dash
            and active_min_x <= center_x <= active_max_x
        ):
            continue

        word = {
            "text": text,
            "x": round(center_x),
            "y": round(center_y),
            "confidence": round(confidence, 1),
            "is_number": is_number(text),
            "source": "tesseract",
            "column": None
        }

        # Assign financial columns only to numeric words.
        if (
            word["is_number"]
            and active_min_x <= center_x <= active_max_x
        ):
            word["column"] = detect_column(center_x, boundaries=active_boundaries)

        words.append(word)

    return words

#---------------------------------------


# --------------------------------------------------
# SUPPLEMENTAL NUMERIC NOTE DETECTION
# --------------------------------------------------

def detect_numeric_notes(image_path, logical_rows):
    """
    Recover missing numeric note references using
    multiple Tesseract page segmentation modes.

    This is currently configured for the four
    known missing references on page 143.
    """

    print("\nDetecting missing numeric note references...")

    image = Image.open(image_path).convert("L")

    # Rows that need supplemental note detection.
    target_descriptions = {
        "Staff costs",
        "Operating costs",
        "Finance income",
        "Finance expense"
    }

    # Note-reference crop boundaries.
    X1 = 930
    X2 = 1030

    # OCR configurations tested experimentally.
    PSM_MODES = [6, 7, 8, 10, 13]

    for row in logical_rows:

        description = row["description"].strip()

        # Process only the four identified rows.
        if description not in target_descriptions:
            continue

        # Do not overwrite an existing note.
        if row.get("note"):
            continue

        center_y = row["y"]

        # Crop around the note-reference location.
        crop = image.crop((
            X1,
            max(0, center_y - 25),
            X2,
            min(image.height, center_y + 25)
        ))

        # Enlarge the crop for better OCR recognition.
        crop = crop.resize(
            (crop.width * 5, crop.height * 5)
        )

        detected_values = []

        print(f"\nRow: {description}")

        # Run OCR using different PSM modes.
        for psm in PSM_MODES:

            text = pytesseract.image_to_string(
                crop,
                lang="eng",
                config=(
                    f"--oem 3 --psm {psm} "
                    "-c tessedit_char_whitelist=0123456789"
                )
            ).strip()

            # Accept only a complete numeric token.
            if re.fullmatch(r"\d+", text):

                detected_values.append(text)

                print(
                    f"  PSM {psm}: Detected {text}"
                )

            else:

                print(
                    f"  PSM {psm}: No valid reference"
                )

        # Find the most frequently detected value.
        if not detected_values:

            print("  No note reference recovered.")
            continue

        counts = Counter(detected_values)

        most_common = counts.most_common()

        best_value, best_count = most_common[0]

        second_count = (
            most_common[1][1]
            if len(most_common) > 1
            else 0
        )

        # Require at least two detections and a clear winner.
        if best_count < 2 or best_count == second_count:

            print(
                "  Ambiguous OCR result. "
                f"Votes: {dict(counts)}"
            )

            continue

        # Add the recovered note to the logical row.
        row["note"].append({

            "text": best_value,

            "x": (X1 + X2) // 2,

            "y": center_y,

            "confidence": None,

            "source": "tesseract_supplemental"

        })

        print(
            f"  Recovered note reference: {best_value} "
            f"({best_count} votes)"
        )

    return logical_rows

# --------------------------------------------------
# ADD OPENCV-DETECTED DASHES
# --------------------------------------------------

def add_detected_dashes(
    words,
    image_path: str,
    *,
    row_ys=None,
    column_boundaries=None,
    min_x: int | None = None,
    max_x: int | None = None,
    min_dash_width: int = 4,
    suppress_output: bool = False,
):
    """
    Detect missing dash placeholders using OpenCV
    and add them to the OCR word list.
    """

    if not suppress_output:
        print("\nDetecting dash placeholders using OpenCV...")

    detected_dashes = detect_dashes(
        image_path,
        row_ys=row_ys,
        column_boundaries=column_boundaries,
        min_x=min_x,
        max_x=max_x,
        min_dash_width=min_dash_width,
        suppress_output=suppress_output,
    )

    for dash in detected_dashes:
        if any(
            word.get("column") == dash["column"]
            and abs(word["y"] - dash["y"]) <= 18
            for word in words
        ):
            continue

        # Add OpenCV-detected dash as a synthetic word.
        words.append({
            "text": "—",
            "x": dash["x"],
            "y": dash["y"],
            "confidence": None,
            "is_number": False,
            "column": dash["column"],
            "source": "opencv",
            "is_dash": True
        })

    if not suppress_output:
        print(
            f"OpenCV dash candidates added: "
            f"{len(detected_dashes)}"
        )

    return words


# --------------------------------------------------
# GROUP WORDS INTO VISUAL ROWS
# --------------------------------------------------

def group_visual_rows(words):

    sorted_words = sorted(
        words,
        key=lambda word: (word["y"], word["x"])
    )

    rows = []

    for word in sorted_words:

        if not rows:
            rows.append({
                "center_y": word["y"],
                "words": [word]
            })
            continue

        current_row = rows[-1]

        distance = abs(
            word["y"] - current_row["center_y"]
        )

        if distance <= ROW_TOLERANCE:

            current_row["words"].append(word)

            # Update row centre using average Y-coordinate.
            current_row["center_y"] = round(
                sum(
                    item["y"]
                    for item in current_row["words"]
                ) / len(current_row["words"])
            )

        else:

            rows.append({
                "center_y": word["y"],
                "words": [word]
            })

    return rows


# --------------------------------------------------
# RECONSTRUCT EACH VISUAL ROW
# --------------------------------------------------


def _order_description_words(description_items, line_tolerance: int = 12) -> str:
    """Group description words into visual lines (Y) and sort left-to-right (X) per line."""
    if not description_items:
        return ""
    lines = []
    for word in sorted(description_items, key=lambda item: (item["y"], item["x"])):
        if not lines:
            lines.append([word])
            continue
        line_y = sum(item["y"] for item in lines[-1]) / len(lines[-1])
        if abs(word["y"] - line_y) <= line_tolerance:
            lines[-1].append(word)
        else:
            lines.append([word])

    lines.sort(key=lambda line: sum(item["y"] for item in line) / len(line))
    ordered_words = []
    for line in lines:
        line.sort(key=lambda item: item["x"])
        ordered_words.extend(item["text"] for item in line)
    return " ".join(ordered_words)


def reconstruct_row(
    row,
    *,
    num_columns: int = 4,
    note_min_x: int | None = NOTE_MIN_X,
    note_max_x: int | None = NOTE_MAX_X,
    financial_min_x: int = MIN_X,
    financial_max_x: int = MAX_X,
):

    words = sorted(
        row["words"],
        key=lambda word: (word["y"], word["x"])
    )

    description_items = []
    note_values = []

    columns = {
        col: []
        for col in range(1, num_columns + 1)
    }

    unassigned_numbers = []
    has_note_column = note_min_x is not None and note_max_x is not None
    description_max_x = note_min_x if has_note_column else financial_min_x

    for word in words:

        # 1. Financial column values.
        if word["column"] is not None:

            columns[word["column"]].append({
                "text": word["text"],
                "confidence": word["confidence"],
                "x": word["x"],
                "source": word.get("source", "tesseract")
            })

        # 2. Any token located inside the active note column band or matched to a detected note token.
        elif (
            word.get("is_note")
            or (
                has_note_column
                and note_min_x <= word["x"] <= note_max_x
            )
        ):

            stripped = word["text"].strip()
            normalized_note = "SoCTE" if stripped.upper() == "SOCTE" else stripped
            note_values.append({
                "text": normalized_note,
                "x": word["x"],
                "y": word["y"],
                "confidence": word["confidence"],
                "source": word.get("source", "tesseract")
            })

        # 3. SoCTE text note reference fallback.
        elif word["text"].strip().upper() == "SOCTE":

            note_values.append({
                "text": "SoCTE",
                "x": word["x"],
                "y": word["y"],
                "confidence": word["confidence"],
                "source": word.get("source", "tesseract")
            })

        # 4. Numbers left of the note/financial boundary belong to the row description
        # (e.g., dates like "Balance at 1 April 2023" or ranges like "Between 1 and 5 years").
        elif word["is_number"] and word["x"] < description_max_x:

            description_items.append(word)

        # 5. Other unassigned numbers or malformed tokens inside the financial region.
        elif word["is_number"] or (financial_min_x <= word["x"] <= financial_max_x):

            unassigned_numbers.append({
                "text": word["text"],
                "x": word["x"],
                "y": word["y"],
                "confidence": word["confidence"],
                "source": word.get("source", "tesseract"),
                "reason": (
                    "unassigned_number"
                    if word["is_number"]
                    else "non_numeric_in_financial_region"
                ),
            })

        # 6. Description words.
        else:

            description_items.append(word)

    return {
        "y": row["center_y"],
        "description": _order_description_words(description_items),
        "note": note_values,
        "columns": columns,
        "unassigned_numbers": unassigned_numbers
    }

# --------------------------------------------------
# MERGE VISUAL ROWS INTO LOGICAL ROWS
# --------------------------------------------------

def merge_logical_rows(
    visual_rows,
    max_distance=None,
    *,
    num_columns: int = 4,
    note_min_x: int | None = NOTE_MIN_X,
    note_max_x: int | None = NOTE_MAX_X,
    financial_min_x: int = MIN_X,
    financial_max_x: int = MAX_X,
):
    """
    Merge description-only visual rows with their nearest
    financial anchor row.

    A description is assigned to only one financial row.
    Ambiguous matches are preserved for manual review.
    """

    reconstructed = [
        reconstruct_row(
            row,
            num_columns=num_columns,
            note_min_x=note_min_x,
            note_max_x=note_max_x,
            financial_min_x=financial_min_x,
            financial_max_x=financial_max_x,
        )
        for row in visual_rows
    ]

    # Identify rows containing financial values.
    anchors = []

    for index, row in enumerate(reconstructed):

        has_values = any(
            row["columns"][column]
            for column in range(1, num_columns + 1)
        )

        if has_values:

            anchors.append({
                "index": index,
                "row": row,
                "description_parts": [],
                "ambiguous_descriptions": []
            })

            # Preserve description detected on the same row.
            if row["description"]:
                anchors[-1]["description_parts"].append(
                    (row["y"], row["description"])
                )

    if max_distance is None:
        anchor_ys = sorted(anchor["row"]["y"] for anchor in anchors)
        gaps = [b - a for a, b in zip(anchor_ys, anchor_ys[1:]) if b > a]
        if gaps:
            effective_max_distance = max(24.0, min(50.0, min(gaps) * 0.85))
        else:
            effective_max_distance = 38.0
    else:
        effective_max_distance = max_distance

    # Match description-only rows to their nearest anchor.
    for index, row in enumerate(reconstructed):

        if not row["description"]:
            continue

        # Skip rows that already contain financial values.
        has_values = any(
            row["columns"][column]
            for column in range(1, num_columns + 1)
        )

        if has_values:
            continue

        candidates = []

        for anchor in anchors:

            distance = abs(
                row["y"] - anchor["row"]["y"]
            )

            if distance <= effective_max_distance:
                candidates.append({
                    "anchor": anchor,
                    "distance": distance
                })

        # No nearby financial row.
        if not candidates:
            continue

        # Find nearest financial anchor.
        candidates.sort(
            key=lambda item: item["distance"]
        )

        nearest_distance = candidates[0]["distance"]

        nearest_candidates = [
            candidate
            for candidate in candidates
            if candidate["distance"] == nearest_distance
        ]

        # Do not guess if two anchors are equally close.
        if len(nearest_candidates) > 1:

            for candidate in nearest_candidates:
                candidate["anchor"]["ambiguous_descriptions"].append(
                    row["description"]
                )

            continue

        nearest_anchor = nearest_candidates[0]["anchor"]

        nearest_anchor["description_parts"].append(
            (row["y"], row["description"])
        )

    # Build final logical rows.
    logical_rows = []

    for anchor in anchors:

        ordered_parts = [
            text for _, text in sorted(anchor["description_parts"], key=lambda item: item[0])
        ]
        description = " ".join(ordered_parts)

        logical_rows.append({
            "y": anchor["row"]["y"],
            "description": description,
            "note": anchor["row"]["note"],
            "columns": anchor["row"]["columns"],
            "unassigned_numbers": anchor["row"]["unassigned_numbers"],
            "ambiguous_descriptions": anchor[
                "ambiguous_descriptions"
            ]
        })

    return logical_rows


# --------------------------------------------------
# DISPLAY RECONSTRUCTED TABLE
# --------------------------------------------------

def display_results(logical_rows):

    print("\nLOGICAL TABLE RECONSTRUCTION RESULTS")
    print("=" * 100)

    for index, row in enumerate(logical_rows, start=1):

        print(f"\nLogical Row {index} | Y={row['y']}")

        print(
            f"Description: "
            f"{row['description'] or '[No description detected]'}"
        )

        # Display numeric note references.
        if row["note"]:

            formatted_notes = ", ".join(
                item["text"]
                for item in row["note"]
            )

            print(f"Note reference: {formatted_notes}")

        else:

            print("Note reference: [None detected]")

        # Display financial columns.
        for column_number, values in row["columns"].items():

            formatted_values = ", ".join(
                (
                    f"{value['text']} (source: OpenCV)"
                    if value.get("source") == "opencv"
                    else (
                        f"{value['text']} "
                        f"(confidence: {value['confidence']})"
                    )
                )
                for value in values
            )

            print(
                f"Column {column_number}: "
                f"{formatted_values or '[Blank]'}"
            )

        # Display other unassigned numbers.
        if row["unassigned_numbers"]:

            formatted_numbers = ", ".join(
                (
                    f"{item['text']} "
                    f"(X={item['x']}, Y={item['y']}, "
                    f"confidence={item['confidence']})"
                )
                for item in row["unassigned_numbers"]
            )

            print(
                "Unassigned numbers:",
                formatted_numbers
            )

        if row["ambiguous_descriptions"]:

            print(
                "REVIEW REQUIRED:",
                ", ".join(row["ambiguous_descriptions"])
            )


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("Extracting OCR words...")

    words = extract_words(IMAGE_PATH)

    print(f"Total OCR words detected: {len(words)}")

    # Add missing dash placeholders using OpenCV.
    words = add_detected_dashes(words, IMAGE_PATH)

    print(f"Total words and symbols: {len(words)}")

    print("\nGrouping visual rows...")

    visual_rows = group_visual_rows(words)

    print(f"Total visual rows detected: {len(visual_rows)}")

    print("\nReconstructing logical rows...")

    logical_rows = merge_logical_rows(visual_rows)

    print(f"Total logical rows detected: {len(logical_rows)}")

    # Recover missing numeric note references.
    logical_rows = detect_numeric_notes(
        IMAGE_PATH,
        logical_rows
    )

    # Display reconstructed table.
    display_results(logical_rows)

    # Validate reconstructed table.
    print("\nValidating reconstructed table...")

    validation_results = validate_table(logical_rows)

    display_validation_results(validation_results)

    # Compare against ground truth.
    print("\nComparing reconstructed table with ground truth...")

    from table_comparison import compare_table, display_comparison_results

    comparison_results = compare_table(logical_rows)

    display_comparison_results(comparison_results)


if __name__ == "__main__":
    main()
