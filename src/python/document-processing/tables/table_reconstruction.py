
import re
import pytesseract
from pytesseract import Output
from PIL import Image

from dash_detection import detect_dashes

from table_validation import (
    validate_table,
    display_validation_results
)
from table_comparison import (
    compare_table,
    display_comparison_results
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

def detect_column(center_x: float) -> int:

    if center_x < BOUNDARIES[0]:
        return 1

    elif center_x < BOUNDARIES[1]:
        return 2

    elif center_x < BOUNDARIES[2]:
        return 3

    return 4


# --------------------------------------------------
# OCR WORD EXTRACTION
# --------------------------------------------------

def extract_words(image_path: str):

    image = Image.open(image_path)

    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config="--oem 3 --psm 11",
        output_type=Output.DICT
    )

    words = []

    for i, text in enumerate(data["text"]):

        text = text.strip()

        if not text:
            continue

        confidence = float(data["conf"][i])

        if confidence < 0:
            continue

        x = data["left"][i]
        y = data["top"][i]
        width = data["width"][i]
        height = data["height"][i]

        center_x = x + width / 2
        center_y = y + height / 2

        # Keep only words inside the financial table region.
        if not MIN_Y <= center_y <= MAX_Y:
            continue

        # Identify possible dash misrecognitions.
        possible_dash = is_possible_dash(text)

        # Ignore possible dash symbols inside financial columns.
        # OpenCV will detect the actual horizontal marks.
        if (
            possible_dash
            and MIN_X <= center_x <= MAX_X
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
            and MIN_X <= center_x <= MAX_X
        ):
            word["column"] = detect_column(center_x)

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

def add_detected_dashes(words, image_path: str):
    """
    Detect missing dash placeholders using OpenCV
    and add them to the OCR word list.
    """

    print("\nDetecting dash placeholders using OpenCV...")

    detected_dashes = detect_dashes(image_path)

    for dash in detected_dashes:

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


def reconstruct_row(row):

    words = sorted(
        row["words"],
        key=lambda word: word["x"]
    )

    description_words = []
    note_values = []

    columns = {
        1: [],
        2: [],
        3: [],
        4: []
    }

    unassigned_numbers = []

    for word in words:

        # 1. Financial column values.
        if word["column"] is not None:

            columns[word["column"]].append({
                "text": word["text"],
                "confidence": word["confidence"],
                "x": word["x"],
                "source": word.get("source", "tesseract")
            })

        # 2. Numeric note references.
        elif (
            word["is_number"]
            and NOTE_MIN_X <= word["x"] <= NOTE_MAX_X
        ):

            note_values.append({
                "text": word["text"],
                "x": word["x"],
                "y": word["y"],
                "confidence": word["confidence"],
                "source": word.get("source", "tesseract")
            })

        # 3. SoCTE text note reference.
        elif word["text"].strip().upper() == "SOCTE":

            note_values.append({
                "text": "SoCTE",
                "x": word["x"],
                "y": word["y"],
                "confidence": word["confidence"],
                "source": word.get("source", "tesseract")
            })

        # 4. Other unassigned numbers.
        elif word["is_number"]:

            unassigned_numbers.append({
                "text": word["text"],
                "x": word["x"],
                "y": word["y"],
                "confidence": word["confidence"]
            })

        # 5. Description words.
        else:

            description_words.append(word["text"])

    return {
        "y": row["center_y"],
        "description": " ".join(description_words),
        "note": note_values,
        "columns": columns,
        "unassigned_numbers": unassigned_numbers
    }

# --------------------------------------------------
# MERGE VISUAL ROWS INTO LOGICAL ROWS
# --------------------------------------------------

def merge_logical_rows(visual_rows, max_distance=70):
    """
    Merge description-only visual rows with their nearest
    financial anchor row.

    A description is assigned to only one financial row.
    Ambiguous matches are preserved for manual review.
    """

    reconstructed = [
        reconstruct_row(row)
        for row in visual_rows
    ]

    # Identify rows containing financial values.
    anchors = []

    for index, row in enumerate(reconstructed):

        has_values = any(
            row["columns"][column]
            for column in range(1, 5)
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
                    row["description"]
                )

    # Match description-only rows to their nearest anchor.
    for index, row in enumerate(reconstructed):

        if not row["description"]:
            continue

        # Skip rows that already contain financial values.
        has_values = any(
            row["columns"][column]
            for column in range(1, 5)
        )

        if has_values:
            continue

        candidates = []

        for anchor in anchors:

            distance = abs(
                row["y"] - anchor["row"]["y"]
            )

            if distance <= max_distance:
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
            row["description"]
        )

    # Build final logical rows.
    logical_rows = []

    for anchor in anchors:

        description = " ".join(
            anchor["description_parts"]
        )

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

    comparison_results = compare_table(logical_rows)

    display_comparison_results(comparison_results)


if __name__ == "__main__":
    main()
