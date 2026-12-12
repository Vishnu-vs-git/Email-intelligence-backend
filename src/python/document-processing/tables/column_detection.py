
import re
import pytesseract
from pytesseract import Output
from PIL import Image


# --------------------------------------------------
# TESSERACT CONFIGURATION
# --------------------------------------------------

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# --------------------------------------------------
# FILE CONFIGURATION
# --------------------------------------------------

IMAGE_PATH = "pdf_inspection_output/page_143_300dpi.png"


# --------------------------------------------------
# FINANCIAL COLUMN CONFIGURATION
# --------------------------------------------------

# Midpoints between the four estimated financial column centres.
BOUNDARIES = [1435, 1725, 2015]

# Exclude description and note-number areas.
MIN_X = 1100
MAX_X = 2350

# Ignore text above the financial table.
MIN_Y = 700


# --------------------------------------------------
# CHECK WHETHER OCR TEXT IS A NUMBER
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
# CHECK WHETHER OCR TEXT IS A DASH SYMBOL
# --------------------------------------------------

def is_dash(text: str) -> bool:
    """Check whether OCR text represents a possible financial dash."""

    return text in {"—", "–", "-", "_", "="}


# --------------------------------------------------
# DETECT FINANCIAL COLUMN
# --------------------------------------------------

def detect_column(center_x: float) -> int:
    """Assign a value to one of the four financial columns."""

    if center_x < BOUNDARIES[0]:
        return 1

    elif center_x < BOUNDARIES[1]:
        return 2

    elif center_x < BOUNDARIES[2]:
        return 3

    else:
        return 4


# --------------------------------------------------
# EXTRACT AND CLASSIFY FINANCIAL VALUES
# --------------------------------------------------

def detect_financial_columns(image_path: str):

    image = Image.open(image_path)

    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config="--oem 3 --psm 11",
        output_type=Output.DICT
    )

    results = []

    for i, text in enumerate(data["text"]):

        text = text.strip()

        # Accept either financial numbers or possible dash symbols.
        if not text or not (is_number(text) or is_dash(text)):
            continue

        confidence = float(data["conf"][i])

        # Ignore invalid confidence values.
        if confidence < 0:
            continue

        # Get word coordinates.
        x = data["left"][i]
        y = data["top"][i]
        width = data["width"][i]
        height = data["height"][i]

        # Calculate the centre coordinates.
        center_x = x + width / 2
        center_y = y + height / 2

        # Ignore text above the financial table.
        if center_y < MIN_Y:
            continue

        # Ignore text outside the financial columns.
        if not MIN_X <= center_x <= MAX_X:
            continue

        # Identify the financial column.
        column = detect_column(center_x)

        # Classify the detected value.
        value_type = "NUMBER" if is_number(text) else "POSSIBLE_DASH"

        # Store extracted information.
        results.append({
            "text": text,
            "type": value_type,
            "column": column,
            "x": round(center_x),
            "y": round(center_y),
            "confidence": round(confidence, 1)
        })

    # Sort values by vertical position and then horizontal position.
    results.sort(
        key=lambda item: (item["y"], item["x"])
    )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\nFINANCIAL COLUMN DETECTION")
    print("=" * 90)

    if not results:
        print("No financial values detected.")
        return

    for item in results:

        print(
            f"Y={item['y']:4} | "
            f"Column {item['column']} | "
            f"Type: {item['type']:13} | "
            f"Value: {item['text']:>10} | "
            f"X={item['x']:4} | "
            f"Confidence={item['confidence']}"
        )


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    detect_financial_columns(IMAGE_PATH)
