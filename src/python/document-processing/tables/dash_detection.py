
import cv2
from pathlib import Path


# --------------------------------------------------
# FILE CONFIGURATION
# --------------------------------------------------

IMAGE_PATH = "pdf_inspection_output/page_143_300dpi.png"


# --------------------------------------------------
# FINANCIAL TABLE CONFIGURATION
# --------------------------------------------------

# Financial column boundaries.
BOUNDARIES = [1435, 1725, 2015]

MIN_X = 1100
MAX_X = 2350

# Expected row positions from our OCR analysis.
TARGET_ROWS = {
    "Taxation": 1688,
    "Actuarial gain/loss": 2252
}

# Search area above and below each row centre.
ROW_TOLERANCE = 15


# --------------------------------------------------
# DASH DETECTION CONFIGURATION
# --------------------------------------------------

MIN_WIDTH = 4
MAX_WIDTH = 40

MIN_HEIGHT = 1
MAX_HEIGHT = 7

MIN_ASPECT_RATIO = 2.0

# Threshold for identifying dark pixels.
THRESHOLD_VALUE = 160


# --------------------------------------------------
# DETECT FINANCIAL COLUMN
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
# DETECT HORIZONTAL MARKS
# --------------------------------------------------

def detect_horizontal_marks(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Convert dark pixels to white foreground pixels.
    _, binary = cv2.threshold(
        gray,
        THRESHOLD_VALUE,
        255,
        cv2.THRESH_BINARY_INV
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detected_marks = []

    for contour in contours:

        x, y, width, height = cv2.boundingRect(contour)

        # Filter small horizontal components.
        if not MIN_WIDTH <= width <= MAX_WIDTH:
            continue

        if not MIN_HEIGHT <= height <= MAX_HEIGHT:
            continue

        aspect_ratio = width / height

        if aspect_ratio < MIN_ASPECT_RATIO:
            continue

        center_x = x + width / 2
        center_y = y + height / 2

        detected_marks.append({
            "x": round(center_x),
            "y": round(center_y),
            "width": width,
            "height": height,
            "aspect_ratio": round(aspect_ratio, 2)
        })

    return detected_marks


# --------------------------------------------------
# SEARCH FOR DASHES IN TARGET ROWS
# --------------------------------------------------

def detect_dashes(image_path: str):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    image_height, image_width = image.shape[:2]

    all_results = []

    print("\nOPENCV DASH DETECTION")
    print("=" * 75)

    for row_name, row_y in TARGET_ROWS.items():

        print(f"\nRow: {row_name}")
        print("-" * 75)

        y_start = max(0, row_y - ROW_TOLERANCE)
        y_end = min(image_height, row_y + ROW_TOLERANCE)

        # Crop only the target row.
        row_image = image[y_start:y_end, :]

        marks = detect_horizontal_marks(row_image)

        row_results = []

        for mark in marks:

            # Convert local row coordinates to full image coordinates.
            actual_y = mark["y"] + y_start
            center_x = mark["x"]

            # Ignore marks outside the financial table.
            if not MIN_X <= center_x <= MAX_X:
                continue

            column = detect_column(center_x)

            result = {
                "row": row_name,
                "column": column,
                "x": center_x,
                "y": actual_y,
                "width": mark["width"],
                "height": mark["height"],
                "aspect_ratio": mark["aspect_ratio"]
            }

            row_results.append(result)
            all_results.append(result)

        if not row_results:
            print("No horizontal marks detected.")
            continue

        for item in row_results:

            print(
                f"Column {item['column']} | "
                f"X={item['x']} | "
                f"Y={item['y']} | "
                f"Width={item['width']} | "
                f"Height={item['height']} | "
                f"Aspect Ratio={item['aspect_ratio']}"
            )

    print("\n" + "=" * 75)
    print(f"Total candidate marks detected: {len(all_results)}")

    return all_results


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    detect_dashes(IMAGE_PATH)
