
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

def detect_column(center_x: float, boundaries=None) -> int:
    active_boundaries = BOUNDARIES if boundaries is None else boundaries
    for index, boundary in enumerate(active_boundaries, start=1):
        if center_x < boundary:
            return index
    return len(active_boundaries) + 1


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

def detect_dashes(
    image_path: str,
    *,
    row_ys=None,
    column_boundaries=None,
    min_x: int | None = None,
    max_x: int | None = None,
    row_tolerance: int = ROW_TOLERANCE,
    min_dash_width: int = MIN_WIDTH,
    suppress_output: bool = False,
):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    image_height, _ = image.shape[:2]
    active_min_x = MIN_X if min_x is None else min_x
    active_max_x = MAX_X if max_x is None else max_x
    active_boundaries = BOUNDARIES if column_boundaries is None else list(column_boundaries)

    if row_ys is None:
        scan_targets = list(TARGET_ROWS.items())
    else:
        scan_targets = [(f"Y={round(y)}", round(y)) for y in sorted(set(round(v) for v in row_ys))]

    all_results = []

    if not suppress_output:
        print("\nOPENCV DASH DETECTION")
        print("=" * 75)

    for row_name, row_y in scan_targets:

        if not suppress_output:
            print(f"\nRow: {row_name}")
            print("-" * 75)

        y_start = max(0, row_y - row_tolerance)
        y_end = min(image_height, row_y + row_tolerance)

        # Crop only the target row.
        row_image = image[y_start:y_end, :]

        marks = detect_horizontal_marks(row_image)

        row_results = []

        for mark in marks:

            if mark["width"] < min_dash_width:
                continue

            # Convert local row coordinates to full image coordinates.
            actual_y = mark["y"] + y_start
            center_x = mark["x"]

            # Ignore marks outside the financial table.
            if not active_min_x <= center_x <= active_max_x:
                continue

            # Avoid duplicate detections when adjacent row scan windows overlap.
            if any(
                abs(existing["x"] - center_x) <= 8
                and abs(existing["y"] - actual_y) <= 8
                for existing in all_results
            ):
                continue

            column = detect_column(center_x, boundaries=active_boundaries)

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

        if not suppress_output:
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

    if not suppress_output:
        print("\n" + "=" * 75)
        print(f"Total candidate marks detected: {len(all_results)}")

    return all_results


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    detect_dashes(IMAGE_PATH)
