
import pytesseract
from pytesseract import Output
from PIL import Image
from collections import defaultdict

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

IMAGE_PATH = "pdf_inspection_output/page_143_300dpi.png"


def group_words_by_row(image_path: str):

    image = Image.open(image_path)

    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config="--oem 3 --psm 11",
        output_type=Output.DICT
    )

    rows = defaultdict(list)

    for i, text in enumerate(data["text"]):

        text = text.strip()

        if not text:
            continue

        confidence = float(data["conf"][i])

        if confidence < 0:
            continue

        y = data["top"][i]
        height = data["height"][i]

        center_y = y + height / 2

        rows[round(center_y / 10) * 10].append({
            "text": text,
            "x": data["left"][i],
            "y": y,
            "confidence": confidence
        })

    print("\nOCR ROW GROUPING RESULTS")
    print("=" * 80)

    for row_y in sorted(rows):

        words = sorted(
            rows[row_y],
            key=lambda item: item["x"]
        )

        row_text = " ".join(
            word["text"] for word in words
        )

        print(f"Y={row_y}: {row_text}")


if __name__ == "__main__":
    group_words_by_row(IMAGE_PATH)
