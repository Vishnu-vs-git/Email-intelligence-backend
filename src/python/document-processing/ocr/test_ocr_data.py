
import pytesseract
from pytesseract import Output
from PIL import Image
from pathlib import Path

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

IMAGE_PATH = Path(
    "pdf_inspection_output/page_143_300dpi.png"
)


def extract_ocr_data():

    image = Image.open(IMAGE_PATH)

    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config="--oem 3 --psm 11",
        output_type=Output.DICT
    )

    output_path = Path(
        "pdf_inspection_output/ocr_word_coordinates.txt"
    )

    with output_path.open("w", encoding="utf-8") as file:

        for i, word in enumerate(data["text"]):

            word = word.strip()

            if not word:
                continue

            confidence = float(data["conf"][i])

            result = (
                f"Text: {word:<25} "
                f"Confidence: {confidence:<7} "
                f"Position: ({data['left'][i]}, {data['top'][i]}) "
                f"Size: ({data['width'][i]} x {data['height'][i]}) "
                f"Block: {data['block_num'][i]} "
                f"Line: {data['line_num'][i]}"
            )

            print(result)
            file.write(result + "\n")

    print(f"\nSaved OCR coordinates to: {output_path}")


if __name__ == "__main__":
    extract_ocr_data()
