
import pytesseract
from PIL import Image
from pathlib import Path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

def extract_text_from_image(image_path: str):
    image = Image.open(image_path)

    extracted_text = pytesseract.image_to_string(
        image,
        lang="eng"
    )

    print("=" * 60)
    print("OCR EXTRACTION RESULT")
    print("=" * 60)

    print(f"Image: {Path(image_path).name}")
    print(f"Extracted characters: {len(extracted_text)}")

    print("\nExtracted Text:\n")
    print(extracted_text)


if __name__ == "__main__":
    image_path = input("Enter image path: ").strip().strip('"')
    extract_text_from_image(image_path)
