
import pytesseract
from PIL import Image
from pathlib import Path

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

BASE_DIR = Path("pdf_inspection_output")

images = {
    "original": BASE_DIR / "page_143_300dpi.png",
    "grayscale": BASE_DIR / "preprocessed/page_143_grayscale.png",
    "denoised": BASE_DIR / "preprocessed/page_143_denoised.png",
    "enhanced": BASE_DIR / "preprocessed/page_143_enhanced.png",
    "threshold": BASE_DIR / "preprocessed/page_143_threshold.png",
}

output_dir = BASE_DIR / "ocr_comparison"
output_dir.mkdir(parents=True, exist_ok=True)


def run_comparison():

    for name, image_path in images.items():

        if not image_path.exists():
            print(f"Missing image: {image_path}")
            continue

        image = Image.open(image_path)

        text = pytesseract.image_to_string(
            image,
            lang="eng",
            config="--oem 3 --psm 6"
        )

        output_path = output_dir / f"{name}.txt"
        output_path.write_text(text, encoding="utf-8")

        print(f"\n{'=' * 60}")
        print(f"RESULT: {name.upper()}")
        print(f"Characters: {len(text)}")
        print(f"Saved: {output_path}")
        print("=" * 60)

        print(text)


if __name__ == "__main__":
    run_comparison()
