
import pytesseract
from PIL import Image
from pathlib import Path

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

IMAGE_PATH = Path(
    "pdf_inspection_output/page_143_300dpi.png"
)

OUTPUT_DIR = Path("pdf_inspection_output/psm_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def compare_psm_modes():

    image = Image.open(IMAGE_PATH)

    modes = [3, 4, 6, 11]

    for mode in modes:

        text = pytesseract.image_to_string(
            image,
            lang="eng",
            config=f"--oem 3 --psm {mode}"
        )

        output_path = OUTPUT_DIR / f"psm_{mode}.txt"

        output_path.write_text(
            text,
            encoding="utf-8"
        )

        print(f"\n{'=' * 60}")
        print(f"PSM MODE: {mode}")
        print(f"Characters: {len(text)}")
        print(f"Saved: {output_path}")
        print("=" * 60)

        print(text)


if __name__ == "__main__":
    compare_psm_modes()
