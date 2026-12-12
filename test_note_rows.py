
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

IMAGE_PATH = "pdf_inspection_output/page_143_300dpi.png"

image = Image.open(IMAGE_PATH).convert("L")

# Note reference locations based on the current page.
TARGET_ROWS = {
    "Staff costs": 988,
    "Operating costs": 1050,
    "Finance income": 1394,
    "Finance expense": 1454,
}

# Crop only the note-reference column.
X1 = 930
X2 = 1030

for row_name, center_y in TARGET_ROWS.items():

    print("\n" + "=" * 60)
    print(f"Testing: {row_name}")
    print("=" * 60)

    # Extract a small area around the note reference.
    crop = image.crop((
        X1,
        center_y - 25,
        X2,
        center_y + 25
    ))

    # Enlarge the crop for OCR.
    crop = crop.resize(
        (crop.width * 5, crop.height * 5)
    )

    for psm in [6, 7, 8, 10, 13]:

        text = pytesseract.image_to_string(
            crop,
            lang="eng",
            config=(
                f"--oem 3 --psm {psm} "
                "-c tessedit_char_whitelist=0123456789"
            )
        ).strip()

        print(f"PSM {psm}: {text!r}")
