
import pytesseract
from pytesseract import Output
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

IMAGE_PATH = "pdf_inspection_output/missing_notes_crop.png"

image = Image.open(IMAGE_PATH).convert("L")

# Test different OCR page segmentation modes.
psm_modes = [6, 7, 11, 12, 13]

for psm in psm_modes:

    print("\n" + "=" * 70)
    print(f"TESTING PSM MODE: {psm}")
    print("=" * 70)

    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config=f"--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789",
        output_type=Output.DICT
    )

    detected = []

    for i, text in enumerate(data["text"]):

        text = text.strip()

        if not text:
            continue

        confidence = float(data["conf"][i])

        detected.append({
            "text": text,
            "confidence": confidence,
            "x": data["left"][i],
            "y": data["top"][i],
            "width": data["width"][i],
            "height": data["height"][i]
        })

    if not detected:
        print("No numeric references detected.")
        continue

    for word in detected:

        print(
            f"Text: {word['text']} | "
            f"Confidence: {word['confidence']} | "
            f"X: {word['x']} | "
            f"Y: {word['y']} | "
            f"Width: {word['width']} | "
            f"Height: {word['height']}"
        )
