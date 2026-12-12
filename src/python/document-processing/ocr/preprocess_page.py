
import cv2
from pathlib import Path


def preprocess_image(image_path: str):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    # 1. Convert to grayscale
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Remove noise
    denoised = cv2.medianBlur(grayscale, 3)

    # 3. Improve contrast using CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    # 4. Adaptive thresholding
    threshold = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    # 5. Save preprocessing results
    output_dir = Path("pdf_inspection_output/preprocessed")
    output_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_dir / "page_143_grayscale.png"), grayscale)
    cv2.imwrite(str(output_dir / "page_143_denoised.png"), denoised)
    cv2.imwrite(str(output_dir / "page_143_enhanced.png"), enhanced)
    cv2.imwrite(str(output_dir / "page_143_threshold.png"), threshold)

    print("Image preprocessing completed.")

    for file in output_dir.iterdir():
        print(f"Generated: {file}")


if __name__ == "__main__":
    image_path = input("Enter image path: ").strip().strip('"')
    preprocess_image(image_path)
