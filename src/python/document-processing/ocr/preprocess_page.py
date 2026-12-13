"""Reusable OpenCV/PIL OCR preprocessing, contrast enhancement, and deskew utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def pil_to_cv2(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image into a BGR OpenCV ndarray."""
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv_img: np.ndarray) -> Image.Image:
    """Convert a grayscale or BGR OpenCV ndarray into an RGB PIL Image."""
    if cv_img.ndim == 2:
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def to_grayscale(cv_img: np.ndarray) -> np.ndarray:
    if cv_img.ndim == 2:
        return cv_img
    return cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)


def reduce_noise(gray: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply median filtering to suppress salt-and-pepper scanner noise."""
    return cv2.medianBlur(gray, kernel_size)


def enhance_contrast_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization to faded/low-contrast scans."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def binarize_otsu(gray: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def binarize_adaptive(
    gray: np.ndarray,
    block_size: int = 31,
    c: int = 11,
) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )


def foreground_ink_ratio(image: Image.Image | np.ndarray) -> float:
    """Estimate fraction of dark foreground pixels (helps skip blank/solid-white images)."""
    cv_img = image if isinstance(image, np.ndarray) else pil_to_cv2(image)
    gray = to_grayscale(cv_img)
    _, inv = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    return float(np.count_nonzero(inv)) / max(1.0, float(inv.size))


def _long_axis_angle_deg(rect: tuple[Any, Any, float]) -> float:
    """Compute signed angle (-45, +45] of a rotated rect's longer edge in image coordinates."""
    box = cv2.boxPoints(rect)
    best_len_sq = -1.0
    best_dx = 1.0
    best_dy = 0.0
    for idx in range(4):
        p1 = box[idx]
        p2 = box[(idx + 1) % 4]
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        len_sq = dx * dx + dy * dy
        if len_sq > best_len_sq:
            best_len_sq = len_sq
            best_dx = dx
            best_dy = dy

    if best_dx < 0:
        best_dx = -best_dx
        best_dy = -best_dy
    angle = math.degrees(math.atan2(best_dy, best_dx))
    while angle <= -45.0:
        angle += 90.0
    while angle > 45.0:
        angle -= 90.0
    return angle


def estimate_skew_angle(
    image: Image.Image | np.ndarray,
    *,
    min_angle: float = 0.6,
    max_angle: float = 10.0,
) -> tuple[float, dict[str, Any]]:
    """Estimate small-angle page skew using elongated horizontal text-line blobs."""
    cv_img = image if isinstance(image, np.ndarray) else pil_to_cv2(image)
    gray = to_grayscale(cv_img)

    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fg_ratio = float(np.count_nonzero(binary_inv)) / max(1.0, float(binary_inv.size))
    if fg_ratio < 0.002 or fg_ratio > 0.45:
        return 0.0, {"reason": "fg_ratio_out_of_range", "fg_ratio": round(fg_ratio, 4), "line_count": 0}

    # Dilate horizontally to join glyphs into continuous line bands while ignoring isolated symbols.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    lines_mask = cv2.dilate(binary_inv, kernel, iterations=1)
    contours, _ = cv2.findContours(lines_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[float, float]] = []
    for cnt in contours:
        rect = cv2.minAreaRect(cnt)
        w, h = rect[1]
        long_side = max(float(w), float(h))
        short_side = max(1.0, min(float(w), float(h)))
        if long_side < 60.0 or (long_side / short_side) < 4.0:
            continue
        angle = _long_axis_angle_deg(rect)
        if abs(angle) <= max_angle:
            candidates.append((angle, long_side))

    if len(candidates) < 4:
        return 0.0, {
            "reason": "insufficient_lines",
            "fg_ratio": round(fg_ratio, 4),
            "line_count": len(candidates),
        }

    # Weighted median + MAD consistency guard to avoid false deskew on mixed diagrams.
    ordered = sorted(candidates, key=lambda item: item[0])
    total_weight = sum(w for _a, w in ordered)
    cum = 0.0
    median_angle = ordered[0][0]
    for angle, w in ordered:
        cum += w
        if cum >= total_weight / 2.0:
            median_angle = angle
            break

    deviations = [abs(a - median_angle) for a, _w in ordered]
    mad = sorted(deviations)[len(deviations) // 2]
    if mad > 1.25 or abs(median_angle) < min_angle:
        return 0.0, {
            "reason": "inconsistent_or_below_threshold",
            "raw_median": round(median_angle, 3),
            "mad": round(mad, 3),
            "line_count": len(candidates),
        }

    return round(median_angle, 3), {
        "reason": "detected",
        "mad": round(mad, 3),
        "line_count": len(candidates),
        "fg_ratio": round(fg_ratio, 4),
    }


def deskew_image(image: Image.Image, skew_angle_deg: float) -> Image.Image:
    """Deskew a PIL image by ``skew_angle_deg`` while preserving crisp white margins."""
    if abs(skew_angle_deg) < 0.1:
        return image
    cv_img = pil_to_cv2(image)
    h, w = cv_img.shape[:2]
    center = (w / 2.0, h / 2.0)
    # Positive angle in image coordinates slopes downward left->right; rotating CCW by +angle flattens it.
    matrix = cv2.getRotationMatrix2D(center, skew_angle_deg, 1.0)
    rotated = cv2.warpAffine(
        cv_img,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return cv2_to_pil(rotated)


def preprocess_for_ocr(
    image: Image.Image,
    *,
    mode: str = "clahe_adaptive",
) -> Image.Image:
    """Apply targeted OpenCV preprocessing for degraded scans and return an RGB PIL image."""
    cv_img = pil_to_cv2(image)
    gray = to_grayscale(cv_img)

    if mode == "grayscale_denoise":
        processed = reduce_noise(gray, 3)
    elif mode == "clahe_denoise":
        denoised = reduce_noise(gray, 3)
        processed = enhance_contrast_clahe(denoised, clip_limit=2.0)
    elif mode == "clahe_otsu":
        enhanced = enhance_contrast_clahe(gray, clip_limit=2.5)
        processed = binarize_otsu(enhanced)
    elif mode == "clahe_adaptive":
        denoised = reduce_noise(gray, 3)
        enhanced = enhance_contrast_clahe(denoised, clip_limit=2.0)
        processed = binarize_adaptive(enhanced, block_size=31, c=11)
    else:
        raise ValueError(f"Unsupported OCR preprocessing mode: {mode}")

    return cv2_to_pil(processed)


def preprocess_image(image_path: str) -> dict[str, str]:
    """CLI-compatible preprocessing helper preserving existing standalone behavior."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    grayscale = to_grayscale(image)
    denoised = reduce_noise(grayscale, 3)
    enhanced = enhance_contrast_clahe(denoised, clip_limit=2.0)
    threshold = binarize_adaptive(enhanced, block_size=31, c=11)

    output_dir = Path("pdf_inspection_output/preprocessed")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "grayscale": str(output_dir / "page_143_grayscale.png"),
        "denoised": str(output_dir / "page_143_denoised.png"),
        "enhanced": str(output_dir / "page_143_enhanced.png"),
        "threshold": str(output_dir / "page_143_threshold.png"),
    }
    cv2.imwrite(outputs["grayscale"], grayscale)
    cv2.imwrite(outputs["denoised"], denoised)
    cv2.imwrite(outputs["enhanced"], enhanced)
    cv2.imwrite(outputs["threshold"], threshold)
    return outputs


if __name__ == "__main__":
    target_path = input("Enter image path: ").strip().strip('"')
    generated = preprocess_image(target_path)
    print("Image preprocessing completed.")
    for path_str in generated.values():
        print(f"Generated: {path_str}")
