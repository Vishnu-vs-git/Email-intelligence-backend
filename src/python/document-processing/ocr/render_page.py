
import pymupdf
from pathlib import Path

PDF_PATH = (
    r"D:\AI-Document-pipeline\backend\storage\approved"
    r"\documents\acbac581-0f95-4f90-88ec-5264e4b9132b.pdf"
)

OUTPUT_DIR = Path("pdf_inspection_output")
OUTPUT_DIR.mkdir(exist_ok=True)


def render_page(pdf_path: str, page_number: int):
    doc = pymupdf.open(pdf_path)

    try:
        page = doc[page_number - 1]

        # 300 DPI: 300 / 72 = 4.1667
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(4.1667, 4.1667),
            colorspace=pymupdf.csGRAY,
            alpha=False
        )

        output_path = OUTPUT_DIR / f"page_{page_number}_300dpi.png"
        pix.save(str(output_path))

        print(f"Rendered successfully: {output_path}")
        print(f"Image dimensions: {pix.width} x {pix.height}")

    finally:
        doc.close()


if __name__ == "__main__":
    render_page(PDF_PATH, 143)
