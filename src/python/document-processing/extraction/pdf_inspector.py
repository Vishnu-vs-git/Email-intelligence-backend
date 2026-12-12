
import pymupdf
from pathlib import Path


def inspect_pdf(pdf_path: str):
    doc = pymupdf.open(pdf_path)

    try:
        print("=" * 60)
        print("PDF INSPECTION REPORT")
        print("=" * 60)

        print(f"PDF: {Path(pdf_path).name}")
        print(f"Total pages: {len(doc)}")

        # Store pages that need further inspection
        page_statistics = {
            "text_based": 0,
            "image_based": 0,
            "vector_based": 0,
            "no_detectable_content": 0
        }

        for page_index, page in enumerate(doc):

            # 1. Extract text
            text = page.get_text("text")
            text_length = len(text.strip())

            # 2. Detect embedded images
            images = page.get_images(full=True)
            image_count = len(images)

            # 3. Detect vector drawings
            drawings = page.get_drawings()
            drawing_count = len(drawings)

            # 4. Page dimensions and rotation
            width = page.rect.width
            height = page.rect.height
            rotation = page.rotation

            print(f"\n{'-' * 50}")
            print(f"Page: {page_index + 1}")
            print(f"Width: {width}")
            print(f"Height: {height}")
            print(f"Rotation: {rotation}")
            print(f"Text length: {text_length}")
            print(f"Embedded images: {image_count}")
            print(f"Vector drawings: {drawing_count}")

            # 5. Preliminary page classification
            if text_length > 50:
                page_type = "Likely text-based"
                page_statistics["text_based"] += 1

            elif image_count > 0:
                page_type = "Possibly scanned/image-based"
                page_statistics["image_based"] += 1

            elif drawing_count > 0:
                page_type = "Contains vector drawings"
                page_statistics["vector_based"] += 1

            else:
                page_type = "No detectable content"
                page_statistics["no_detectable_content"] += 1

            print(f"Page type: {page_type}")

        # 6. Render selected sample pages
        print("\n" + "=" * 60)
        print("RENDERING SAMPLE PAGES")
        print("=" * 60)

        output_dir = Path("pdf_inspection_output")
        output_dir.mkdir(exist_ok=True)

        sample_pages = [0, 1, 2, 140, 141, 142]

        for page_number in sample_pages:

            if page_number >= len(doc):
                continue

            page = doc[page_number]

            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(1.5, 1.5),
                alpha=False
            )

            output_path = output_dir / f"page_{page_number + 1}.png"
            pix.save(str(output_path))

            print(f"Rendered: {output_path}")

        # 7. Print summary
        print("\n" + "=" * 60)
        print("PAGE CLASSIFICATION SUMMARY")
        print("=" * 60)

        for category, count in page_statistics.items():
            print(f"{category}: {count}")

        print("\nPDF INSPECTION COMPLETED")

    finally:
        doc.close()


if __name__ == "__main__":

    pdf_path = input("Enter PDF path: ").strip().strip('"')

    try:
        inspect_pdf(pdf_path)

    except FileNotFoundError:
        print("Error: PDF file not found.")

    except Exception as error:
        print(f"PDF inspection failed: {error}")
