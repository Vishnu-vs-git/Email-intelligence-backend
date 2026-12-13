import argparse
import json
import sys
import pymupdf


FATAL_MUPDF_WARNING_MARKERS = (
    "zlib error",
    "flate",
    "format error",
    "cannot find page",
    "invalid xref",
    "broken xref",
    "damaged",
    "syntax error",
)


def _check_fatal_mupdf_warning(warning_text: str) -> str | None:
    lowered = warning_text.strip().lower()
    if not lowered:
        return None
    for marker in FATAL_MUPDF_WARNING_MARKERS:
        if marker in lowered:
            return warning_text.strip()
    return None


def validate_pdf_file(pdf_path: str) -> dict:
    try:
        with open(pdf_path, "rb") as handle:
            head = handle.read(1024)
    except OSError as exc:
        return {
            "exists": False,
            "is_pdf_signature": False,
            "status": "FILE_MISSING",
            "is_encrypted": False,
            "page_count": None,
            "validated_pages": 0,
            "corrupted_page": None,
            "error": str(exc),
        }

    if b"%PDF-" not in head:
        return {
            "exists": True,
            "is_pdf_signature": False,
            "status": "NON_PDF",
            "is_encrypted": False,
            "page_count": None,
            "validated_pages": 0,
            "corrupted_page": None,
            "error": None,
        }

    pymupdf.TOOLS.mupdf_warnings(reset=True)

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        return {
            "exists": True,
            "is_pdf_signature": True,
            "status": "CORRUPTED_PDF",
            "is_encrypted": False,
            "page_count": None,
            "validated_pages": 0,
            "corrupted_page": None,
            "error": f"Failed to parse PDF structure: {exc}",
        }

    try:
        is_encrypted = bool(doc.is_encrypted or doc.needs_pass)
        if is_encrypted:
            return {
                "exists": True,
                "is_pdf_signature": True,
                "status": "ENCRYPTED_PDF",
                "is_encrypted": True,
                "page_count": None,
                "validated_pages": 0,
                "corrupted_page": None,
                "error": "PDF is encrypted or password-protected.",
            }

        open_warning = _check_fatal_mupdf_warning(pymupdf.TOOLS.mupdf_warnings(reset=True))
        if open_warning:
            return {
                "exists": True,
                "is_pdf_signature": True,
                "status": "CORRUPTED_PDF",
                "is_encrypted": False,
                "page_count": int(doc.page_count or 0) or None,
                "validated_pages": 0,
                "corrupted_page": 1,
                "error": f"PDF container structure damaged: {open_warning}",
            }

        page_count = int(doc.page_count)
        if page_count <= 0:
            return {
                "exists": True,
                "is_pdf_signature": True,
                "status": "CORRUPTED_PDF",
                "is_encrypted": False,
                "page_count": page_count,
                "validated_pages": 0,
                "corrupted_page": None,
                "error": "PDF contains no readable pages.",
            }

        validated_pages = 0
        # Validate every page tree node, bounding box, and compressed content stream.
        for page_idx in range(page_count):
            page_num = page_idx + 1
            pymupdf.TOOLS.mupdf_warnings(reset=True)
            try:
                page = doc.load_page(page_idx)
                rect = page.rect
                if rect.is_empty or rect.width <= 0 or rect.height <= 0:
                    raise ValueError(
                        f"Invalid page geometry ({rect.width}x{rect.height})."
                    )
                for content_xref in page.get_contents():
                    _ = doc.xref_object(content_xref)
                    raw_stream = doc.xref_stream(content_xref)
                    if raw_stream is None and doc.xref_is_stream(content_xref):
                        raise ValueError(
                            f"Unreadable content stream at xref {content_xref}."
                        )
                page_warning = _check_fatal_mupdf_warning(
                    pymupdf.TOOLS.mupdf_warnings(reset=True)
                )
                if page_warning:
                    raise ValueError(page_warning)
                validated_pages += 1
            except Exception as exc:
                return {
                    "exists": True,
                    "is_pdf_signature": True,
                    "status": "CORRUPTED_PDF",
                    "is_encrypted": False,
                    "page_count": page_count,
                    "validated_pages": validated_pages,
                    "corrupted_page": page_num,
                    "error": f"PDF structural validation failed on page {page_num}: {exc}",
                }

        return {
            "exists": True,
            "is_pdf_signature": True,
            "status": "VALID_PDF",
            "is_encrypted": False,
            "page_count": page_count,
            "validated_pages": validated_pages,
            "corrupted_page": None,
            "error": None,
        }
    except Exception as exc:
        return {
            "exists": True,
            "is_pdf_signature": True,
            "status": "CORRUPTED_PDF",
            "is_encrypted": False,
            "page_count": None,
            "validated_pages": 0,
            "corrupted_page": None,
            "error": f"PDF structural validation failed: {exc}",
        }
    finally:
        doc.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Structural PDF validation via PyMuPDF")
    parser.add_argument("--pdf", required=True, help="Path to quarantined or approved file")
    args = parser.parse_args()
    result = validate_pdf_file(args.pdf)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
