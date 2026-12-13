"""CLI entrypoint for Python document extraction, structure reconstruction, and semantic chunking.

Invoked by Node.js workers via child_process.spawn or directly from CLI for verification.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DOC_PROC_DIR = Path(__file__).resolve().parent
if str(DOC_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(DOC_PROC_DIR))

from reconstruction.document_reconstructor import process_pdf_document  # noqa: E402
from reconstruction.semantic_chunker import (  # noqa: E402
    chunk_reconstructed_document,
    validate_chunks,
)


def _parse_pages_arg(pages_arg: str | None) -> list[int] | None:
    if not pages_arg:
        return None
    selected: set[int] = set()
    for part in pages_arg.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start_i, end_i = int(start_s), int(end_s)
            for num in range(min(start_i, end_i), max(start_i, end_i) + 1):
                selected.add(num)
        else:
            selected.add(int(token))
    return sorted(selected)


def run_document_pipeline(
    pdf_path: str | Path,
    *,
    output_dir: str | Path,
    document_id: str | None = None,
    email_id: str | None = None,
    attachment_id: str | None = None,
    pages: list[int] | None = None,
    include_chunks: bool = True,
) -> dict[str, Any]:
    """Execute full PDF processing and optionally attach validated semantic chunks."""
    reconstructed = process_pdf_document(
        pdf_path,
        output_dir=output_dir,
        document_id=document_id,
        email_id=email_id,
        attachment_id=attachment_id,
        pages=pages,
    )
    chunks = (
        chunk_reconstructed_document(reconstructed)
        if include_chunks
        else []
    )
    validation = validate_chunks(chunks, expected_document_id=document_id) if chunks else {
        "total_chunks": 0,
        "valid_chunks": 0,
        "flagged_chunks": 0,
        "warning_count": 0,
        "counts_by_code": {},
        "warnings": [],
    }
    if chunks:
        non_empty = [c for c in chunks if str(c.get("content") or "").strip()]
        if len(non_empty) != len(chunks):
            chunks = non_empty
    reconstructed["chunks"] = chunks
    reconstructed["chunk_summary"] = {
        "total_chunks": len(chunks),
        "by_type": {
            ctype: sum(1 for c in chunks if c["content_type"] == ctype)
            for ctype in sorted({c["content_type"] for c in chunks})
        },
        "validation": {
            "valid_chunks": validation["valid_chunks"],
            "flagged_chunks": validation["flagged_chunks"],
            "warning_count": validation["warning_count"],
            "counts_by_code": validation["counts_by_code"],
        },
    }
    if validation["warnings"]:
        reconstructed.setdefault("warnings", []).append(
            f"Chunk validation flagged {validation['warning_count']} warning(s): {validation['counts_by_code']}"
        )
    return reconstructed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the PDF extraction, reconstruction, and semantic chunking pipeline."
    )
    parser.add_argument("--pdf", required=True, help="Path to approved PDF file.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for extracted images, charts, and outputs.",
    )
    parser.add_argument(
        "--output-json",
        required=True,
        help="Destination path for structured extraction JSON output.",
    )
    parser.add_argument(
        "--document-id",
        default=None,
        help="Optional database Document UUID attached to chunks and metadata.",
    )
    parser.add_argument(
        "--email-id",
        default=None,
        help="Optional originating Email UUID propagated into chunk provenance.",
    )
    parser.add_argument(
        "--attachment-id",
        default=None,
        help="Optional originating Attachment UUID propagated into chunk provenance.",
    )
    parser.add_argument(
        "--pages",
        default=None,
        help="Optional 1-based page list or ranges, e.g. '1,5,143-145'.",
    )
    parser.add_argument(
        "--no-chunks",
        action="store_true",
        help="Skip semantic chunk generation.",
    )
    args = parser.parse_args()

    parsed_pages = _parse_pages_arg(args.pages)
    result = run_document_pipeline(
        args.pdf,
        output_dir=args.output_dir,
        document_id=args.document_id,
        email_id=args.email_id,
        attachment_id=args.attachment_id,
        pages=parsed_pages,
        include_chunks=not args.no_chunks,
    )

    output_json_path = Path(args.output_json).resolve()
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # Emit compact stdout summary for Node.js child_process consumers.
    compact_summary = {
        "status": "OK",
        "output_json": str(output_json_path),
        "document_metadata": result["document_metadata"],
        "table_count": len(result["tables"]),
        "chart_count": len(result["charts"]),
        "image_count": len(result["images"]),
        "chunk_summary": result["chunk_summary"],
        "warning_count": len(result["warnings"]),
        "error_count": len(result["errors"]),
    }
    print(json.dumps(compact_summary))


if __name__ == "__main__":
    main()
