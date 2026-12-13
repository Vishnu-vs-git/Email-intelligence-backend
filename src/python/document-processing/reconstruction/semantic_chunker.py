"""Semantic chunking preserving heading context, table headers, notes, and provenance."""

from __future__ import annotations

import hashlib
from typing import Any


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _estimate_tokens(text: str) -> int:
    # Fast deterministic approximation for chunk metadata.
    return max(1, round(len(text.split()) * 1.3))


def _format_table_row_line(
    row: dict[str, Any],
    num_columns: int,
    column_labels: list[str] | None = None,
    *,
    table_type: str = "financial",
) -> str:
    notes = [str(n.get("text")) for n in row.get("notes", []) if n.get("text")]
    note_str = f" [Note: {', '.join(notes)}]" if notes else ""
    col_vals: list[str] = []
    for c_idx in range(1, num_columns + 1):
        cell = row["cells"].get(str(c_idx), {})
        if cell.get("text") is not None:
            val_text = cell.get("text")
        elif cell.get("status") == "EMPTY":
            val_text = "[EMPTY]"
        else:
            val_text = "[MISSING]"
        label = (
            column_labels[c_idx - 1]
            if column_labels and c_idx - 1 < len(column_labels)
            else f"Col{c_idx}"
        )
        col_vals.append(f"{label}={val_text}")
    if table_type == "non_financial":
        return f"- {note_str.strip() + ': ' if note_str else ''}" + " | ".join(col_vals)
    desc = row.get("description") or f"(Row {row.get('row_number')})"
    return f"- {desc}{note_str}: " + " | ".join(col_vals)


def chunk_reconstructed_document(
    document_result: dict[str, Any],
    *,
    max_narrative_chars: int = 1100,
    max_table_rows_per_chunk: int = 20,
) -> list[dict[str, Any]]:
    """Build typed, retrieval-ready semantic chunks with complete page-level provenance."""
    doc_meta = document_result.get("document_metadata", {})
    doc_id = doc_meta.get("document_id")
    file_name = doc_meta.get("file_name", "unknown.pdf")
    all_chunks: list[dict[str, Any]] = []

    active_h1 = ""
    active_h2 = ""

    for page in document_result.get("pages", []):
        if page.get("status") != "COMPLETED":
            continue

        page_num = int(page["page_number"])
        printed_page = page.get("printed_page_number")
        chunk_idx_on_page = 0

        # 1. Narrative semantic chunks grouped by heading and paragraph boundaries.
        narrative = page.get("narrative") or {}
        nar_method = narrative.get("extraction_method", "unknown")
        nar_blocks = narrative.get("blocks", [])

        buffer_texts: list[str] = []
        buffer_bboxes: list[list[float]] = []
        buffer_confs: list[float] = []
        buffer_heading = ""

        def _flush_narrative() -> None:
            nonlocal chunk_idx_on_page, buffer_texts, buffer_bboxes, buffer_confs
            body = "\n\n".join(buffer_texts).strip()
            if not body:
                buffer_texts = []
                buffer_bboxes = []
                buffer_confs = []
                return
            prefix = f"[Section: {buffer_heading}]\n" if buffer_heading else ""
            content = f"{prefix}{body}"
            avg_conf = (
                round(sum(buffer_confs) / len(buffer_confs), 2)
                if buffer_confs
                else narrative.get("average_confidence")
            )
            all_chunks.append(
                {
                    "document_id": doc_id,
                    "page_number": page_num,
                    "printed_page_number": printed_page,
                    "chunk_index": chunk_idx_on_page,
                    "content": content,
                    "content_type": "NARRATIVE",
                    "heading_context": buffer_heading or None,
                    "source_coordinates": {"bboxes": buffer_bboxes},
                    "extraction_method": nar_method,
                    "confidence": avg_conf,
                    "token_count": _estimate_tokens(content),
                    "start_char": 0,
                    "end_char": len(content),
                    "content_hash": _sha256_text(content),
                    "metadata": {
                        "file_name": file_name,
                        "page_number": page_num,
                        "printed_page_number": printed_page,
                    },
                }
            )
            chunk_idx_on_page += 1
            buffer_texts = []
            buffer_bboxes = []
            buffer_confs = []

        for blk in nar_blocks:
            role = blk.get("role")
            text = str(blk.get("text", "")).strip()
            if not text or role in {"footer", "running_header"}:
                continue

            if role == "heading":
                _flush_narrative()
                active_h1 = text
                active_h2 = ""
                buffer_heading = active_h1
                continue

            if role == "subheading":
                _flush_narrative()
                active_h2 = text
                buffer_heading = f"{active_h1} > {active_h2}" if active_h1 else active_h2
                continue

            current_heading = (
                f"{active_h1} > {active_h2}"
                if active_h1 and active_h2
                else (active_h1 or active_h2)
            )
            projected_len = sum(len(t) for t in buffer_texts) + len(text)
            if buffer_texts and projected_len > max_narrative_chars:
                _flush_narrative()

            buffer_heading = current_heading
            buffer_texts.append(text)
            if blk.get("bbox"):
                buffer_bboxes.append(blk["bbox"])
            if blk.get("confidence") is not None:
                buffer_confs.append(float(blk["confidence"]))

        _flush_narrative()

        # 2. Financial & general table chunks keeping headers + rows + units + notes together.
        for table in page.get("tables", []):
            rows = table.get("rows", [])
            if not rows:
                continue
            table_type = str(
                table.get("table_type")
                or (table.get("summary") or {}).get("table_type")
                or "financial"
            )
            num_cols = int(table.get("num_columns", 4))
            column_labels = list(table.get("column_labels") or [])
            header_lines = [h for h in table.get("header_lines", []) if h.strip()]
            table_top_y = float((table.get("table_y_bounds") or [9999])[0])
            above_headings = [
                h["text"]
                for h in narrative.get("headings", [])
                if h.get("bbox") and float(h["bbox"][1]) < table_top_y
            ]
            if above_headings:
                table_title = " > ".join(above_headings[:2])
            elif active_h1 or active_h2:
                table_title = f"{active_h1} > {active_h2}".strip(" >")
            else:
                table_title = (
                    f"Table (Page {page_num})"
                    if table_type == "non_financial"
                    else f"Financial Table (Page {page_num})"
                )
            col_summary = (
                " | ".join(f"Col{i + 1}: {lbl}" for i, lbl in enumerate(column_labels))
                if column_labels
                else ""
            )
            tag_prefix = "Table" if table_type == "non_financial" else "Financial Table"
            col_count_label = "Columns" if table_type == "non_financial" else "Financial columns"
            header_block = "\n".join(
                [
                    f"[{tag_prefix} | Page {page_num} | {table_title}]",
                    *( [f"Headers: {' / '.join(header_lines)}"] if header_lines else [] ),
                    *( [f"Column Mapping: {col_summary}"] if col_summary else [] ),
                    f"{col_count_label}: {num_cols}",
                ]
            )

            for start_idx in range(0, len(rows), max_table_rows_per_chunk):
                row_slice = rows[start_idx : start_idx + max_table_rows_per_chunk]
                row_lines = [
                    _format_table_row_line(
                        r,
                        num_cols,
                        column_labels,
                        table_type=table_type,
                    )
                    for r in row_slice
                ]
                content = f"{header_block}\nRows {row_slice[0]['row_number']}..{row_slice[-1]['row_number']}:\n" + "\n".join(row_lines)

                confs = [
                    float(cell["confidence"])
                    for r in row_slice
                    for cell in r["cells"].values()
                    if cell.get("confidence") is not None
                ]
                avg_conf = round(sum(confs) / len(confs), 2) if confs else None

                all_chunks.append(
                    {
                        "document_id": doc_id,
                        "page_number": page_num,
                        "printed_page_number": printed_page,
                        "chunk_index": chunk_idx_on_page,
                        "content": content,
                        "content_type": "FINANCIAL_TABLE",
                        "heading_context": table_title,
                        "source_coordinates": {
                            "bbox": table.get("bbox"),
                            "y_bounds": table.get("table_y_bounds"),
                            "column_boundaries": table.get("column_boundaries"),
                        },
                        "extraction_method": table.get("extraction_method", "financial_table_pipeline"),
                        "confidence": avg_conf,
                        "token_count": _estimate_tokens(content),
                        "start_char": 0,
                        "end_char": len(content),
                        "content_hash": _sha256_text(content),
                        "metadata": {
                            "file_name": file_name,
                            "document_id": doc_id,
                            "table_id": table.get("table_id"),
                            "table_type": table_type,
                            "num_columns": num_cols,
                            "row_range": [row_slice[0]["row_number"], row_slice[-1]["row_number"]],
                            "note_count": sum(len(r.get("notes", [])) for r in row_slice),
                        },
                    }
                )
                chunk_idx_on_page += 1

        # 3. Chart chunks preserving chart title, axes, legend, data labels, and image path.
        for chart in page.get("charts", []):
            parts = [
                f"[Chart | Page {page_num}] {chart.get('title', 'Untitled Chart')}",
                f"Legend: {', '.join(chart.get('legend_items', []))}" if chart.get("legend_items") else "",
                f"Axes: {', '.join(chart.get('axis_labels', []))}" if chart.get("axis_labels") else "",
                f"Visible Data Labels: {', '.join(chart.get('data_labels', []))}" if chart.get("data_labels") else "",
                f"Extracted Labels/Text:\n{chart.get('raw_text', '').strip()}" if chart.get("raw_text") else "",
                f"Image Asset: {chart.get('image_path')}",
            ]
            content = "\n".join(p for p in parts if p)
            all_chunks.append(
                {
                    "document_id": doc_id,
                    "page_number": page_num,
                    "printed_page_number": printed_page,
                    "chunk_index": chunk_idx_on_page,
                    "content": content,
                    "content_type": "CHART",
                    "heading_context": chart.get("title"),
                    "source_coordinates": {"bbox": chart.get("bbox")},
                    "extraction_method": chart.get("extraction_method", "chart_caption_region_ocr"),
                    "confidence": chart.get("confidence"),
                    "token_count": _estimate_tokens(content),
                    "start_char": 0,
                    "end_char": len(content),
                    "content_hash": _sha256_text(content),
                    "metadata": {
                        "file_name": file_name,
                        "chart_id": chart.get("chart_id"),
                        "image_path": chart.get("image_path"),
                        "needs_review": chart.get("needs_review", True),
                    },
                }
            )
            chunk_idx_on_page += 1

        # 4. Embedded Image chunks (skipping tiny icons < 64x64 unless non-decorative).
        for img_rec in page.get("images", []):
            if int(img_rec.get("width", 0)) < 64 or int(img_rec.get("height", 0)) < 64:
                continue
            context_label = (
                f"{active_h1} > {active_h2}".strip(" >")
                if (active_h1 or active_h2)
                else f"Page {page_num}"
            )
            content = (
                f"[Embedded Image | Page {page_num} | Context: {context_label}] "
                f"Format={img_rec.get('format')} Size={img_rec.get('width')}x{img_rec.get('height')} "
                f"ImageID={img_rec.get('image_id')} Storage={img_rec.get('storage_path')}"
            )
            all_chunks.append(
                {
                    "document_id": doc_id,
                    "page_number": page_num,
                    "printed_page_number": printed_page,
                    "chunk_index": chunk_idx_on_page,
                    "content": content,
                    "content_type": "IMAGE",
                    "heading_context": context_label,
                    "source_coordinates": {"bbox": img_rec.get("bbox")},
                    "extraction_method": img_rec.get("extraction_method", "pymupdf_extract_image"),
                    "confidence": img_rec.get("confidence", 100.0),
                    "token_count": _estimate_tokens(content),
                    "start_char": 0,
                    "end_char": len(content),
                    "content_hash": _sha256_text(content),
                    "metadata": {
                        "file_name": file_name,
                        "image_id": img_rec.get("image_id"),
                        "sha256": img_rec.get("sha256"),
                        "storage_path": img_rec.get("storage_path"),
                    },
                }
            )
            chunk_idx_on_page += 1

    return all_chunks
