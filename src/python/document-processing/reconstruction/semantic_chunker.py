"""Semantic chunking with sentence-aware splitting, table token budgeting, and provenance validation."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Sequence


DEFAULT_MAX_NARRATIVE_CHARS = 1100
DEFAULT_MIN_NARRATIVE_CHARS = 160
DEFAULT_SMALL_CHUNK_WARN_CHARS = 40
DEFAULT_MAX_TABLE_ROWS_PER_CHUNK = 20
DEFAULT_MAX_TABLE_CHARS = 4200
DEFAULT_MAX_CHUNK_TOKEN_BUDGET = 1600

PROTECTED_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "no",
        "nos",
        "ref",
        "refs",
        "fig",
        "figs",
        "eq",
        "vol",
        "rev",
        "est",
        "ltd",
        "inc",
        "co",
        "corp",
        "plc",
        "etc",
        "vs",
        "approx",
        "p",
        "pp",
        "jan",
        "feb",
        "mar",
        "apr",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "e.g",
        "i.e",
        "u.k",
        "u.s",
        "h.m",
    }
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _estimate_tokens(text: str) -> int:
    """Conservative token estimator guarding against punctuation/numeric BPE expansion."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(
        1,
        round(len(stripped.split()) * 1.35),
        math.ceil(len(stripped) / 3.4),
    )


def split_sentences_deterministic(text: str) -> list[str]:
    """Split prose into sentences while protecting abbreviations, decimals, and parentheses."""
    clean = text.strip()
    if not clean:
        return []

    spans: list[tuple[int, int]] = []
    n = len(clean)
    paren_depth = 0
    start = 0
    idx = 0

    while idx < n:
        ch = clean[idx]
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1

        if ch in ".?!" and paren_depth == 0:
            # Protect decimal/dotted numbers such as 12.2 or 1,250.50
            if ch == "." and idx > 0 and idx + 1 < n and clean[idx - 1].isdigit() and clean[idx + 1].isdigit():
                idx += 1
                continue
            # Protect multi-period abbreviations (e.g., U.K., e.g.)
            if ch == "." and idx + 2 < n and clean[idx + 1].isalpha() and clean[idx + 2] == ".":
                idx += 1
                continue

            # Look back at trailing word immediately preceding '.'
            is_protected_abbr = False
            if ch == ".":
                back = idx - 1
                while back >= start and (clean[back].isalpha() or clean[back] == "."):
                    back -= 1
                word_before = clean[back + 1 : idx].lower().strip(".")
                if word_before in PROTECTED_ABBREVIATIONS or (
                    len(word_before) == 1 and word_before.isalpha()
                ):
                    is_protected_abbr = True

            if not is_protected_abbr:
                end_punct = idx + 1
                while end_punct < n and clean[end_punct] in "\"')]}":
                    end_punct += 1
                # Confirm whitespace followed by start of a new sentence
                ws = end_punct
                while ws < n and clean[ws].isspace():
                    ws += 1
                if end_punct < n and ws > end_punct and ws < n:
                    next_ch = clean[ws]
                    if next_ch.isupper() or next_ch.isdigit() or next_ch in "\"'([":
                        spans.append((start, end_punct))
                        start = ws
                        idx = ws
                        continue
        idx += 1

    if start < n:
        spans.append((start, n))

    sentences = [clean[s:e].strip() for s, e in spans if clean[s:e].strip()]
    return sentences if sentences else [clean]


def _split_oversized_sentence(sentence: str, max_chars: int) -> list[str]:
    """Fallback whitespace splitter only when a single unpunctuated unit exceeds max_chars."""
    clean = sentence.strip()
    if len(clean) <= max_chars:
        return [clean] if clean else []

    pieces: list[str] = []
    pos = 0
    while pos < len(clean):
        limit = min(len(clean), pos + max_chars)
        if limit == len(clean):
            part = clean[pos:limit].strip()
            if part:
                pieces.append(part)
            break
        split_at = clean.rfind(" ", pos + max(1, max_chars // 2), limit)
        if split_at <= pos:
            split_at = limit
        part = clean[pos:split_at].strip()
        if part:
            pieces.append(part)
        pos = split_at
        while pos < len(clean) and clean[pos].isspace():
            pos += 1
    return pieces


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


def validate_chunks(
    chunks: Sequence[dict[str, Any]] | list[dict[str, Any]],
    *,
    expected_document_id: str | None = None,
    min_narrative_chars: int = DEFAULT_SMALL_CHUNK_WARN_CHARS,
    max_chunk_chars: int = DEFAULT_MAX_TABLE_CHARS,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKEN_BUDGET,
) -> dict[str, Any]:
    """Validate chunk structure, token budget, duplicates, and provenance without altering content."""
    warnings: list[dict[str, Any]] = []
    seen_page_hashes: dict[tuple[Any, str], int] = {}
    counts_by_code: dict[str, int] = {}

    def _record(chunk_ref: dict[str, Any], code: str, message: str) -> None:
        counts_by_code[code] = counts_by_code.get(code, 0) + 1
        item = {
            "page_number": chunk_ref.get("page_number"),
            "chunk_index": chunk_ref.get("chunk_index"),
            "content_type": chunk_ref.get("content_type"),
            "code": code,
            "message": message,
        }
        warnings.append(item)
        meta = chunk_ref.setdefault("metadata", {})
        meta.setdefault("validation_warnings", []).append(code)

    for chunk in chunks:
        content = str(chunk.get("content") or "")
        stripped = content.strip()
        ctype = str(chunk.get("content_type") or "")
        page_num = chunk.get("page_number")
        meta = chunk.get("metadata") or {}
        coords = chunk.get("source_coordinates") or {}

        if not stripped:
            _record(chunk, "EMPTY_CHUNK", "Chunk content is empty or whitespace-only.")
            continue

        if expected_document_id is not None and not (
            chunk.get("document_id") or meta.get("document_id")
        ):
            _record(chunk, "MISSING_DOCUMENT_ID", "Chunk is missing document_id provenance.")

        if not isinstance(page_num, int) or page_num < 1:
            _record(chunk, "MISSING_PAGE_NUMBER", "Chunk has missing or invalid page_number.")

        has_coords = bool(coords.get("bbox") or coords.get("bboxes"))
        if not has_coords:
            _record(chunk, "MISSING_COORDINATES", "Chunk lacks source bbox/bboxes coordinates.")

        # Detect duplicates strictly within the same page (preserve cross-page repeated boilerplate).
        chash = str(chunk.get("content_hash") or _sha256_text(stripped))
        page_hash_key = (page_num, chash)
        if page_hash_key in seen_page_hashes:
            _record(
                chunk,
                "DUPLICATE_CONTENT",
                f"Duplicate content hash on page {page_num} (matches chunk_index={seen_page_hashes[page_hash_key]}).",
            )
        else:
            seen_page_hashes[page_hash_key] = chunk.get("chunk_index", -1)

        tok_est = int(chunk.get("token_count") or _estimate_tokens(stripped))
        if len(stripped) > max_chunk_chars or tok_est > max_chunk_tokens:
            _record(
                chunk,
                "OVERSIZED_CHUNK",
                f"Chunk exceeds budget (chars={len(stripped)}/{max_chunk_chars}, tokens={tok_est}/{max_chunk_tokens}).",
            )

        if ctype == "NARRATIVE":
            body_only = re.sub(r"^\[Section:\s*[^\]]*\]\n?", "", stripped).strip()
            if len(body_only) < min_narrative_chars:
                _record(
                    chunk,
                    "TOO_SMALL",
                    f"Narrative body is very short ({len(body_only)} chars < {min_narrative_chars}).",
                )

        if ctype == "FINANCIAL_TABLE":
            if not meta.get("table_id"):
                _record(chunk, "MISSING_TABLE_ID", "Table chunk is missing metadata.table_id.")
            row_range = meta.get("row_range")
            if (
                not isinstance(row_range, list)
                or len(row_range) != 2
                or int(meta.get("num_columns") or 0) < 1
                or "Rows " not in stripped
            ):
                _record(chunk, "MALFORMED_TABLE_SLICE", "Table chunk is missing valid row_range, num_columns, or row data.")

    return {
        "total_chunks": len(chunks),
        "valid_chunks": sum(
            1 for c in chunks if not (c.get("metadata") or {}).get("validation_warnings")
        ),
        "flagged_chunks": sum(
            1 for c in chunks if (c.get("metadata") or {}).get("validation_warnings")
        ),
        "warning_count": len(warnings),
        "counts_by_code": counts_by_code,
        "warnings": warnings,
    }


def _build_page_extracted_text_index(
    nar_blocks: list[dict[str, Any]],
) -> tuple[str, list[tuple[int, int, dict[str, Any]]]]:
    """Build canonical DocumentPage.extractedText string and (start, end, block) index."""
    parts: list[str] = []
    spans: list[tuple[int, int, dict[str, Any]]] = []
    cursor = 0
    for blk in nar_blocks:
        txt = str(blk.get("text", "")).strip()
        if not txt:
            continue
        if parts:
            cursor += 2  # Matches "\n\n" join in document.repository.ts
        start = cursor
        end = start + len(txt)
        parts.append(txt)
        spans.append((start, end, blk))
        cursor = end
    return "\n\n".join(parts), spans


def chunk_reconstructed_document(
    document_result: dict[str, Any],
    *,
    max_narrative_chars: int = DEFAULT_MAX_NARRATIVE_CHARS,
    min_narrative_chars: int = DEFAULT_MIN_NARRATIVE_CHARS,
    max_table_rows_per_chunk: int = DEFAULT_MAX_TABLE_ROWS_PER_CHUNK,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
) -> list[dict[str, Any]]:
    """Build typed, provenance-complete chunks bounded safely for embedding models."""
    doc_meta = document_result.get("document_metadata", {})
    doc_id = doc_meta.get("document_id")
    email_id = doc_meta.get("email_id")
    attachment_id = doc_meta.get("attachment_id")
    file_name = doc_meta.get("file_name", "unknown.pdf")
    all_chunks: list[dict[str, Any]] = []

    active_h1 = ""
    active_h2 = ""
    section_first_page: dict[str, int] = {}

    def _base_provenance_meta(page_num: int, printed_page: Any, extra: dict[str, Any]) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "file_name": file_name,
            "page_number": page_num,
            "page_range": [page_num, page_num],
            "printed_page_number": printed_page,
        }
        if doc_id is not None:
            meta["document_id"] = doc_id
        if email_id is not None:
            meta["email_id"] = email_id
        if attachment_id is not None:
            meta["attachment_id"] = attachment_id
        meta.update(extra)
        return meta

    for page in document_result.get("pages", []):
        if page.get("status") != "COMPLETED":
            continue

        page_num = int(page["page_number"])
        printed_page = page.get("printed_page_number")
        chunk_idx_on_page = 0

        # 1. Narrative semantic chunks (sentence-aware + within-section small-fragment coalescing).
        narrative = page.get("narrative") or {}
        nar_method = narrative.get("extraction_method", "unknown")
        nar_blocks = narrative.get("blocks", [])
        page_extracted_text, block_spans = _build_page_extracted_text_index(nar_blocks)

        page_narrative_chunks: list[dict[str, Any]] = []
        buffer_pieces: list[dict[str, Any]] = []
        buffer_heading = ""

        def _make_narrative_chunk(
            pieces: list[dict[str, Any]],
            heading: str,
            chunk_index: int,
        ) -> dict[str, Any]:
            body = "\n\n".join(p["text"] for p in pieces).strip()
            prefix = f"[Section: {heading}]\n" if heading else ""
            content = f"{prefix}{body}"
            bboxes = [p["bbox"] for p in pieces if p.get("bbox")]
            confs = [float(p["confidence"]) for p in pieces if p.get("confidence") is not None]
            avg_conf = (
                round(sum(confs) / len(confs), 2)
                if confs
                else narrative.get("average_confidence")
            )

            # Determine genuine page_extracted_text span when contiguous/monotonic.
            valid_spans = [
                (p["start_char"], p["end_char"])
                for p in pieces
                if p.get("start_char") is not None and p.get("end_char") is not None
            ]
            if valid_spans and len(valid_spans) == len(pieces):
                span_start = valid_spans[0][0]
                span_end = valid_spans[-1][1]
                offsets_basis = "document_page_extracted_text"
            else:
                span_start = None
                span_end = None
                offsets_basis = "unavailable"

            sec_start_page = section_first_page.get(heading, page_num) if heading else page_num
            return {
                "document_id": doc_id,
                "page_number": page_num,
                "printed_page_number": printed_page,
                "chunk_index": chunk_index,
                "content": content,
                "content_type": "NARRATIVE",
                "heading_context": heading or None,
                "source_coordinates": {"bboxes": bboxes},
                "extraction_method": nar_method,
                "confidence": avg_conf,
                "token_count": _estimate_tokens(content),
                "start_char": span_start,
                "end_char": span_end,
                "content_hash": _sha256_text(content),
                "metadata": _base_provenance_meta(
                    page_num,
                    printed_page,
                    {
                        "section_start_page": sec_start_page,
                        "offsets_basis": offsets_basis,
                    },
                ),
                "_pieces": pieces,
                "_body": body,
            }

        def _flush_narrative() -> None:
            nonlocal chunk_idx_on_page, buffer_pieces
            if not buffer_pieces:
                return

            body = "\n\n".join(p["text"] for p in buffer_pieces).strip()
            if not body:
                buffer_pieces = []
                return

            # Coalesce tiny trailing fragments into previous chunk ONLY on same page & exact same section.
            if (
                len(body) < min_narrative_chars
                and page_narrative_chunks
                and (page_narrative_chunks[-1]["heading_context"] or "") == buffer_heading
            ):
                prev = page_narrative_chunks[-1]
                combined_body_len = len(prev["_body"]) + 2 + len(body)
                if combined_body_len <= max_narrative_chars:
                    merged_pieces = prev["_pieces"] + buffer_pieces
                    updated = _make_narrative_chunk(
                        merged_pieces,
                        buffer_heading,
                        prev["chunk_index"],
                    )
                    page_narrative_chunks[-1] = updated
                    buffer_pieces = []
                    return

            chunk_obj = _make_narrative_chunk(buffer_pieces, buffer_heading, chunk_idx_on_page)
            page_narrative_chunks.append(chunk_obj)
            chunk_idx_on_page += 1
            buffer_pieces = []

        for blk_start, blk_end, blk in block_spans:
            role = blk.get("role")
            text = str(blk.get("text", "")).strip()
            if not text or role in {"footer", "running_header"}:
                continue

            if role == "heading":
                _flush_narrative()
                active_h1 = text
                active_h2 = ""
                section_first_page.setdefault(active_h1, page_num)
                buffer_heading = active_h1
                continue

            if role == "subheading":
                _flush_narrative()
                active_h2 = text
                combined_sec = f"{active_h1} > {active_h2}" if active_h1 else active_h2
                section_first_page.setdefault(combined_sec, page_num)
                buffer_heading = combined_sec
                continue

            current_heading = (
                f"{active_h1} > {active_h2}"
                if active_h1 and active_h2
                else (active_h1 or active_h2)
            )
            if current_heading:
                section_first_page.setdefault(current_heading, page_num)

            # Build sentence-level pieces with accurate page_extracted_text offsets.
            raw_sentences = (
                split_sentences_deterministic(text)
                if len(text) > max_narrative_chars
                else [text]
            )
            unit_texts: list[str] = []
            for sent in raw_sentences:
                if len(sent) > max_narrative_chars:
                    unit_texts.extend(_split_oversized_sentence(sent, max_narrative_chars))
                else:
                    unit_texts.append(sent)

            search_from = blk_start
            for unit_txt in unit_texts:
                found_at = page_extracted_text.find(unit_txt, search_from, blk_end + 1)
                if found_at != -1:
                    u_start: int | None = found_at
                    u_end: int | None = found_at + len(unit_txt)
                    search_from = u_end
                else:
                    u_start = None
                    u_end = None

                if buffer_pieces and buffer_heading != current_heading:
                    _flush_narrative()

                projected_len = sum(len(p["text"]) for p in buffer_pieces) + (
                    2 * len(buffer_pieces)
                ) + len(unit_txt)
                if buffer_pieces and projected_len > max_narrative_chars:
                    _flush_narrative()

                buffer_heading = current_heading
                buffer_pieces.append(
                    {
                        "text": unit_txt,
                        "bbox": blk.get("bbox"),
                        "confidence": blk.get("confidence"),
                        "start_char": u_start,
                        "end_char": u_end,
                    }
                )

        _flush_narrative()
        for ch_obj in page_narrative_chunks:
            ch_obj.pop("_pieces", None)
            ch_obj.pop("_body", None)
            all_chunks.append(ch_obj)

        # Keep card metrics as compact, directly retrievable visual evidence. Their
        # captions, units, period, page, bbox, confidence and OCR provenance stay linked.
        visual_kpis = (
            (page.get("classification") or {}).get("evidence", {}).get("infographic", {}).get("kpis", [])
        )
        for kpi in visual_kpis:
            label = str(kpi.get("metric_label") or "Unlabeled metric").strip()
            value = str(kpi.get("value") or "").strip()
            if not value:
                continue
            unit = str(kpi.get("unit") or "").strip()
            period = str(kpi.get("reporting_period") or "").strip()
            content = (
                f"[Infographic KPI | Page {page_num}] Metric: {label}; Value: {value}"
                + (f"; Unit: {unit}" if unit else "")
                + (f"; Reporting period: {period}" if period else "")
            )
            bbox = kpi.get("bbox")
            all_chunks.append({
                "document_id": doc_id,
                "page_number": page_num,
                "printed_page_number": printed_page,
                "chunk_index": chunk_idx_on_page,
                "content": content,
                "content_type": "INFOGRAPHIC",
                "heading_context": label,
                "source_coordinates": {"bbox": bbox},
                "extraction_method": kpi.get("extraction_method", "visual_kpi_extraction"),
                "confidence": kpi.get("ocr_confidence"),
                "token_count": _estimate_tokens(content),
                "start_char": None,
                "end_char": None,
                "content_hash": _sha256_text(content),
                "metadata": _base_provenance_meta(
                    page_num,
                    printed_page,
                    {"metric_label": label, "value": value, "unit": unit or None,
                     "reporting_period": period or None,
                     "visual_evidence": True,
                     "offsets_basis": "structured_visual_evidence"},
                ),
            })
            chunk_idx_on_page += 1

        # 2. Financial & general table chunks respecting both row limit and character/token budget.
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

            # Slice table rows dynamically under BOTH row count and character budget caps.
            row_slices: list[tuple[list[dict[str, Any]], list[str]]] = []
            cur_rows: list[dict[str, Any]] = []
            cur_lines: list[str] = []
            cur_lines_len = 0

            for r in rows:
                rline = _format_table_row_line(
                    r,
                    num_cols,
                    column_labels,
                    table_type=table_type,
                )
                row_range_est = f"\nRows {cur_rows[0]['row_number'] if cur_rows else r['row_number']}..{r['row_number']}:\n"
                projected_total = (
                    len(header_block)
                    + len(row_range_est)
                    + cur_lines_len
                    + (1 if cur_lines else 0)
                    + len(rline)
                )
                if cur_rows and (
                    len(cur_rows) >= max_table_rows_per_chunk
                    or projected_total > max_table_chars
                ):
                    row_slices.append((cur_rows, cur_lines))
                    cur_rows = [r]
                    cur_lines = [rline]
                    cur_lines_len = len(rline)
                else:
                    cur_rows.append(r)
                    cur_lines.append(rline)
                    cur_lines_len += len(rline) + (1 if len(cur_lines) > 1 else 0)
            if cur_rows:
                row_slices.append((cur_rows, cur_lines))

            for row_slice, row_lines in row_slices:
                content = (
                    f"{header_block}\nRows {row_slice[0]['row_number']}..{row_slice[-1]['row_number']}:\n"
                    + "\n".join(row_lines)
                )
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
                        "start_char": None,
                        "end_char": None,
                        "content_hash": _sha256_text(content),
                        "metadata": _base_provenance_meta(
                            page_num,
                            printed_page,
                            {
                                "table_id": table.get("table_id"),
                                "table_type": table_type,
                                "num_columns": num_cols,
                                "row_range": [row_slice[0]["row_number"], row_slice[-1]["row_number"]],
                                "note_count": sum(len(r.get("notes", [])) for r in row_slice),
                                "offsets_basis": "structured_synthesis_not_in_extracted_text",
                            },
                        ),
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
                    "start_char": None,
                    "end_char": None,
                    "content_hash": _sha256_text(content),
                    "metadata": _base_provenance_meta(
                        page_num,
                        printed_page,
                        {
                            "chart_id": chart.get("chart_id"),
                            "image_path": chart.get("image_path"),
                            "needs_review": chart.get("needs_review", True),
                            "offsets_basis": "structured_synthesis_not_in_extracted_text",
                        },
                    ),
                }
            )
            chunk_idx_on_page += 1

        # 4. Embedded Image chunks (skipping tiny icons < 64x64).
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
                    "start_char": None,
                    "end_char": None,
                    "content_hash": _sha256_text(content),
                    "metadata": _base_provenance_meta(
                        page_num,
                        printed_page,
                        {
                            "image_id": img_rec.get("image_id"),
                            "sha256": img_rec.get("sha256"),
                            "storage_path": img_rec.get("storage_path"),
                            "offsets_basis": "structured_synthesis_not_in_extracted_text",
                        },
                    ),
                }
            )
            chunk_idx_on_page += 1

    return all_chunks
