import type { Prisma } from "@prisma/client";
import prisma from "../config/database.js";
import { ApiError } from "../utils/api-error.js";

export interface PythonExtractionPage {
  page_number: number;
  printed_page_number?: string | null;
  status: "COMPLETED" | "FAILED";
  error?: string | null;
  inspection?: Record<string, unknown> | null;
  classification?: {
    labels?: string[];
    primary_label?: string;
    confidence?: number;
    evidence?: Record<string, unknown>;
  };
  narrative?: {
    extraction_method?: string;
    average_confidence?: number;
    blocks?: Array<{ text?: string; role?: string; bbox?: number[] }>;
    headings?: Array<{ level?: number; text?: string; bbox?: number[] }>;
    paragraphs?: Array<{ text?: string; bbox?: number[] }>;
  } | null;
  tables?: Array<{
    table_id: string;
    page_number: number;
    num_columns: number;
    header_lines?: string[];
    column_boundaries?: number[];
    note_column_band?: number[] | null;
    table_y_bounds?: number[];
    summary?: Record<string, unknown>;
    review_items?: Record<string, unknown>;
    extraction_method?: string;
    rows?: Array<{
      row_number: number;
      y: number;
      description: string;
      notes?: unknown[];
      cells: Record<string, unknown>;
      unassigned_tokens?: unknown[];
      validation?: {
        status?: string;
        issues?: unknown[];
      };
    }>;
  }>;
  charts?: Array<{
    chart_id: string;
    page_number: number;
    title: string;
    bbox: number[];
    axis_labels?: string[];
    legend_items?: string[];
    data_labels?: string[];
    raw_text?: string;
    image_path: string;
    extraction_method: string;
    confidence?: number;
    needs_review?: boolean;
    review_reason?: string;
  }>;
  images?: Array<{
    image_id: string;
    page_number: number;
    bbox: number[];
    format: string;
    width: number;
    height: number;
    sha256: string;
    storage_path: string;
    extraction_method: string;
    confidence?: number;
  }>;
}

export interface PythonExtractionOutput {
  document_metadata: {
    document_id?: string | null;
    file_name: string;
    file_path: string;
    file_sha256: string;
    total_pages: number;
    processed_pages: number;
    failed_pages: number;
    pdf_metadata?: Record<string, unknown>;
  };
  heading_hierarchy?: unknown[];
  pages: PythonExtractionPage[];
  chunks?: Array<{
    page_number: number;
    chunk_index: number;
    content: string;
    content_type: string;
    heading_context?: string | null;
    source_coordinates?: Record<string, unknown> | null;
    extraction_method?: string | null;
    confidence?: number | null;
    token_count?: number | null;
    start_char?: number | null;
    end_char?: number | null;
    content_hash?: string | null;
    metadata?: Record<string, unknown> | null;
  }>;
  warnings?: string[];
  errors?: Array<{ page_number: number; error: string }>;
}

function toJson(value: unknown): Prisma.InputJsonValue {
  return value as Prisma.InputJsonValue;
}

export async function createOrReuseDocumentForAttachment(attachmentId: string) {
  const attachment = await prisma.attachment.findUnique({
    where: { id: attachmentId },
    include: { document: true },
  });

  if (!attachment) {
    throw new ApiError(404, "Attachment record not found.");
  }

  if (attachment.scanStatus !== "CLEAN" || attachment.approvalStatus !== "APPROVED") {
    throw new ApiError(
      403,
      "Only CLEAN and APPROVED attachments can be registered as documents."
    );
  }

  if (!attachment.approvedStoragePath) {
    throw new ApiError(422, "Approved attachment storage path is missing.");
  }

  if (attachment.document) {
    return attachment.document;
  }

  return prisma.document.create({
    data: {
      attachmentId: attachment.id,
      originalName: attachment.originalName,
      storageUrl: attachment.approvedStoragePath,
      fileHash: attachment.fileHash,
      status: "PENDING",
    },
  });
}

export async function persistDocumentExtraction(
  documentId: string,
  extraction: PythonExtractionOutput
) {
  const docMeta = extraction.document_metadata;
  const chunksByPage = new Map<number, NonNullable<PythonExtractionOutput["chunks"]>>();
  for (const chunk of extraction.chunks ?? []) {
    const arr = chunksByPage.get(chunk.page_number) ?? [];
    arr.push(chunk);
    chunksByPage.set(chunk.page_number, arr);
  }

  let savedPages = 0;
  let savedTables = 0;
  let savedCharts = 0;
  let savedImages = 0;
  let upsertedChunks = 0;
  let skippedExistingEmbeddings = 0;

  for (const page of extraction.pages) {
    const narrativeBlocks = page.narrative?.blocks ?? [];
    const plainText = narrativeBlocks
      .map((b) => (b.text ?? "").trim())
      .filter(Boolean)
      .join("\n\n");

    const pageRecord = await prisma.documentPage.upsert({
      where: {
        documentId_pageNumber: {
          documentId,
          pageNumber: page.page_number,
        },
      },
      create: {
        documentId,
        pageNumber: page.page_number,
        printedPageNumber: page.printed_page_number ?? null,
        extractedText: plainText || null,
        classification: page.classification?.labels ?? [],
        classificationConf: page.classification?.confidence ?? null,
        classificationEvidence: page.classification?.evidence
          ? toJson(page.classification.evidence)
          : undefined,
        extractionMethod: page.narrative?.extraction_method ?? null,
        extractionConfidence: page.narrative?.average_confidence ?? null,
        width:
          typeof page.inspection?.width === "number"
            ? page.inspection.width
            : null,
        height:
          typeof page.inspection?.height === "number"
            ? page.inspection.height
            : null,
        rotation:
          typeof page.inspection?.rotation === "number"
            ? page.inspection.rotation
            : null,
        structuredContent: toJson({
          narrative: page.narrative ?? null,
          inspection: page.inspection ?? null,
        }),
        extractionStatus: page.status === "COMPLETED" ? "COMPLETED" : "FAILED",
        extractionError: page.error ?? null,
      },
      update: {
        printedPageNumber: page.printed_page_number ?? null,
        extractedText: plainText || null,
        classification: page.classification?.labels ?? [],
        classificationConf: page.classification?.confidence ?? null,
        classificationEvidence: page.classification?.evidence
          ? toJson(page.classification.evidence)
          : undefined,
        extractionMethod: page.narrative?.extraction_method ?? null,
        extractionConfidence: page.narrative?.average_confidence ?? null,
        width:
          typeof page.inspection?.width === "number"
            ? page.inspection.width
            : null,
        height:
          typeof page.inspection?.height === "number"
            ? page.inspection.height
            : null,
        rotation:
          typeof page.inspection?.rotation === "number"
            ? page.inspection.rotation
            : null,
        structuredContent: toJson({
          narrative: page.narrative ?? null,
          inspection: page.inspection ?? null,
        }),
        extractionStatus: page.status === "COMPLETED" ? "COMPLETED" : "FAILED",
        extractionError: page.error ?? null,
      },
    });
    savedPages += 1;

    // Persist financial tables + logical rows idempotently.
    for (const table of page.tables ?? []) {
      const tableRecord = await prisma.extractedTable.upsert({
        where: {
          documentPageId_tableKey: {
            documentPageId: pageRecord.id,
            tableKey: table.table_id,
          },
        },
        create: {
          documentId,
          documentPageId: pageRecord.id,
          tableKey: table.table_id,
          pageNumber: table.page_number,
          numColumns: table.num_columns,
          headerLines: table.header_lines ? toJson(table.header_lines) : undefined,
          columnBoundaries: table.column_boundaries
            ? toJson(table.column_boundaries)
            : undefined,
          noteColumnBand: table.note_column_band
            ? toJson(table.note_column_band)
            : undefined,
          tableYBounds: table.table_y_bounds
            ? toJson(table.table_y_bounds)
            : undefined,
          summary: table.summary ? toJson(table.summary) : undefined,
          reviewItems: table.review_items ? toJson(table.review_items) : undefined,
          extractionMethod: table.extraction_method || "financial_table_pipeline",
        },
        update: {
          numColumns: table.num_columns,
          headerLines: table.header_lines ? toJson(table.header_lines) : undefined,
          columnBoundaries: table.column_boundaries
            ? toJson(table.column_boundaries)
            : undefined,
          noteColumnBand: table.note_column_band
            ? toJson(table.note_column_band)
            : undefined,
          tableYBounds: table.table_y_bounds
            ? toJson(table.table_y_bounds)
            : undefined,
          summary: table.summary ? toJson(table.summary) : undefined,
          reviewItems: table.review_items ? toJson(table.review_items) : undefined,
        },
      });
      savedTables += 1;

      const rowNumbers: number[] = [];
      for (const row of table.rows ?? []) {
        rowNumbers.push(row.row_number);
        await prisma.extractedTableRow.upsert({
          where: {
            tableId_rowNumber: {
              tableId: tableRecord.id,
              rowNumber: row.row_number,
            },
          },
          create: {
            tableId: tableRecord.id,
            rowNumber: row.row_number,
            yCoord: Math.round(row.y),
            description: row.description,
            notes: row.notes ? toJson(row.notes) : undefined,
            cells: toJson(row.cells),
            unassignedTokens: row.unassigned_tokens
              ? toJson(row.unassigned_tokens)
              : undefined,
            validationStatus: row.validation?.status || "REVIEW_REQUIRED",
            validationIssues: row.validation?.issues
              ? toJson(row.validation.issues)
              : undefined,
          },
          update: {
            yCoord: Math.round(row.y),
            description: row.description,
            notes: row.notes ? toJson(row.notes) : undefined,
            cells: toJson(row.cells),
            unassignedTokens: row.unassigned_tokens
              ? toJson(row.unassigned_tokens)
              : undefined,
            validationStatus: row.validation?.status || "REVIEW_REQUIRED",
            validationIssues: row.validation?.issues
              ? toJson(row.validation.issues)
              : undefined,
          },
        });
      }
      if (rowNumbers.length > 0) {
        await prisma.extractedTableRow.deleteMany({
          where: {
            tableId: tableRecord.id,
            rowNumber: { notIn: rowNumbers },
          },
        });
      }
    }

    // Persist charts idempotently.
    for (const chart of page.charts ?? []) {
      await prisma.extractedChart.upsert({
        where: {
          documentPageId_chartKey: {
            documentPageId: pageRecord.id,
            chartKey: chart.chart_id,
          },
        },
        create: {
          documentId,
          documentPageId: pageRecord.id,
          chartKey: chart.chart_id,
          pageNumber: chart.page_number,
          title: chart.title,
          bbox: toJson(chart.bbox),
          axisLabels: chart.axis_labels ? toJson(chart.axis_labels) : undefined,
          legendItems: chart.legend_items ? toJson(chart.legend_items) : undefined,
          dataLabels: chart.data_labels ? toJson(chart.data_labels) : undefined,
          rawText: chart.raw_text ?? null,
          imagePath: chart.image_path,
          extractionMethod: chart.extraction_method,
          confidence: chart.confidence ?? null,
          needsReview: chart.needs_review ?? true,
          reviewReason: chart.review_reason ?? null,
        },
        update: {
          title: chart.title,
          bbox: toJson(chart.bbox),
          axisLabels: chart.axis_labels ? toJson(chart.axis_labels) : undefined,
          legendItems: chart.legend_items ? toJson(chart.legend_items) : undefined,
          dataLabels: chart.data_labels ? toJson(chart.data_labels) : undefined,
          rawText: chart.raw_text ?? null,
          imagePath: chart.image_path,
          confidence: chart.confidence ?? null,
          needsReview: chart.needs_review ?? true,
          reviewReason: chart.review_reason ?? null,
        },
      });
      savedCharts += 1;
    }

    // Persist embedded images idempotently.
    for (const img of page.images ?? []) {
      await prisma.extractedImage.upsert({
        where: {
          documentPageId_imageKey: {
            documentPageId: pageRecord.id,
            imageKey: img.image_id,
          },
        },
        create: {
          documentId,
          documentPageId: pageRecord.id,
          imageKey: img.image_id,
          pageNumber: img.page_number,
          bbox: toJson(img.bbox),
          format: img.format,
          width: img.width,
          height: img.height,
          sha256: img.sha256,
          storagePath: img.storage_path,
          extractionMethod: img.extraction_method,
          confidence: img.confidence ?? 100.0,
        },
        update: {
          bbox: toJson(img.bbox),
          storagePath: img.storage_path,
        },
      });
      savedImages += 1;
    }

    // Persist semantic chunks preserving existing embeddings when contentHash is unchanged.
    const pageChunks = chunksByPage.get(page.page_number) ?? [];
    const chunkIndexes: number[] = [];
    for (const ch of pageChunks) {
      chunkIndexes.push(ch.chunk_index);
      const existing = await prisma.documentChunk.findUnique({
        where: {
          documentPageId_chunkIndex: {
            documentPageId: pageRecord.id,
            chunkIndex: ch.chunk_index,
          },
        },
      });

      const unchangedWithEmbedding =
        existing &&
        existing.contentHash &&
        ch.content_hash &&
        existing.contentHash === ch.content_hash &&
        existing.embeddingStatus === "COMPLETED";

      if (unchangedWithEmbedding) {
        skippedExistingEmbeddings += 1;
        await prisma.documentChunk.update({
          where: { id: existing.id },
          data: {
            headingContext: ch.heading_context ?? null,
            sourceCoordinates: ch.source_coordinates
              ? toJson(ch.source_coordinates)
              : undefined,
            metadata: ch.metadata ? toJson(ch.metadata) : undefined,
          },
        });
      } else if (existing) {
        await prisma.documentChunk.update({
          where: { id: existing.id },
          data: {
            content: ch.content,
            contentType: ch.content_type,
            headingContext: ch.heading_context ?? null,
            sourceCoordinates: ch.source_coordinates
              ? toJson(ch.source_coordinates)
              : undefined,
            extractionMethod: ch.extraction_method ?? null,
            confidence: ch.confidence ?? null,
            metadata: ch.metadata ? toJson(ch.metadata) : undefined,
            contentHash: ch.content_hash ?? null,
            tokenCount: ch.token_count ?? null,
            startChar: ch.start_char ?? null,
            endChar: ch.end_char ?? null,
            embeddingStatus: "PENDING",
          },
        });
      } else {
        await prisma.documentChunk.create({
          data: {
            documentPageId: pageRecord.id,
            chunkIndex: ch.chunk_index,
            content: ch.content,
            contentType: ch.content_type,
            headingContext: ch.heading_context ?? null,
            sourceCoordinates: ch.source_coordinates
              ? toJson(ch.source_coordinates)
              : undefined,
            extractionMethod: ch.extraction_method ?? null,
            confidence: ch.confidence ?? null,
            metadata: ch.metadata ? toJson(ch.metadata) : undefined,
            contentHash: ch.content_hash ?? null,
            tokenCount: ch.token_count ?? null,
            startChar: ch.start_char ?? null,
            endChar: ch.end_char ?? null,
            embeddingStatus: "PENDING",
          },
        });
      }
      upsertedChunks += 1;
    }

    if (chunkIndexes.length > 0) {
      await prisma.documentChunk.deleteMany({
        where: {
          documentPageId: pageRecord.id,
          chunkIndex: { notIn: chunkIndexes },
        },
      });
    }
  }

  const finalStatus =
    docMeta.processed_pages > 0 ? "COMPLETED" : "FAILED";

  await prisma.document.update({
    where: { id: documentId },
    data: {
      pageCount: docMeta.total_pages,
      status: finalStatus,
      processedAt: new Date(),
      processingError:
        extraction.errors && extraction.errors.length > 0
          ? JSON.stringify(extraction.errors)
          : null,
      metadata: toJson({
        pdfMetadata: docMeta.pdf_metadata ?? {},
        headingHierarchy: extraction.heading_hierarchy ?? [],
        warnings: extraction.warnings ?? [],
        errors: extraction.errors ?? [],
      }),
    },
  });

  return {
    documentId,
    status: finalStatus,
    savedPages,
    savedTables,
    savedCharts,
    savedImages,
    upsertedChunks,
    skippedExistingEmbeddings,
  };
}
