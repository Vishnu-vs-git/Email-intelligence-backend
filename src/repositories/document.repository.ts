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
    routing?: Record<string, unknown>;
    evidence?: Record<string, unknown>;
  };
  routing?: Record<string, unknown> | null;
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
    email_id?: string | null;
    attachment_id?: string | null;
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

export interface LinkedDocumentResult {
  document: Awaited<ReturnType<typeof prisma.document.findUniqueOrThrow>>;
  createdNew: boolean;
  linkedExisting: boolean;
}

/**
 * Links an approved PDF attachment to an existing Document matching (tenantId, ownerId, fileHash)
 * or creates a new canonical Document inside an advisory-locked PostgreSQL transaction.
 */
export async function linkOrCreateDocumentForAttachment(
  attachmentId: string
): Promise<LinkedDocumentResult> {
  const precheck = await prisma.attachment.findUnique({
    where: { id: attachmentId },
    select: {
      id: true,
      tenantId: true,
      ownerId: true,
      fileHash: true,
      scanStatus: true,
      approvalStatus: true,
      isPdf: true,
      approvedStoragePath: true,
    },
  });

  if (!precheck) {
    throw new ApiError(404, "Attachment record not found.");
  }
  if (precheck.scanStatus !== "CLEAN" || precheck.approvalStatus !== "APPROVED") {
    throw new ApiError(
      403,
      "Only CLEAN and APPROVED attachments can be registered as documents."
    );
  }
  if (!precheck.isPdf) {
    throw new ApiError(422, "Only verified PDF attachments can be registered as documents.");
  }
  if (!precheck.approvedStoragePath) {
    throw new ApiError(422, "Approved attachment storage path is missing.");
  }

  return prisma.$transaction(async (tx) => {
    await tx.$executeRawUnsafe(
      `SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))`,
      `${precheck.tenantId}:${precheck.ownerId}`,
      precheck.fileHash
    );

    const lockedAttRows = await tx.$queryRawUnsafe<
      Array<{
        id: string;
        tenantId: string;
        ownerId: string;
        originalName: string;
        fileHash: string;
        approvedStoragePath: string | null;
        documentId: string | null;
        scanStatus: string;
        approvalStatus: string;
        isPdf: boolean;
      }>
    >(
      `SELECT id::text, "tenantId", "ownerId", "originalName", "fileHash", "approvedStoragePath",
              "documentId"::text, "scanStatus"::text, "approvalStatus"::text, "isPdf"
       FROM "Attachment"
       WHERE id = $1::uuid FOR UPDATE`,
      attachmentId
    );

    if (lockedAttRows.length === 0) {
      throw new ApiError(404, "Attachment record not found.");
    }
    const att = lockedAttRows[0];

    if (att.scanStatus !== "CLEAN" || att.approvalStatus !== "APPROVED" || !att.isPdf) {
      throw new ApiError(403, "Attachment is not eligible for document registration.");
    }
    if (!att.approvedStoragePath) {
      throw new ApiError(422, "Approved attachment storage path is missing.");
    }

    if (att.documentId) {
      const existingById = await tx.document.findUnique({
        where: { id: att.documentId },
      });
      if (existingById) {
        return {
          document: existingById,
          createdNew: false,
          linkedExisting: true,
        };
      }
    }

    const existingDocRows = await tx.$queryRawUnsafe<Array<{ id: string }>>(
      `SELECT id::text FROM "Document" WHERE "tenantId" = $1 AND "ownerId" = $2 AND "fileHash" = $3 FOR UPDATE`,
      att.tenantId,
      att.ownerId,
      att.fileHash
    );

    if (existingDocRows.length > 0) {
      const existingDoc = await tx.document.findUniqueOrThrow({
        where: { id: existingDocRows[0].id },
      });
      await tx.attachment.update({
        where: { id: att.id },
        data: {
          documentId: existingDoc.id,
          documentTenantId: existingDoc.tenantId,
          documentOwnerId: existingDoc.ownerId,
        },
      });
      return {
        document: existingDoc,
        createdNew: false,
        linkedExisting: true,
      };
    }

    const createdDoc = await tx.document.create({
      data: {
        tenantId: att.tenantId,
        ownerId: att.ownerId,
        attachmentId: att.id,
        attachmentTenantId: att.tenantId,
        attachmentOwnerId: att.ownerId,
        originalName: att.originalName,
        storageUrl: att.approvedStoragePath,
        fileHash: att.fileHash,
        status: "PENDING",
      },
    });

    await tx.attachment.update({
      where: { id: att.id },
      data: {
        documentId: createdDoc.id,
        documentTenantId: createdDoc.tenantId,
        documentOwnerId: createdDoc.ownerId,
      },
    });

    return {
      document: createdDoc,
      createdNew: true,
      linkedExisting: false,
    };
  });
}

export async function createOrReuseDocumentForAttachment(attachmentId: string) {
  const { document } = await linkOrCreateDocumentForAttachment(attachmentId);
  return document;
}

/**
 * Safely deletes an email inside its ownership scope while locking affected Documents
 * so shared documents referenced by other emails/attachments are preserved and only
 * true orphan documents (0 remaining attachment references) are removed.
 */
export async function deleteEmailSafely(
  emailId: string,
  actor: { tenantId: string; ownerId: string }
): Promise<{
  emailId: string;
  deletedEmail: boolean;
  retainedDocumentIds: string[];
  deletedOrphanDocumentIds: string[];
}> {
  return prisma.$transaction(async (tx) => {
    const targetEmail = await tx.email.findFirst({
      where: { id: emailId, tenantId: actor.tenantId, ownerId: actor.ownerId },
      select: { id: true },
    });
    if (!targetEmail) {
      throw new ApiError(404, "Email record not found in your scope.");
    }

    const refs = await tx.$queryRawUnsafe<
      Array<{ documentId: string; fileHash: string; tenantId: string; ownerId: string }>
    >(
      `SELECT DISTINCT a."documentId"::text AS "documentId", d."fileHash", d."tenantId", d."ownerId"
       FROM "Attachment" a
       JOIN "Document" d ON d.id = a."documentId"
       WHERE a."emailId" = $1::uuid AND a."tenantId" = $2 AND a."ownerId" = $3 AND a."documentId" IS NOT NULL
       ORDER BY d."fileHash" ASC`,
      emailId,
      actor.tenantId,
      actor.ownerId
    );

    for (const ref of refs) {
      await tx.$executeRawUnsafe(
        `SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))`,
        `${ref.tenantId}:${ref.ownerId}`,
        ref.fileHash
      );
    }

    await tx.email.delete({ where: { id: emailId } });

    const retainedDocumentIds: string[] = [];
    const deletedOrphanDocumentIds: string[] = [];

    for (const ref of refs) {
      const lockedDocs = await tx.$queryRawUnsafe<
        Array<{ id: string; attachmentId: string | null }>
      >(
        `SELECT id::text, "attachmentId"::text FROM "Document" WHERE id = $1::uuid FOR UPDATE`,
        ref.documentId
      );
      if (lockedDocs.length === 0) continue;

      const remainingCount = await tx.attachment.count({
        where: { documentId: ref.documentId },
      });

      if (remainingCount === 0) {
        await tx.document.delete({ where: { id: ref.documentId } });
        deletedOrphanDocumentIds.push(ref.documentId);
      } else {
        if (!lockedDocs[0].attachmentId) {
          const nextAtt = await tx.attachment.findFirst({
            where: {
              documentId: ref.documentId,
              tenantId: ref.tenantId,
              ownerId: ref.ownerId,
            },
            orderBy: { createdAt: "asc" },
            select: { id: true },
          });
          if (nextAtt) {
            await tx.document.update({
              where: { id: ref.documentId },
              data: {
                attachmentId: nextAtt.id,
                attachmentTenantId: ref.tenantId,
                attachmentOwnerId: ref.ownerId,
              },
            });
          }
        }
        retainedDocumentIds.push(ref.documentId);
      }
    }

    return {
      emailId,
      deletedEmail: true,
      retainedDocumentIds,
      deletedOrphanDocumentIds,
    };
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
          routing: page.routing ?? page.classification?.routing ?? null,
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
          routing: page.routing ?? page.classification?.routing ?? null,
        }),
        extractionStatus: page.status === "COMPLETED" ? "COMPLETED" : "FAILED",
        extractionError: page.error ?? null,
      },
    });
    savedPages += 1;

    // Persist financial and general tables + logical rows idempotently.
    const persistedTableKeys: string[] = [];
    for (const table of page.tables ?? []) {
      persistedTableKeys.push(table.table_id);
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
          extractionMethod: table.extraction_method || "financial_table_pipeline",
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
      await prisma.extractedTableRow.deleteMany({
        where:
          rowNumbers.length > 0
            ? { tableId: tableRecord.id, rowNumber: { notIn: rowNumbers } }
            : { tableId: tableRecord.id },
      });
    }

    // Remove stale table records on this page ONLY after current page extraction succeeded.
    if (page.status === "COMPLETED") {
      await prisma.extractedTable.deleteMany({
        where:
          persistedTableKeys.length > 0
            ? {
                documentPageId: pageRecord.id,
                tableKey: { notIn: persistedTableKeys },
              }
            : {
                documentPageId: pageRecord.id,
              },
      });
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

    if (page.status === "COMPLETED") {
      if (chunkIndexes.length > 0) {
        await prisma.documentChunk.deleteMany({
          where: {
            documentPageId: pageRecord.id,
            chunkIndex: { notIn: chunkIndexes },
          },
        });
      } else {
        await prisma.documentChunk.deleteMany({
          where: {
            documentPageId: pageRecord.id,
          },
        });
      }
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
