import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";
import { extractAndStoreAttachments } from "../email/attachment-extraction.service.js";
import { secureAttachment } from "../security/attachment-security.service.js";
import { approveAttachment } from "../storage/approved-storage.service.js";
import { generateEmbedding } from "../embedding/embedding.service.js";
import { storeEmbedding } from "../embedding/vector.service.js";
import {
  createOrReuseDocumentForAttachment,
  persistDocumentExtraction,
} from "../../repositories/document.repository.js";
import { runPythonDocumentExtraction } from "../../workers/document-worker/python-runner.service.js";

export interface DocumentProcessingOptions {
  pages?: string;
  skipEmbeddings?: boolean;
}

export async function generatePendingEmbeddingsForDocument(
  documentId: string
): Promise<{ generated: number; failed: number; skipped: number }> {
  const pendingChunks = await prisma.documentChunk.findMany({
    where: {
      documentPage: { documentId },
      embeddingStatus: { in: ["PENDING", "FAILED"] },
    },
    orderBy: [{ documentPage: { pageNumber: "asc" } }, { chunkIndex: "asc" }],
  });

  const totalChunks = await prisma.documentChunk.count({
    where: { documentPage: { documentId } },
  });

  let generated = 0;
  let failed = 0;

  for (let i = 0; i < pendingChunks.length; i++) {
    const chunk = pendingChunks[i];
    try {
      await prisma.documentChunk.update({
        where: { id: chunk.id },
        data: { embeddingStatus: "PROCESSING" },
      });
      const vector = await generateEmbedding(chunk.content, "RETRIEVAL_DOCUMENT");
      await storeEmbedding(chunk.id, vector);
      generated += 1;
      // Stay safely under Free Tier 100 RPM embedding quota during multi-chunk batches.
      if (pendingChunks.length > 5 && i < pendingChunks.length - 1) {
        await new Promise((resolve) => setTimeout(resolve, 650));
      }
    } catch (error) {
      failed += 1;
      console.error(`Failed embedding chunk ${chunk.id}:`, error);
      await prisma.documentChunk.update({
        where: { id: chunk.id },
        data: { embeddingStatus: "FAILED" },
      });
    }
  }

  return {
    generated,
    failed,
    skipped: Math.max(0, totalChunks - pendingChunks.length),
  };
}

export async function processApprovedAttachmentDocument(
  attachmentId: string,
  options: DocumentProcessingOptions = {}
) {
  const doc = await createOrReuseDocumentForAttachment(attachmentId);

  await prisma.document.update({
    where: { id: doc.id },
    data: {
      status: "PROCESSING",
      processingError: null,
    },
  });

  try {
    const extraction = await runPythonDocumentExtraction({
      documentId: doc.id,
      pdfPath: doc.storageUrl,
      pages: options.pages,
    });

    const persisted = await persistDocumentExtraction(doc.id, extraction);

    const embeddingResult = options.skipEmbeddings
      ? { generated: 0, failed: 0, skipped: 0 }
      : await generatePendingEmbeddingsForDocument(doc.id);

    return {
      ...persisted,
      originalName: doc.originalName,
      embeddings: embeddingResult,
    };
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Unknown document processing failure";
    await prisma.document.update({
      where: { id: doc.id },
      data: {
        status: "FAILED",
        processingError: message,
      },
    });
    throw error;
  }
}

export async function processEmailEndToEnd(
  emailId: string,
  options: DocumentProcessingOptions = {}
) {
  const email = await prisma.email.findUnique({ where: { id: emailId } });
  if (!email) {
    throw new ApiError(404, "Email record not found.");
  }
  if (email.scanStatus !== "CLEAN") {
    throw new ApiError(
      403,
      `Email cannot be processed unless scanStatus is CLEAN (current: ${email.scanStatus}).`
    );
  }

  await prisma.email.update({
    where: { id: email.id },
    data: { status: "PROCESSING" },
  });

  try {
    // 1. Parse EML and store attachments in quarantine.
    const extractedAttachments = await extractAndStoreAttachments(email.id);
    const processedDocuments: Array<Record<string, unknown>> = [];
    const attachmentOutcomes: Array<Record<string, unknown>> = [];

    for (const att of extractedAttachments) {
      // Skip non-PDF attachments unless PDF signature/name matches.
      const isPdf =
        att.mimeType.toLowerCase().includes("pdf") ||
        att.originalName.toLowerCase().endsWith(".pdf");

      const currentRecord = await prisma.attachment.findUnique({
        where: { id: att.id },
      });
      if (!currentRecord) continue;

      if (currentRecord.approvalStatus !== "APPROVED") {
        // 2. Integrity + ClamAV malware scan on quarantined attachment.
        const securityOutcome = await secureAttachment(att.id);
        if (securityOutcome.status !== "CLEAN") {
          attachmentOutcomes.push({
            attachmentId: att.id,
            originalName: att.originalName,
            scanStatus: securityOutcome.status,
            approved: false,
            message: securityOutcome.message,
          });
          continue;
        }

        if (!isPdf) {
          attachmentOutcomes.push({
            attachmentId: att.id,
            originalName: att.originalName,
            scanStatus: "CLEAN",
            approved: false,
            message: "Skipped non-PDF attachment.",
          });
          continue;
        }

        // 3. Approve verified CLEAN PDF and move to approved storage.
        await approveAttachment(att.id);
      }

      // 4. Extract, reconstruct, chunk, store in Postgres + pgvector.
      const docOutcome = await processApprovedAttachmentDocument(att.id, options);
      attachmentOutcomes.push({
        attachmentId: att.id,
        originalName: att.originalName,
        scanStatus: "CLEAN",
        approved: true,
        documentId: docOutcome.documentId,
      });
      processedDocuments.push(docOutcome);
    }

    await prisma.email.update({
      where: { id: email.id },
      data: { status: "COMPLETED" },
    });

    return {
      emailId: email.id,
      status: "COMPLETED",
      attachments: attachmentOutcomes,
      documents: processedDocuments,
    };
  } catch (error) {
    await prisma.email.update({
      where: { id: email.id },
      data: { status: "FAILED" },
    });
    throw error;
  }
}
