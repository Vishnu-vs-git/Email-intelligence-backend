import type { Job } from "bullmq";
import prisma from "../../config/database.js";
import type { SecurityScanJobData } from "../../queues/security.queue.js";
import { enqueueDocumentExtraction } from "../../queues/document.queue.js";
import { linkOrCreateDocumentForAttachment } from "../../repositories/document.repository.js";
import { secureAttachment } from "../../services/security/attachment-security.service.js";
import { approveAttachment } from "../../services/storage/approved-storage.service.js";
import {
  isFinalJobAttempt,
  markJobCompleted,
  markJobFailed,
  markJobRetryPending,
  markJobRunning,
} from "../../repositories/processing.repository.js";

export async function processSecurityJob(job: Job<SecurityScanJobData>) {
  const {
    attachmentId,
    autoApprovePdf = true,
    triggerDocumentExtraction = true,
    pages,
    skipEmbeddings,
    idempotencyKey,
  } = job.data;

  await markJobRunning(idempotencyKey);

  try {
    const securityResult = await secureAttachment(attachmentId);
    let approvalResult = null;
    let documentLink: {
      documentId: string;
      createdNew: boolean;
      deduplicated: boolean;
      status: string;
    } | null = null;
    let queuedExtractionJob: { jobId?: string; idempotencyKey: string } | null =
      null;

    if (securityResult.status === "CLEAN" && autoApprovePdf) {
      const att = await prisma.attachment.findUnique({
        where: { id: attachmentId },
      });

      if (att && att.isPdf) {
        approvalResult = await approveAttachment(attachmentId);
        const linked = await linkOrCreateDocumentForAttachment(attachmentId);
        const needsExtraction =
          linked.createdNew ||
          linked.document.status === "PENDING" ||
          linked.document.status === "FAILED";

        documentLink = {
          documentId: linked.document.id,
          createdNew: linked.createdNew,
          deduplicated: !needsExtraction,
          status: linked.document.status,
        };

        if (triggerDocumentExtraction && needsExtraction) {
          queuedExtractionJob = await enqueueDocumentExtraction({
            attachmentId,
            documentId: linked.document.id,
            pages,
            skipEmbeddings,
          });
        }
      }
    }

    const result = {
      securityResult,
      approvalResult,
      documentLink,
      queuedExtractionJob,
    };

    await markJobCompleted(idempotencyKey, result);
    return result;
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    if (isFinalJobAttempt(job)) {
      await markJobFailed(idempotencyKey, msg);
    } else {
      await markJobRetryPending(idempotencyKey, msg);
    }
    throw error;
  }
}
