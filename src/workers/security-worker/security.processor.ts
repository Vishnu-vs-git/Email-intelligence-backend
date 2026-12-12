import type { Job } from "bullmq";
import prisma from "../../config/database.js";
import type { SecurityScanJobData } from "../../queues/security.queue.js";
import { secureAttachment } from "../../services/security/attachment-security.service.js";
import { approveAttachment } from "../../services/storage/approved-storage.service.js";
import {
  markJobCompleted,
  markJobFailed,
  markJobRunning,
} from "../../repositories/processing.repository.js";

export async function processSecurityJob(job: Job<SecurityScanJobData>) {
  const { attachmentId, autoApprovePdf = true, idempotencyKey } = job.data;
  await markJobRunning(idempotencyKey);
  try {
    const securityResult = await secureAttachment(attachmentId);
    let approvalResult = null;
    if (securityResult.status === "CLEAN" && autoApprovePdf) {
      const att = await prisma.attachment.findUnique({ where: { id: attachmentId } });
      if (
        att &&
        (att.mimeType?.toLowerCase().includes("pdf") ||
          att.originalName.toLowerCase().endsWith(".pdf"))
      ) {
        approvalResult = await approveAttachment(attachmentId);
      }
    }
    const result = { securityResult, approvalResult };
    await markJobCompleted(idempotencyKey, result);
    return result;
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    await markJobFailed(idempotencyKey, msg);
    throw error;
  }
}
