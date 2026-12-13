import type { Job } from "bullmq";
import prisma from "../../config/database.js";
import type { EmailProcessJobData } from "../../queues/email.queue.js";
import { enqueueAttachmentSecurity } from "../../queues/security.queue.js";
import { extractAndStoreAttachments } from "../../services/email/attachment-extraction.service.js";
import { processEmailEndToEnd } from "../../services/document/document-processing.service.js";
import {
  isFinalJobAttempt,
  markJobCompleted,
  markJobFailed,
  markJobRetryPending,
  markJobRunning,
} from "../../repositories/processing.repository.js";

export async function processEmailJob(job: Job<EmailProcessJobData>) {
  const {
    emailId,
    pages,
    skipEmbeddings,
    asyncFanOut = true,
    idempotencyKey,
  } = job.data;

  await markJobRunning(idempotencyKey);

  try {
    if (!asyncFanOut) {
      const result = await processEmailEndToEnd(emailId, { pages, skipEmbeddings });
      await markJobCompleted(idempotencyKey, result);
      return result;
    }

    await prisma.email.update({
      where: { id: emailId },
      data: { status: "PROCESSING" },
    });

    const attachments = await extractAndStoreAttachments(emailId);
    const queuedSecurityJobs: Array<{
      attachmentId: string;
      attachmentIndex: number;
      originalName: string;
      isPdf: boolean;
      jobId?: string;
      idempotencyKey: string;
    }> = [];

    for (const att of attachments) {
      const queued = await enqueueAttachmentSecurity({
        attachmentId: att.id,
        emailId,
        autoApprovePdf: true,
        triggerDocumentExtraction: true,
        pages,
        skipEmbeddings,
      });
      queuedSecurityJobs.push({
        attachmentId: att.id,
        attachmentIndex: att.attachmentIndex,
        originalName: att.originalName,
        isPdf: att.isPdf,
        ...queued,
      });
    }

    await prisma.email.update({
      where: { id: emailId },
      data: { status: "COMPLETED" },
    });

    const result = {
      emailId,
      status: "COMPLETED",
      extractedCount: attachments.length,
      queuedSecurityJobs,
    };

    await markJobCompleted(idempotencyKey, result);
    return result;
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    if (isFinalJobAttempt(job)) {
      await prisma.email
        .update({
          where: { id: emailId },
          data: { status: "FAILED" },
        })
        .catch(() => {});
      await markJobFailed(idempotencyKey, msg);
    } else {
      await markJobRetryPending(idempotencyKey, msg);
    }
    throw error;
  }
}
