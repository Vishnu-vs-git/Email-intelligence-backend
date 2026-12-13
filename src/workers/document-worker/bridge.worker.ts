import { Worker, type Job } from "bullmq";
import { getRedisConnectionOptions } from "../../config/redis.js";
import { QUEUE_NAMES } from "../../queues/queue.js";
import type { DocumentExtractionJobData } from "../../queues/document.queue.js";
import { processApprovedAttachmentDocument } from "../../services/document/document-processing.service.js";
import {
  isFinalJobAttempt,
  markJobCompleted,
  markJobFailed,
  markJobRetryPending,
  markJobRunning,
} from "../../repositories/processing.repository.js";

export async function processDocumentJob(job: Job<DocumentExtractionJobData>) {
  const { attachmentId, pages, skipEmbeddings, idempotencyKey } = job.data;
  await markJobRunning(idempotencyKey);
  try {
    const result = await processApprovedAttachmentDocument(attachmentId, {
      pages,
      skipEmbeddings,
    });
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

export function createDocumentBridgeWorker(): Worker {
  const worker = new Worker(QUEUE_NAMES.DOCUMENT, processDocumentJob, {
    connection: getRedisConnectionOptions(),
    concurrency: 1,
    lockDuration: 180_000,
  });
  worker.on("failed", (job, err) => {
    console.error(`Document worker job ${job?.id} failed:`, err.message);
  });
  return worker;
}
