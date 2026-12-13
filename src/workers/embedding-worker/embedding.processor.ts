import type { Job } from "bullmq";
import type { EmbeddingJobData } from "../../queues/embedding.queue.js";
import {
  EmbeddingDocumentLockError,
  generatePendingEmbeddingsForDocument,
} from "../../services/document/document-processing.service.js";
import {
  markJobCompleted,
  markJobFailed,
  markJobRunning,
} from "../../repositories/processing.repository.js";

export async function processEmbeddingJob(job: Job<EmbeddingJobData>) {
  const { documentId, idempotencyKey } = job.data;
  await markJobRunning(idempotencyKey);
  try {
    const result = await generatePendingEmbeddingsForDocument(documentId);
    await markJobCompleted(idempotencyKey, result);
    return result;
  } catch (error) {
    if (error instanceof EmbeddingDocumentLockError) {
      // Another worker instance actively holds this document's lock; do not overwrite ProcessingJob to FAILED.
      throw error;
    }
    const msg = error instanceof Error ? error.message : String(error);
    await markJobFailed(idempotencyKey, msg);
    throw error;
  }
}
