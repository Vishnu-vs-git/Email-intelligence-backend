import type { Job } from "bullmq";
import type { EmailProcessJobData } from "../../queues/email.queue.js";
import { processEmailEndToEnd } from "../../services/document/document-processing.service.js";
import {
  markJobCompleted,
  markJobFailed,
  markJobRunning,
} from "../../repositories/processing.repository.js";

export async function processEmailJob(job: Job<EmailProcessJobData>) {
  const { emailId, pages, skipEmbeddings, idempotencyKey } = job.data;
  await markJobRunning(idempotencyKey);
  try {
    const result = await processEmailEndToEnd(emailId, { pages, skipEmbeddings });
    await markJobCompleted(idempotencyKey, result);
    return result;
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    await markJobFailed(idempotencyKey, msg);
    throw error;
  }
}
