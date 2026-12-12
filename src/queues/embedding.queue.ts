import { DEFAULT_JOB_OPTIONS, QUEUE_NAMES, getQueue } from "./queue.js";
import { upsertProcessingJob } from "../repositories/processing.repository.js";

export interface EmbeddingJobData {
  documentId: string;
  idempotencyKey: string;
}

export async function enqueueDocumentEmbeddings(documentId: string) {
  const idempotencyKey = `doc-embeddings:${documentId}`;
  const queue = getQueue(QUEUE_NAMES.EMBEDDING);
  const job = await queue.add(
    "generate-embeddings",
    { documentId, idempotencyKey },
    {
      ...DEFAULT_JOB_OPTIONS,
      jobId: idempotencyKey.replace(/:/g, "_"),
    }
  );
  await upsertProcessingJob({
    idempotencyKey,
    jobType: "EMBEDDING_GENERATION",
    bullJobId: job.id,
    status: "QUEUED",
    documentId,
    payload: { documentId },
  });
  return { jobId: job.id, idempotencyKey };
}
