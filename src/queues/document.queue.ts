import { DEFAULT_JOB_OPTIONS, QUEUE_NAMES, getQueue } from "./queue.js";
import { upsertProcessingJob } from "../repositories/processing.repository.js";

export interface DocumentExtractionJobData {
  attachmentId: string;
  documentId?: string;
  pages?: string;
  skipEmbeddings?: boolean;
  idempotencyKey: string;
}

export async function enqueueDocumentExtraction(
  data: Omit<DocumentExtractionJobData, "idempotencyKey">
) {
  const idempotencyKey = data.documentId
    ? `doc-extract:${data.documentId}:${data.pages ?? "all"}`
    : `pdf-extract:${data.attachmentId}:${data.pages ?? "all"}`;
  const queue = getQueue(QUEUE_NAMES.DOCUMENT);
  const job = await queue.add(
    "extract-document",
    { ...data, idempotencyKey },
    {
      ...DEFAULT_JOB_OPTIONS,
      jobId: idempotencyKey.replace(/:/g, "_"),
    }
  );
  await upsertProcessingJob({
    idempotencyKey,
    jobType: "PDF_EXTRACTION",
    bullJobId: job.id,
    status: "QUEUED",
    attachmentId: data.attachmentId,
    documentId: data.documentId,
    payload: data,
  });
  return { jobId: job.id, idempotencyKey };
}
