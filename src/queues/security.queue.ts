import { DEFAULT_JOB_OPTIONS, QUEUE_NAMES, getQueue } from "./queue.js";
import { upsertProcessingJob } from "../repositories/processing.repository.js";

export interface SecurityScanJobData {
  attachmentId: string;
  emailId?: string;
  autoApprovePdf?: boolean;
  triggerDocumentExtraction?: boolean;
  pages?: string;
  skipEmbeddings?: boolean;
  idempotencyKey: string;
}

export async function enqueueAttachmentSecurity(
  data: Omit<SecurityScanJobData, "idempotencyKey">
) {
  const idempotencyKey = `attachment-security:${data.attachmentId}`;
  const queue = getQueue(QUEUE_NAMES.SECURITY);
  const job = await queue.add(
    "scan-attachment",
    { ...data, idempotencyKey },
    {
      ...DEFAULT_JOB_OPTIONS,
      jobId: idempotencyKey.replace(/:/g, "_"),
    }
  );
  await upsertProcessingJob({
    idempotencyKey,
    jobType: "ATTACHMENT_SECURITY",
    bullJobId: job.id,
    status: "QUEUED",
    emailId: data.emailId,
    attachmentId: data.attachmentId,
    payload: data,
  });
  return { jobId: job.id, idempotencyKey };
}
