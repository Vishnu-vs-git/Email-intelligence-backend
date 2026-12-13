import { DEFAULT_JOB_OPTIONS, QUEUE_NAMES, getQueue } from "./queue.js";
import { upsertProcessingJob } from "../repositories/processing.repository.js";

export interface EmailProcessJobData {
  emailId: string;
  pages?: string;
  skipEmbeddings?: boolean;
  asyncFanOut?: boolean;
  idempotencyKey: string;
}

export async function enqueueEmailProcessing(
  data: Omit<EmailProcessJobData, "idempotencyKey">
) {
  const idempotencyKey = `email-process:${data.emailId}:${data.pages ?? "all"}`;
  const queue = getQueue(QUEUE_NAMES.EMAIL);
  const job = await queue.add(
    "process-email",
    { ...data, idempotencyKey },
    {
      ...DEFAULT_JOB_OPTIONS,
      jobId: idempotencyKey.replace(/:/g, "_"),
    }
  );
  await upsertProcessingJob({
    idempotencyKey,
    jobType: "EMAIL_PROCESS",
    bullJobId: job.id,
    status: "QUEUED",
    emailId: data.emailId,
    payload: data,
  });
  return { jobId: job.id, idempotencyKey };
}
