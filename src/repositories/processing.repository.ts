import { randomUUID } from "node:crypto";
import type {
  Prisma,
  ProcessingJob,
  ProcessingJobStatus,
  ProcessingJobType,
} from "@prisma/client";
import prisma from "../config/database.js";

function toJson(value: unknown): Prisma.InputJsonValue {
  return value as Prisma.InputJsonValue;
}

/**
 * Prevents duplicate enqueue calls from downgrading active or finished jobs
 * (RUNNING / COMPLETED) back to QUEUED while still allowing FAILED -> QUEUED retries.
 */
export function resolveNextJobStatusOnEnqueue(
  existingStatus: ProcessingJobStatus | null | undefined,
  requestedStatus: ProcessingJobStatus = "QUEUED"
): ProcessingJobStatus {
  if (existingStatus === "COMPLETED" || existingStatus === "RUNNING") {
    return existingStatus;
  }
  return requestedStatus;
}

export function isFinalJobAttempt(job: {
  attemptsMade?: number;
  opts?: { attempts?: number };
}): boolean {
  const attemptsMade = job.attemptsMade ?? 0;
  const maxAttempts = job.opts?.attempts ?? 1;
  return attemptsMade + 1 >= maxAttempts;
}

export async function upsertProcessingJob(params: {
  idempotencyKey: string;
  jobType: ProcessingJobType;
  bullJobId?: string;
  status?: ProcessingJobStatus;
  emailId?: string;
  attachmentId?: string;
  documentId?: string;
  payload?: unknown;
}): Promise<ProcessingJob> {
  const desiredStatus: ProcessingJobStatus = params.status ?? "QUEUED";
  const payloadJson =
    params.payload !== undefined ? JSON.stringify(toJson(params.payload)) : null;

  const rows = await prisma.$queryRawUnsafe<ProcessingJob[]>(
    `INSERT INTO "ProcessingJob" (
       "id", "jobType", "idempotencyKey", "bullJobId", "status",
       "emailId", "attachmentId", "documentId", "payload", "updatedAt"
     )
     VALUES (
       $1::uuid, $2::"ProcessingJobType", $3, $4, $5::"ProcessingJobStatus",
       $6::uuid, $7::uuid, $8::uuid, $9::jsonb, NOW()
     )
     ON CONFLICT ("idempotencyKey") DO UPDATE SET
       "bullJobId" = COALESCE(EXCLUDED."bullJobId", "ProcessingJob"."bullJobId"),
       "documentId" = COALESCE(EXCLUDED."documentId", "ProcessingJob"."documentId"),
       "status" = CASE
         WHEN "ProcessingJob"."status" IN ('COMPLETED'::"ProcessingJobStatus", 'RUNNING'::"ProcessingJobStatus")
           THEN "ProcessingJob"."status"
         ELSE EXCLUDED."status"
       END,
       "error" = CASE
         WHEN "ProcessingJob"."status" IN ('COMPLETED'::"ProcessingJobStatus", 'RUNNING'::"ProcessingJobStatus")
           THEN "ProcessingJob"."error"
         WHEN EXCLUDED."status" IN ('QUEUED'::"ProcessingJobStatus", 'RUNNING'::"ProcessingJobStatus")
           THEN NULL
         ELSE "ProcessingJob"."error"
       END,
       "updatedAt" = NOW()
     RETURNING *`,
    randomUUID(),
    params.jobType,
    params.idempotencyKey,
    params.bullJobId ?? null,
    desiredStatus,
    params.emailId ?? null,
    params.attachmentId ?? null,
    params.documentId ?? null,
    payloadJson
  );

  return rows[0];
}

export async function markJobRunning(idempotencyKey: string) {
  return prisma.processingJob.updateMany({
    where: { idempotencyKey },
    data: {
      status: "RUNNING",
      attempts: { increment: 1 },
      startedAt: new Date(),
      error: null,
    },
  });
}

export async function markJobRetryPending(
  idempotencyKey: string,
  errorMessage: string
) {
  return prisma.processingJob.updateMany({
    where: { idempotencyKey },
    data: {
      status: "QUEUED",
      error: errorMessage,
    },
  });
}

export async function markJobCompleted(idempotencyKey: string, result?: unknown) {
  return prisma.processingJob.updateMany({
    where: { idempotencyKey },
    data: {
      status: "COMPLETED",
      completedAt: new Date(),
      result: result !== undefined ? toJson(result) : undefined,
      error: null,
    },
  });
}

export async function markJobFailed(idempotencyKey: string, errorMessage: string) {
  return prisma.processingJob.updateMany({
    where: { idempotencyKey },
    data: {
      status: "FAILED",
      completedAt: new Date(),
      error: errorMessage,
    },
  });
}
