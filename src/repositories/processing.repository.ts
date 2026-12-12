import type {
  Prisma,
  ProcessingJobStatus,
  ProcessingJobType,
} from "@prisma/client";
import prisma from "../config/database.js";

function toJson(value: unknown): Prisma.InputJsonValue {
  return value as Prisma.InputJsonValue;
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
}) {
  return prisma.processingJob.upsert({
    where: { idempotencyKey: params.idempotencyKey },
    create: {
      idempotencyKey: params.idempotencyKey,
      jobType: params.jobType,
      bullJobId: params.bullJobId ?? null,
      status: params.status ?? "QUEUED",
      emailId: params.emailId ?? null,
      attachmentId: params.attachmentId ?? null,
      documentId: params.documentId ?? null,
      payload: params.payload !== undefined ? toJson(params.payload) : undefined,
    },
    update: {
      bullJobId: params.bullJobId ?? undefined,
      status: params.status ?? undefined,
      documentId: params.documentId ?? undefined,
      error: params.status === "QUEUED" || params.status === "RUNNING" ? null : undefined,
    },
  });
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
