import { Worker } from "bullmq";
import { getRedisConnectionOptions } from "../../config/redis.js";
import { QUEUE_NAMES } from "../../queues/queue.js";
import { processSecurityJob } from "./security.processor.js";

export const SECURITY_WORKER_OPTIONS = {
  concurrency: 1,
  lockDuration: 180_000,
  stalledInterval: 60_000,
  maxStalledCount: 2,
} as const;

export function createSecurityWorker(): Worker {
  const worker = new Worker(QUEUE_NAMES.SECURITY, processSecurityJob, {
    connection: getRedisConnectionOptions(),
    ...SECURITY_WORKER_OPTIONS,
  });
  worker.on("failed", (job, err) => {
    console.error(`Security worker job ${job?.id} failed:`, err.message);
  });
  worker.on("stalled", (jobId) => {
    console.warn(`Security worker job ${jobId} stalled; BullMQ will recover.`);
  });
  return worker;
}
