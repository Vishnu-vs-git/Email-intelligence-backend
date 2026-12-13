import { Worker } from "bullmq";
import { getRedisConnectionOptions } from "../../config/redis.js";
import { QUEUE_NAMES } from "../../queues/queue.js";
import { processEmailJob } from "./email.processor.js";

export const EMAIL_WORKER_OPTIONS = {
  concurrency: 1,
  lockDuration: 120_000,
  stalledInterval: 60_000,
  maxStalledCount: 2,
} as const;

export function createEmailWorker(): Worker {
  const worker = new Worker(QUEUE_NAMES.EMAIL, processEmailJob, {
    connection: getRedisConnectionOptions(),
    ...EMAIL_WORKER_OPTIONS,
  });
  worker.on("failed", (job, err) => {
    console.error(`Email worker job ${job?.id} failed:`, err.message);
  });
  worker.on("stalled", (jobId) => {
    console.warn(`Email worker job ${jobId} stalled; BullMQ will recover.`);
  });
  return worker;
}
