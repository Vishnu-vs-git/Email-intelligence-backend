import { Worker } from "bullmq";
import { getRedisConnectionOptions } from "../../config/redis.js";
import { QUEUE_NAMES } from "../../queues/queue.js";
import { processEmbeddingJob } from "./embedding.processor.js";

export function createEmbeddingWorker(): Worker {
  const worker = new Worker(QUEUE_NAMES.EMBEDDING, processEmbeddingJob, {
    connection: getRedisConnectionOptions(),
    concurrency: 1,
    lockDuration: 300_000,
    stalledInterval: 60_000,
    maxStalledCount: 2,
  });

  worker.on("failed", (job, err) => {
    console.error(`Embedding worker job ${job?.id} failed:`, err.message);
  });

  worker.on("stalled", (jobId) => {
    console.warn(`Embedding worker job ${jobId} stalled; BullMQ will recover.`);
  });

  return worker;
}
