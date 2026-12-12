import { Worker } from "bullmq";
import { getRedisConnectionOptions } from "../../config/redis.js";
import { QUEUE_NAMES } from "../../queues/queue.js";
import { processSecurityJob } from "./security.processor.js";

export function createSecurityWorker(): Worker {
  const worker = new Worker(QUEUE_NAMES.SECURITY, processSecurityJob, {
    connection: getRedisConnectionOptions(),
    concurrency: 1,
  });
  worker.on("failed", (job, err) => {
    console.error(`Security worker job ${job?.id} failed:`, err.message);
  });
  return worker;
}
