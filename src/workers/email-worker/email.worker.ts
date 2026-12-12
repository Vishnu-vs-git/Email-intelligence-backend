import { Worker } from "bullmq";
import { getRedisConnectionOptions } from "../../config/redis.js";
import { QUEUE_NAMES } from "../../queues/queue.js";
import { processEmailJob } from "./email.processor.js";

export function createEmailWorker(): Worker {
  const worker = new Worker(QUEUE_NAMES.EMAIL, processEmailJob, {
    connection: getRedisConnectionOptions(),
    concurrency: 1,
  });
  worker.on("failed", (job, err) => {
    console.error(`Email worker job ${job?.id} failed:`, err.message);
  });
  return worker;
}
