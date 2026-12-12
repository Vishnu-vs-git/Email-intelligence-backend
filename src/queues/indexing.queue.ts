import type { Worker } from "bullmq";
import { isRedisAvailable } from "../config/redis.js";
import { createEmailWorker } from "../workers/email-worker/email.worker.js";
import { createSecurityWorker } from "../workers/security-worker/security.worker.js";
import { createDocumentBridgeWorker } from "../workers/document-worker/bridge.worker.js";
import { createEmbeddingWorker } from "../workers/embedding-worker/embedding.worker.js";

let activeWorkers: Worker[] = [];

export async function startBullMQWorkersIfAvailable(): Promise<{
  started: boolean;
  reason?: string;
}> {
  if (activeWorkers.length > 0) {
    return { started: true };
  }
  const redisUp = await isRedisAvailable();
  if (!redisUp) {
    return {
      started: false,
      reason: "Redis unavailable; BullMQ workers not started.",
    };
  }
  activeWorkers = [
    createEmailWorker(),
    createSecurityWorker(),
    createDocumentBridgeWorker(),
    createEmbeddingWorker(),
  ];
  return { started: true };
}

export async function stopBullMQWorkers(): Promise<void> {
  await Promise.all(activeWorkers.map((w) => w.close().catch(() => {})));
  activeWorkers = [];
}
