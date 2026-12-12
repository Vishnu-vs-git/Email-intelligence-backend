import { Queue, type JobsOptions } from "bullmq";
import { getRedisConnectionOptions } from "../config/redis.js";

export const QUEUE_NAMES = {
  EMAIL: "email-processing",
  SECURITY: "attachment-security",
  DOCUMENT: "pdf-extraction",
  EMBEDDING: "embedding-generation",
} as const;

export const DEFAULT_JOB_OPTIONS: JobsOptions = {
  attempts: 3,
  backoff: {
    type: "exponential",
    delay: 2000,
  },
  removeOnComplete: {
    count: 200,
    age: 24 * 3600,
  },
  removeOnFail: {
    count: 500,
  },
};

const queueRegistry = new Map<string, Queue>();

export function getQueue(name: string): Queue {
  const existing = queueRegistry.get(name);
  if (existing) {
    return existing;
  }
  const queue = new Queue(name, {
    connection: getRedisConnectionOptions(),
    defaultJobOptions: DEFAULT_JOB_OPTIONS,
  });
  queueRegistry.set(name, queue);
  return queue;
}

export async function closeAllQueues(): Promise<void> {
  await Promise.all(
    Array.from(queueRegistry.values()).map((q) => q.close().catch(() => {}))
  );
  queueRegistry.clear();
}
