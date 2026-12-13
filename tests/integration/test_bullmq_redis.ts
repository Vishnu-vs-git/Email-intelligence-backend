import "dotenv/config";
import assert from "node:assert/strict";
import test from "node:test";
import { Queue, QueueEvents, Worker } from "bullmq";

import prisma from "../../src/config/database.js";
import { env } from "../../src/config/env.js";
import {
  createRedisClient,
  getRedisConnectionOptions,
  isRedisAvailable,
} from "../../src/config/redis.js";
import { closeAllQueues, getQueue, QUEUE_NAMES } from "../../src/queues/queue.js";
import { enqueueDocumentExtraction } from "../../src/queues/document.queue.js";
import { createDocumentBridgeWorker } from "../../src/workers/document-worker/bridge.worker.js";

test("Step 3: Windows Node connects to Redis and completes BullMQ smoke job", async () => {
  console.log("Redis target config:", {
    host: env.redisHost,
    port: env.redisPort,
    hasUrl: Boolean(env.redisUrl),
  });

  const available = await isRedisAvailable(3000);
  assert.equal(available, true, "Expected Redis to be reachable from Windows Node.js");

  const client = createRedisClient();
  try {
    const pong = await client.ping();
    assert.equal(pong, "PONG");
    console.log("Redis PING ->", pong);
  } finally {
    await client.quit();
  }

  const smokeQueueName = `bullmq-smoke-${Date.now()}`;
  const conn = getRedisConnectionOptions();
  const smokeQueue = new Queue(smokeQueueName, { connection: conn });
  const smokeEvents = new QueueEvents(smokeQueueName, { connection: conn });
  const smokeWorker = new Worker(
    smokeQueueName,
    async (job) => {
      return { echoed: job.data.message };
    },
    { connection: conn }
  );

  try {
    await smokeQueue.waitUntilReady();
    await smokeEvents.waitUntilReady();
    await smokeWorker.waitUntilReady();

    const added = await smokeQueue.add("ping-job", { message: "hello-bullmq" });
    assert.ok(added.id, "Expected BullMQ job ID");

    const fetched = await smokeQueue.getJob(added.id);
    assert.equal(fetched?.data.message, "hello-bullmq");

    const finished = await added.waitUntilFinished(smokeEvents, 15_000);
    assert.deepEqual(finished, { echoed: "hello-bullmq" });
    console.log("BullMQ smoke job added, fetched, and completed:", finished);
  } finally {
    await smokeWorker.close();
    await smokeEvents.close();
    await smokeQueue.obliterate({ force: true }).catch(() => {});
    await smokeQueue.close();
  }
});

test("Step 4: Actual BullMQ document worker processes small job and updates ProcessingJob in Postgres", async () => {
  const approvedAttachment = await prisma.attachment.findFirst({
    where: {
      approvalStatus: "APPROVED",
      scanStatus: "CLEAN",
    },
    include: { document: true },
  });
  assert.ok(
    approvedAttachment,
    "Expected an APPROVED & CLEAN attachment for BullMQ document test"
  );

  const testPages = "143";
  const successKey = `pdf-extract:${approvedAttachment.id}:${testPages}`;
  const docQueue = getQueue(QUEUE_NAMES.DOCUMENT);
  const docEvents = new QueueEvents(QUEUE_NAMES.DOCUMENT, {
    connection: getRedisConnectionOptions(),
  });
  const docWorker = createDocumentBridgeWorker();

  const missingAttachmentId = "00000000-0000-0000-0000-000000000099";
  const failKey = `pdf-extract:${missingAttachmentId}:all`;

  try {
    await docQueue.waitUntilReady();
    await docEvents.waitUntilReady();
    await docWorker.waitUntilReady();

    // Ensure clean idempotent state for this test run.
    for (const k of [successKey, failKey]) {
      const existingBullJob = await docQueue.getJob(k.replace(/:/g, "_"));
      if (existingBullJob) {
        await existingBullJob.remove().catch(() => {});
      }
      await prisma.processingJob.deleteMany({ where: { idempotencyKey: k } });
    }

    // 4a. Enqueue small 1-page document-processing job (skipEmbeddings to keep test fast & avoid extra API quota).
    const queuedSuccess = await enqueueDocumentExtraction({
      attachmentId: approvedAttachment.id,
      documentId: approvedAttachment.document?.id,
      pages: testPages,
      skipEmbeddings: true,
    });
    assert.ok(queuedSuccess.jobId);

    const beforeRow = await prisma.processingJob.findUnique({
      where: { idempotencyKey: successKey },
    });
    assert.equal(beforeRow?.status, "QUEUED");

    const bullSuccessJob = await docQueue.getJob(queuedSuccess.jobId);
    assert.ok(bullSuccessJob);

    const workerResult = (await bullSuccessJob.waitUntilFinished(
      docEvents,
      90_000
    )) as { savedPages: number; savedTables: number };
    assert.equal(workerResult.savedPages, 1);
    assert.equal(workerResult.savedTables, 1);

    const afterSuccessRow = await prisma.processingJob.findUnique({
      where: { idempotencyKey: successKey },
    });
    assert.equal(afterSuccessRow?.status, "COMPLETED");
    assert.ok((afterSuccessRow?.attempts ?? 0) >= 1);
    assert.ok(afterSuccessRow?.startedAt);
    assert.ok(afterSuccessRow?.completedAt);
    assert.equal(afterSuccessRow?.error, null);
    console.log("ProcessingJob COMPLETED record verified:", {
      id: afterSuccessRow?.id,
      status: afterSuccessRow?.status,
      attempts: afterSuccessRow?.attempts,
      result: workerResult,
    });

    // 4b. Failure & retry handling verification with nonexistent attachment ID.
    const queuedFail = await enqueueDocumentExtraction({
      attachmentId: missingAttachmentId,
      skipEmbeddings: true,
    });
    const bullFailJob = await docQueue.getJob(queuedFail.jobId!);
    assert.ok(bullFailJob);

    await assert.rejects(
      () => bullFailJob.waitUntilFinished(docEvents, 30_000),
      /Attachment record not found/
    );

    const afterFailRow = await prisma.processingJob.findUnique({
      where: { idempotencyKey: failKey },
    });
    assert.equal(afterFailRow?.status, "FAILED");
    assert.equal(afterFailRow?.attempts, 3);
    assert.match(afterFailRow?.error ?? "", /Attachment record not found/);
    console.log("ProcessingJob FAILED + retries verified:", {
      id: afterFailRow?.id,
      status: afterFailRow?.status,
      attempts: afterFailRow?.attempts,
      error: afterFailRow?.error,
    });
  } finally {
    await prisma.processingJob.deleteMany({ where: { idempotencyKey: failKey } });
    const oldFailJob = await docQueue.getJob(failKey.replace(/:/g, "_"));
    if (oldFailJob) await oldFailJob.remove().catch(() => {});

    await docWorker.close();
    await docEvents.close();
    await closeAllQueues();
    await prisma.$disconnect();
  }
});
