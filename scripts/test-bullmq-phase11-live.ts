/**
 * Isolated Phase 1.1 Live BullMQ + Redis Worker Verification.
 *
 * Safety guarantees:
 * - Connects to isolated Redis DB 5 (leaves DB 0 and existing keys untouched).
 * - Creates & deploys migrations on dedicated DB `email_intelligence_phase11_test`.
 * - Uses temporary STORAGE_ROOT & QUARANTINE_PATH inside os.tmpdir().
 * - Starts ONLY Email, Security, and PDF Extraction workers (Embedding worker stays DISABLED).
 * - Passes `skipEmbeddings: true` on all jobs; never touches existing embeddings or Financial.pdf.
 */

import "dotenv/config";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { promisify } from "node:util";
import type { Pool as PoolType } from "pg";

const require = createRequire(import.meta.url);
const { Pool } = require("pg") as {
  Pool: new (opts: { connectionString: string }) => PoolType;
};
const Redis = require("ioredis") as new (opts: Record<string, unknown>) => {
  connect: () => Promise<void>;
  ping: () => Promise<string>;
  info: (section?: string) => Promise<string>;
  dbsize: () => Promise<number>;
  flushdb: () => Promise<string>;
  quit: () => Promise<void>;
};

const execFileAsync = promisify(execFile);
const TEST_DB_NAME = "email_intelligence_phase11_test";
const ISOLATED_REDIS_DB = 5;
const PRISMA_CLI_JS = path.resolve("node_modules/prisma/build/index.js");

function buildEmlBuffer(params: {
  from?: string;
  to?: string;
  subject?: string;
  body?: string;
  attachments?: Array<{
    filename: string;
    contentType: string;
    content: Buffer;
  }>;
}): Buffer {
  const boundary = `----=_BullMQ_${randomUUID().replace(/-/g, "")}`;
  const headers = [
    `Message-ID: <${randomUUID()}@phase11.test>`,
    `Date: Mon, 14 Dec 2026 00:15:00 +0530`,
    ...(params.from ? [`From: ${params.from}`] : []),
    ...(params.to ? [`To: ${params.to}`] : []),
    ...(params.subject ? [`Subject: ${params.subject}`] : []),
    `MIME-Version: 1.0`,
    `Content-Type: multipart/mixed; boundary="${boundary}"`,
    "",
  ];
  const parts: string[] = [
    `--${boundary}`,
    `Content-Type: text/plain; charset="utf-8"`,
    "",
    params.body ?? "Phase 1.1 live BullMQ verification email.",
  ];
  for (const att of params.attachments ?? []) {
    const b64 = att.content.toString("base64").replace(/(.{76})/g, "$1\r\n");
    parts.push(
      `--${boundary}`,
      `Content-Type: ${att.contentType}; name="${att.filename}"`,
      `Content-Transfer-Encoding: base64`,
      `Content-Disposition: attachment; filename="${att.filename}"`,
      "",
      b64
    );
  }
  parts.push(`--${boundary}--`, "");
  return Buffer.from([...headers, ...parts].join("\r\n"), "utf8");
}

async function waitUntil(
  fn: () => Promise<boolean>,
  timeoutMs: number,
  label: string
) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await fn()) return;
    await new Promise((r) => setTimeout(r, 350));
  }
  throw new Error(`Timed out after ${timeoutMs}ms waiting for: ${label}`);
}

async function runLiveBullmqWorkerSuite() {
  const suiteStart = performance.now();
  const { default: prisma } = await import("../src/config/database.js");
  const { env } = await import("../src/config/env.js");
  const {
    getRedisConnectionOptions,
    isRedisAvailable,
  } = await import("../src/config/redis.js");
  const { QUEUE_NAMES, getQueue, closeAllQueues } = await import(
    "../src/queues/queue.js"
  );
  const { enqueueEmailProcessing } = await import("../src/queues/email.queue.js");
  const { enqueueDocumentExtraction } = await import(
    "../src/queues/document.queue.js"
  );
  const { createEmailWorker } = await import(
    "../src/workers/email-worker/email.worker.js"
  );
  const { createSecurityWorker } = await import(
    "../src/workers/security-worker/security.worker.js"
  );
  const { createDocumentBridgeWorker } = await import(
    "../src/workers/document-worker/bridge.worker.js"
  );
  const { uploadEmlFile } = await import(
    "../src/services/email/email-upload.service.js"
  );
  const { scanFileWithClamAV } = await import(
    "../src/services/security/clamav.service.js"
  );
  const {
    isFinalJobAttempt,
    markJobCompleted,
    markJobFailed,
    markJobRetryPending,
    markJobRunning,
    upsertProcessingJob,
  } = await import("../src/repositories/processing.repository.js");
  const { Worker } = await import("bullmq");

  // Guard: ensure we are strictly on test DB & isolated Redis DB
  const dbCheck = await prisma.$queryRawUnsafe<Array<{ db: string }>>(
    `SELECT current_database() AS db`
  );
  assert.equal(dbCheck[0].db, TEST_DB_NAME, "Refusing to run on non-test database!");
  assert.equal(env.redisDb, ISOLATED_REDIS_DB, "Refusing to run on non-isolated Redis DB!");
  assert.equal(await isRedisAvailable(), true, "Redis must be reachable");

  const workerEvents: string[] = [];
  let emailWorker = createEmailWorker();
  let securityWorker = createSecurityWorker();
  let documentWorker = createDocumentBridgeWorker();

  const attachLoggers = (w: InstanceType<typeof Worker>, name: string) => {
    w.on("completed", (job) => {
      workerEvents.push(`${name}:completed:${job.id}`);
    });
    w.on("failed", (job, err) => {
      workerEvents.push(`${name}:failed:${job?.id}:${err.message}`);
    });
  };
  attachLoggers(emailWorker, "email");
  attachLoggers(securityWorker, "security");
  attachLoggers(documentWorker, "document");

  const fixtureDir = await mkdtemp(path.join(os.tmpdir(), "phase11-pdf-"));

  try {
    // Generate small real 1-page PDF fixture via PyMuPDF
    const pdfAlphaPath = path.join(fixtureDir, "alpha.pdf");
    const encPdfPath = path.join(fixtureDir, "encrypted.pdf");
    await execFileAsync(env.pythonBin, [
      "-c",
      [
        "import fitz, sys",
        "d1 = fitz.open(); p = d1.new_page(); p.insert_text((72,72), 'Phase 1.1 Revenue Summary 2025: 12,345'); d1.save(sys.argv[1]); d1.close()",
        "d2 = fitz.open(); d2.new_page().insert_text((72,72), 'Encrypted'); d2.save(sys.argv[2], encryption=fitz.PDF_ENCRYPT_AES_128, owner_pw='o', user_pw='u'); d2.close()",
      ].join("; "),
      pdfAlphaPath,
      encPdfPath,
    ]);

    const pdfAlphaBuf = await readFile(pdfAlphaPath);
    const encPdfBuf = await readFile(encPdfPath);
    const corruptPdfBuf = Buffer.from("%PDF-1.4\n1 0 obj\n<< /Broken ");
    const txtBuf = Buffer.from("Benign text attachment.");
    const pdfAlphaHash = createHash("sha256").update(pdfAlphaBuf).digest("hex");

    const tenantA = { tenantId: "tenant-a", ownerId: "alice", authSource: "bearer_token" as const };
    const tenantB = { tenantId: "tenant-b", ownerId: "bob", authSource: "bearer_token" as const };
    const cleanScanner = async () => ({ status: "CLEAN" as const, message: "Clean (fast stub after baseline)" });

    // Baseline check: real ClamAV binary scan succeeds on valid PDF
    const baselineScan = await scanFileWithClamAV(pdfAlphaPath);
    assert.equal(baselineScan.status, "CLEAN");

    // ------------------------------------------------------------------
    // 1. Live end-to-end BullMQ chain: EML -> Security -> Python PDF Extraction
    // ------------------------------------------------------------------
    const eml1 = await uploadEmlFile(
      {
        originalname: "alpha-1.eml",
        mimetype: "message/rfc822",
        buffer: buildEmlBuffer({
          from: "finance@alpha.test",
          to: "alice@tenant-a.test",
          subject: "Alpha Q1 Report",
          attachments: [
            { filename: "alpha.pdf", contentType: "application/pdf", content: pdfAlphaBuf },
          ],
        }),
      },
      { actor: tenantA, scanner: scanFileWithClamAV }
    );

    const enq1 = await enqueueEmailProcessing({
      emailId: eml1.id,
      skipEmbeddings: true,
      asyncFanOut: true,
    });

    await waitUntil(async () => {
      const doc = await prisma.document.findFirst({
        where: { tenantId: "tenant-a", ownerId: "alice", fileHash: pdfAlphaHash },
      });
      return doc?.status === "COMPLETED";
    }, 90_000, "eml1 BullMQ Email->Security->PDFExtraction completion");

    const docA = await prisma.document.findFirstOrThrow({
      where: { tenantId: "tenant-a", ownerId: "alice", fileHash: pdfAlphaHash },
      include: {
        attachments: true,
        pages: { include: { chunks: true } },
      },
    });
    assert.equal(docA.status, "COMPLETED");
    assert.equal(docA.pageCount, 1);
    assert.ok(docA.pages[0].chunks.length >= 1);
    assert.ok(
      docA.pages[0].chunks.every((c) => c.embeddingStatus === "PENDING"),
      "Embeddings must stay PENDING with skipEmbeddings: true and embedding worker disabled"
    );

    // ------------------------------------------------------------------
    // 2. Duplicate ProcessingJob protection (Fix 1) & duplicate Document check
    // ------------------------------------------------------------------
    await upsertProcessingJob({
      idempotencyKey: enq1.idempotencyKey,
      jobType: "EMAIL_PROCESS",
      status: "QUEUED",
      emailId: eml1.id,
    });
    const emailJobRow = await prisma.processingJob.findUniqueOrThrow({
      where: { idempotencyKey: enq1.idempotencyKey },
    });
    assert.equal(
      emailJobRow.status,
      "COMPLETED",
      "Duplicate upsertProcessingJob must NOT downgrade COMPLETED back to QUEUED"
    );

    const docExtractKey = `doc-extract:${docA.id}:all`;
    await enqueueDocumentExtraction({
      attachmentId: docA.attachments[0].id,
      documentId: docA.id,
      skipEmbeddings: true,
    });
    const docJobRow = await prisma.processingJob.findUniqueOrThrow({
      where: { idempotencyKey: docExtractKey },
    });
    assert.equal(docJobRow.status, "COMPLETED");

    // ------------------------------------------------------------------
    // 3. Invalid, corrupted, encrypted, non-PDF attachments & partial failure via BullMQ
    // ------------------------------------------------------------------
    const emlMixed = await uploadEmlFile(
      {
        originalname: "mixed.eml",
        mimetype: "message/rfc822",
        buffer: buildEmlBuffer({
          from: "mixed@alpha.test",
          subject: "Mixed Security Attachments",
          attachments: [
            { filename: "notes.txt", contentType: "text/plain", content: txtBuf },
            { filename: "corrupt.pdf", contentType: "application/pdf", content: corruptPdfBuf },
            { filename: "encrypted.pdf", contentType: "application/pdf", content: encPdfBuf },
            { filename: "alpha-dup.pdf", contentType: "application/pdf", content: pdfAlphaBuf },
          ],
        }),
      },
      { actor: tenantA, scanner: cleanScanner }
    );

    await enqueueEmailProcessing({
      emailId: emlMixed.id,
      skipEmbeddings: true,
      asyncFanOut: true,
    });

    await waitUntil(async () => {
      const atts = await prisma.attachment.findMany({
        where: { emailId: emlMixed.id },
        orderBy: { attachmentIndex: "asc" },
      });
      return (
        atts.length === 4 &&
        atts.every((a) => ["CLEAN", "INFECTED", "ERROR"].includes(a.scanStatus)) &&
        atts[3].documentId === docA.id
      );
    }, 180_000, "mixed EML security processing & duplicate Document linking");

    const mixedAtts = await prisma.attachment.findMany({
      where: { emailId: emlMixed.id },
      orderBy: { attachmentIndex: "asc" },
    });
    assert.equal(mixedAtts[0].scanStatus, "CLEAN"); // notes.txt
    assert.equal(mixedAtts[0].isPdf, false);
    assert.equal(mixedAtts[0].approvalStatus, "REJECTED");
    assert.equal(mixedAtts[1].scanStatus, "ERROR"); // corrupt.pdf
    assert.equal(mixedAtts[1].approvedStoragePath, null);
    assert.equal(mixedAtts[2].scanStatus, "ERROR"); // encrypted.pdf
    assert.equal(mixedAtts[2].approvedStoragePath, null);
    assert.equal(mixedAtts[3].scanStatus, "CLEAN"); // alpha-dup.pdf
    assert.equal(mixedAtts[3].approvalStatus, "APPROVED");
    assert.equal(mixedAtts[3].documentId, docA.id);

    // Confirm zero duplicate Document rows were created in tenant-a
    const tenantADocs = await prisma.document.findMany({
      where: { tenantId: "tenant-a", ownerId: "alice" },
    });
    assert.equal(tenantADocs.length, 1);

    // ------------------------------------------------------------------
    // 4. Retry recovery & permanent terminal failure via real BullMQ worker
    // ------------------------------------------------------------------
    const retryQueue = getQueue(QUEUE_NAMES.EMAIL);
    let transientCalls = 0;
    const retryTestKey = `test-retry:${randomUUID()}`;
    const permanentFailKey = `test-perm-fail:${randomUUID()}`;
    let intermediateObservedStatus: string | null = null;

    await upsertProcessingJob({
      idempotencyKey: retryTestKey,
      jobType: "EMAIL_PROCESS",
      status: "QUEUED",
    });
    await upsertProcessingJob({
      idempotencyKey: permanentFailKey,
      jobType: "EMAIL_PROCESS",
      status: "QUEUED",
    });

    // Dedicated queue name within isolated Redis DB 5 for deterministic fault-injection test
    const faultQueueName = "phase11-fault-test";
    const faultQueue = getQueue(faultQueueName);
    const faultWorker = new Worker(
      faultQueueName,
      async (job) => {
        const key = String(job.data.key);
        await markJobRunning(key);
        try {
          if (job.data.mode === "transient") {
            transientCalls += 1;
            if (transientCalls === 1) {
              throw new Error("Simulated transient network error");
            }
            await markJobCompleted(key, { recoveredOnAttempt: transientCalls });
            return { ok: true };
          }
          throw new Error("Simulated permanent unrecoverable error");
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          if (isFinalJobAttempt(job)) {
            await markJobFailed(key, msg);
          } else {
            await markJobRetryPending(key, msg);
            if (job.data.mode === "transient") {
              const snap = await prisma.processingJob.findUnique({ where: { idempotencyKey: key } });
              intermediateObservedStatus = snap?.status ?? null;
            }
          }
          throw err;
        }
      },
      { connection: getRedisConnectionOptions(), concurrency: 1 }
    );

    try {
      await faultQueue.add(
        "transient-case",
        { key: retryTestKey, mode: "transient" },
        { attempts: 3, backoff: { type: "fixed", delay: 300 } }
      );
      await faultQueue.add(
        "permanent-case",
        { key: permanentFailKey, mode: "permanent" },
        { attempts: 2, backoff: { type: "fixed", delay: 250 } }
      );

      await waitUntil(async () => {
        const r1 = await prisma.processingJob.findUnique({ where: { idempotencyKey: retryTestKey } });
        const r2 = await prisma.processingJob.findUnique({ where: { idempotencyKey: permanentFailKey } });
        return r1?.status === "COMPLETED" && r2?.status === "FAILED";
      }, 20_000, "retry recovery & permanent failure completion");

      const retryJobFinal = await prisma.processingJob.findUniqueOrThrow({ where: { idempotencyKey: retryTestKey } });
      const permJobFinal = await prisma.processingJob.findUniqueOrThrow({ where: { idempotencyKey: permanentFailKey } });
      assert.notEqual(intermediateObservedStatus, "FAILED", "Intermediate retry must NOT be recorded as terminal FAILED");
      assert.equal(intermediateObservedStatus, "QUEUED");
      assert.equal(retryJobFinal.attempts, 2);
      assert.equal(permJobFinal.status, "FAILED");
      assert.equal(permJobFinal.attempts, 2);
    } finally {
      await faultWorker.close();
      void retryQueue;
    }

    // ------------------------------------------------------------------
    // 5. Worker restart recovery + Multi-EML concurrency + Cross-tenant isolation
    // ------------------------------------------------------------------
    // Stop workers cleanly while queueing jobs so pending jobs accumulate in Redis `waiting` state
    await Promise.all([
      emailWorker.close(),
      securityWorker.close(),
      documentWorker.close(),
    ]);

    const [emlAlice3, emlBob1, emlCorruptOnly] = await Promise.all([
      uploadEmlFile(
        {
          originalname: "alice-concurrent.eml",
          mimetype: "message/rfc822",
          buffer: buildEmlBuffer({
            from: "alice3@alpha.test",
            subject: "Concurrent Alice Copy",
            attachments: [{ filename: "alpha-concurrent.pdf", contentType: "application/pdf", content: pdfAlphaBuf }],
          }),
        },
        { actor: tenantA, scanner: cleanScanner }
      ),
      uploadEmlFile(
        {
          originalname: "bob-concurrent.eml",
          mimetype: "message/rfc822",
          buffer: buildEmlBuffer({
            from: "bob1@beta.test",
            subject: "Concurrent Bob Copy",
            attachments: [{ filename: "alpha.pdf", contentType: "application/pdf", content: pdfAlphaBuf }],
          }),
        },
        { actor: tenantB, scanner: cleanScanner }
      ),
      uploadEmlFile(
        {
          originalname: "corrupt-only.eml",
          mimetype: "message/rfc822",
          buffer: buildEmlBuffer({
            from: "bad@alpha.test",
            subject: "Only Corrupted PDF",
            attachments: [{ filename: "bad.pdf", contentType: "application/pdf", content: corruptPdfBuf }],
          }),
        },
        { actor: tenantA, scanner: cleanScanner }
      ),
    ]);

    // Enqueue while workers are stopped
    await Promise.all([
      enqueueEmailProcessing({ emailId: emlAlice3.id, skipEmbeddings: true, asyncFanOut: true }),
      enqueueEmailProcessing({ emailId: emlBob1.id, skipEmbeddings: true, asyncFanOut: true }),
      enqueueEmailProcessing({ emailId: emlCorruptOnly.id, skipEmbeddings: true, asyncFanOut: true }),
    ]);

    const countsWhileStopped = await getQueue(QUEUE_NAMES.EMAIL).getJobCounts();
    assert.ok(countsWhileStopped.waiting >= 3, `Expected waiting jobs while workers stopped, got ${JSON.stringify(countsWhileStopped)}`);

    // Restart fresh worker instances
    emailWorker = createEmailWorker();
    securityWorker = createSecurityWorker();
    documentWorker = createDocumentBridgeWorker();
    attachLoggers(emailWorker, "email-restarted");
    attachLoggers(securityWorker, "security-restarted");
    attachLoggers(documentWorker, "document-restarted");

    await waitUntil(async () => {
      const bobDoc = await prisma.document.findFirst({
        where: { tenantId: "tenant-b", ownerId: "bob", fileHash: pdfAlphaHash },
      });
      const a3Att = await prisma.attachment.findFirst({ where: { emailId: emlAlice3.id } });
      const badAtt = await prisma.attachment.findFirst({ where: { emailId: emlCorruptOnly.id } });
      return (
        bobDoc?.status === "COMPLETED" &&
        a3Att?.documentId === docA.id &&
        badAtt?.scanStatus === "ERROR"
      );
    }, 180_000, "restarted workers drain multi-EML concurrent batch");

    const bobDoc = await prisma.document.findFirstOrThrow({
      where: { tenantId: "tenant-b", ownerId: "bob", fileHash: pdfAlphaHash },
    });
    assert.notEqual(bobDoc.id, docA.id, "Tenant B must have separate isolated Document");

    // Collect final queue counts across all 4 production queues + fault queue
    const queueCounts = {
      email: await getQueue(QUEUE_NAMES.EMAIL).getJobCounts(),
      security: await getQueue(QUEUE_NAMES.SECURITY).getJobCounts(),
      document: await getQueue(QUEUE_NAMES.DOCUMENT).getJobCounts(),
      embedding: await getQueue(QUEUE_NAMES.EMBEDDING).getJobCounts(),
      faultTest: await faultQueue.getJobCounts(),
    };

    // Confirm ZERO embedding worker activity
    assert.equal(queueCounts.embedding.waiting, 0);
    assert.equal(queueCounts.embedding.active, 0);
    assert.equal(queueCounts.embedding.completed, 0);

    const dbSummary = {
      emails: await prisma.email.count(),
      emailUploadOccurrences: await prisma.emailUploadOccurrence.count(),
      attachments: await prisma.attachment.count(),
      documents: await prisma.document.count(),
      pages: await prisma.documentPage.count(),
      chunks: await prisma.documentChunk.count(),
      embeddedChunks: Number(
        (await prisma.$queryRawUnsafe<Array<{ cnt: string }>>(`SELECT COUNT(embedding)::text AS cnt FROM "DocumentChunk"`))[0].cnt
      ),
      processingJobsByTypeStatus: await prisma.processingJob.groupBy({
        by: ["jobType", "status"],
        _count: { _all: true },
      }),
    };

    assert.equal(dbSummary.embeddedChunks, 0, "Zero embeddings must be generated in Phase 1.1");

    console.log(
      JSON.stringify(
        {
          success: true,
          totalDurationMs: Math.round((performance.now() - suiteStart) * 100) / 100,
          baselineClamScan: baselineScan,
          countsWhileWorkersStopped: countsWhileStopped,
          finalQueueCounts: queueCounts,
          retryVerification: {
            intermediateObservedStatus,
            transientRecoveredAttempts: 2,
            permanentFailedStatus: "FAILED",
          },
          dbSummary,
          workerEventCount: workerEvents.length,
          workerEvents,
        },
        null,
        2
      )
    );
  } finally {
    await Promise.all([
      emailWorker.close().catch(() => {}),
      securityWorker.close().catch(() => {}),
      documentWorker.close().catch(() => {}),
    ]);
    await closeAllQueues().catch(() => {});
    await prisma.$disconnect().catch(() => {});
    await rm(fixtureDir, { recursive: true, force: true }).catch(() => {});
  }
}

async function runOrchestrator() {
  const rawUrl = process.env.DATABASE_URL;
  if (!rawUrl) throw new Error("DATABASE_URL missing");

  const adminUrl = new URL(rawUrl);
  adminUrl.pathname = "/postgres";
  adminUrl.search = "";

  const testUrl = new URL(rawUrl);
  testUrl.pathname = `/${TEST_DB_NAME}`;
  testUrl.search = "";

  const redisBaseUrl = process.env.REDIS_URL || "redis://127.0.0.1:6379";
  const parsedRedis = new URL(redisBaseUrl);
  const isolatedRedisUrl = `${parsedRedis.protocol}//${parsedRedis.host}/${ISOLATED_REDIS_DB}`;

  // Inspect Redis before test: confirm DB 0 intact and DB 5 empty
  const redis0 = new Redis({ host: parsedRedis.hostname, port: Number(parsedRedis.port || 6379), db: 0, lazyConnect: true });
  const redis5 = new Redis({ host: parsedRedis.hostname, port: Number(parsedRedis.port || 6379), db: ISOLATED_REDIS_DB, lazyConnect: true });

  await redis0.connect();
  await redis5.connect();
  const db0SizeBefore = await redis0.dbsize();
  const db5SizeBefore = await redis5.dbsize();
  assert.equal(db5SizeBefore, 0, `Isolated Redis DB ${ISOLATED_REDIS_DB} must start empty (has ${db5SizeBefore} keys)`);

  const adminPool = new Pool({ connectionString: adminUrl.toString() });
  const isolatedRoot = await mkdtemp(path.join(os.tmpdir(), "phase11-storage-"));

  try {
    await adminPool.query(
      `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = $1 AND pid <> pg_backend_pid()`,
      [TEST_DB_NAME]
    );
    await adminPool.query(`DROP DATABASE IF EXISTS "${TEST_DB_NAME}"`);
    await adminPool.query(`CREATE DATABASE "${TEST_DB_NAME}"`);

    const testPool = new Pool({ connectionString: testUrl.toString() });
    await testPool.query(`CREATE EXTENSION IF NOT EXISTS vector`);
    await testPool.end();

    await execFileAsync(process.execPath, [PRISMA_CLI_JS, "migrate", "deploy"], {
      env: { ...process.env, DATABASE_URL: testUrl.toString() },
    });

    const { stdout, stderr } = await execFileAsync(
      process.execPath,
      ["--import", "tsx", "scripts/test-bullmq-phase11-live.ts", "--worker"],
      {
        env: {
          ...process.env,
          DATABASE_URL: testUrl.toString(),
          REDIS_URL: isolatedRedisUrl,
          REDIS_DB: String(ISOLATED_REDIS_DB),
          STORAGE_ROOT: path.join(isolatedRoot, "storage"),
          QUARANTINE_PATH: path.join(isolatedRoot, "quarantine"),
          AUTH_TOKEN_SECRET: "phase11-live-secret",
          REQUIRE_AUTH: "true",
        },
        maxBuffer: 10 * 1024 * 1024,
      }
    );

    if (stderr.trim()) {
      console.error(stderr);
    }

    const db0SizeAfter = await redis0.dbsize();
    assert.equal(db0SizeAfter, db0SizeBefore, "Production Redis DB 0 key count must remain unchanged!");
    console.log(
      JSON.stringify(
        {
          redisIsolation: {
            isolatedRedisDb: ISOLATED_REDIS_DB,
            db0KeysBefore: db0SizeBefore,
            db0KeysAfter: db0SizeAfter,
            db5KeysBefore: db5SizeBefore,
          },
          workerRunOutput: JSON.parse(stdout),
        },
        null,
        2
      )
    );
  } finally {
    // Clean up ONLY isolated Redis DB 5 and isolated test DB (never flush DB 0!)
    await redis5.flushdb().catch(() => {});
    await redis0.quit().catch(() => {});
    await redis5.quit().catch(() => {});

    await adminPool
      .query(
        `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = $1 AND pid <> pg_backend_pid()`,
        [TEST_DB_NAME]
      )
      .catch(() => {});
    await adminPool.query(`DROP DATABASE IF EXISTS "${TEST_DB_NAME}"`).catch(() => {});
    await adminPool.end();
    await rm(isolatedRoot, { recursive: true, force: true }).catch(() => {});
  }
}

if (process.argv.includes("--worker")) {
  runLiveBullmqWorkerSuite().catch((err) => {
    console.error("Live BullMQ worker suite failed:", err);
    process.exit(1);
  });
} else {
  runOrchestrator().catch((err) => {
    console.error("Phase 1.1 orchestrator failed:", err);
    process.exit(1);
  });
}
