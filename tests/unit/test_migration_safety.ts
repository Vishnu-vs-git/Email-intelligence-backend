import assert from "node:assert/strict";
import test from "node:test";
import type Redis from "ioredis";

import { ApiError } from "../../src/utils/api-error.js";
import {
  acquireStrictDocumentMigrationLock,
  acquireStrictMigrationLocks,
  isRetrievalPausedByMigration,
  MigrationLockError,
} from "../../src/services/embedding/embedding-migration-guard.js";
import { searchSimilarChunks } from "../../src/services/retrieval/vector-search.service.js";
import {
  evaluateCorpusVerification,
  evaluateOllamaMigrationSnapshot,
  runCorpusGeminiToOllamaMigration,
  runGeminiToOllamaMigration,
  type MigrationBackupChunk,
  type MigrationSourceChunk,
} from "../../src/services/embedding/embedding-migration.service.js";

function makeVector(marker: number, dims = 768): number[] {
  const vec = new Array<number>(dims).fill(0.001);
  vec[0] = marker;
  return vec;
}

function makeVectorText(marker: number, dims = 768): string {
  return JSON.stringify(makeVector(marker, dims));
}

test("searchSimilarChunks blocks retrieval with HTTP 503 when paused or mixed/mismatched providers exist", async () => {
  // 1. Paused via migration guard -> 503
  await assert.rejects(
    () =>
      searchSimilarChunks("total assets", 5, { documentId: "doc-1" }, {
        checkRetrievalPause: async () => ({
          paused: true,
          reason: "Migration in progress",
        }),
      }),
    (err: unknown) => err instanceof ApiError && err.statusCode === 503
  );

  // 2. Paused via RETRIEVAL_PAUSED env var
  const prevPaused = process.env.RETRIEVAL_PAUSED;
  process.env.RETRIEVAL_PAUSED = "true";
  try {
    const state = await isRetrievalPausedByMigration();
    assert.equal(state.paused, true);
  } finally {
    if (prevPaused === undefined) delete process.env.RETRIEVAL_PAUSED;
    else process.env.RETRIEVAL_PAUSED = prevPaused;
  }

  // 3. Mixed Gemini + Ollama vectors in DB -> 503
  await assert.rejects(
    () =>
      searchSimilarChunks("total assets", 5, undefined, {
        checkRetrievalPause: async () => ({ paused: false }),
        getActiveProvider: () => "ollama",
        getStoredProviders: async () => ["gemini", "ollama"],
      }),
    (err: unknown) =>
      err instanceof ApiError &&
      err.statusCode === 503 &&
      /Mixed embedding providers/i.test(err.message)
  );

  // 4. Provider mismatch (querying Ollama against Gemini vectors) -> 503
  await assert.rejects(
    () =>
      searchSimilarChunks("total assets", 5, undefined, {
        checkRetrievalPause: async () => ({ paused: false }),
        getActiveProvider: () => "ollama",
        getStoredProviders: async () => ["gemini"],
      }),
    (err: unknown) =>
      err instanceof ApiError &&
      err.statusCode === 503 &&
      /Embedding provider mismatch/i.test(err.message)
  );

  // 5. Consistent Ollama provider + stored Ollama vectors -> executes query embedding with RETRIEVAL_QUERY
  let capturedTaskType = "";
  const hits = await searchSimilarChunks("total assets", 3, undefined, {
    checkRetrievalPause: async () => ({ paused: false }),
    getActiveProvider: () => "ollama",
    getStoredProviders: async () => ["ollama"],
    embedQuery: async (_q, taskType) => {
      capturedTaskType = taskType;
      return makeVector(0.5);
    },
    querySimilarRows: async () => [
      {
        id: "chunk-1",
        content: "Total assets £28,873m",
        contentType: "FINANCIAL_TABLE",
        headingContext: "SoFP",
        confidence: 96,
        distance: 0.12,
        pageNumber: 144,
        documentId: "doc-1",
        documentName: "Financial.pdf",
      },
    ],
  });
  assert.equal(capturedTaskType, "RETRIEVAL_QUERY");
  assert.equal(hits.length, 1);
  assert.equal(hits[0].pageNumber, 144);
});

test("acquireStrictDocumentMigrationLock fails safely if Redis is unavailable or lock is already held", async () => {
  await assert.rejects(
    () =>
      acquireStrictDocumentMigrationLock("doc-1", {
        redisClientFactory: () =>
          ({
            connect: async () => {
              throw new Error("ECONNREFUSED 127.0.0.1:6379");
            },
            quit: async () => "OK",
          }) as unknown as Redis,
      }),
    (err: unknown) =>
      err instanceof MigrationLockError && /Redis is required/i.test(err.message)
  );

  await assert.rejects(
    () =>
      acquireStrictDocumentMigrationLock("doc-1", {
        redisClientFactory: () =>
          ({
            connect: async () => {},
            ping: async () => "PONG",
            set: async () => null, // Lock already held by another worker
            quit: async () => "OK",
          }) as unknown as Redis,
      }),
    (err: unknown) =>
      err instanceof MigrationLockError && /already locked/i.test(err.message)
  );
});

test("runGeminiToOllamaMigration validates backup, resumes cleanly, halts safely on failure, and skips migrated chunks", async () => {
  const sourceChunks: MigrationSourceChunk[] = Array.from(
    { length: 12 },
    (_, i) => ({
      chunkId: `00000000-0000-0000-0000-${String(i + 1).padStart(12, "0")}`,
      pageNumber: i + 1,
      chunkIndex: 0,
      content: `Financial chunk #${i + 1}`,
      contentHash: `hash-${i + 1}`,
      embeddingStatus: "COMPLETED",
      metadata: { file_name: "Financial.pdf", page_number: i + 1 },
      vectorText: makeVectorText(i + 1),
      vectorDims: 768,
    })
  );

  const backupChunks: MigrationBackupChunk[] = sourceChunks.map((s) => ({
    chunkId: s.chunkId,
    documentId: "doc-fin",
    embeddingStatus: "COMPLETED",
    contentHash: s.contentHash,
    originalMetadata: { ...(s.metadata as Record<string, unknown>) },
    originalProvider: "gemini",
    originalModel: "gemini-embedding-001",
    vectorText: s.vectorText,
    vectorDims: 768,
  }));

  // 1. Refuse incomplete backup
  await assert.rejects(
    () =>
      runGeminiToOllamaMigration({
        documentId: "doc-fin",
        expectedChunkCount: 12,
        deps: {
          acquireLock: async () => async () => {},
          checkOllamaReady: async () => {},
          findDocument: async () => ({
            id: "doc-fin",
            originalName: "Financial.pdf",
            pageCount: 254,
          }),
          loadSourceChunks: async () => sourceChunks,
          loadBackupChunks: async () => backupChunks.slice(0, 11),
        },
      }),
    /Backup chunk count mismatch/
  );

  // 2. Simulate interruption on batch 2 (chunks 6..10), keeping batch 1 (chunks 1..5) persisted
  let lockReleasedOnFail = false;
  let batchAttempt = 0;

  await assert.rejects(
    () =>
      runGeminiToOllamaMigration({
        documentId: "doc-fin",
        expectedChunkCount: 12,
        batchSize: 5,
        deps: {
          acquireLock: async () => async () => {
            lockReleasedOnFail = true;
          },
          checkOllamaReady: async () => {},
          findDocument: async () => ({
            id: "doc-fin",
            originalName: "Financial.pdf",
            pageCount: 254,
          }),
          loadSourceChunks: async () => sourceChunks,
          loadBackupChunks: async () => backupChunks,
          markChunksProcessing: async (ids) => {
            for (const ch of sourceChunks) {
              if (ids.includes(ch.chunkId)) ch.embeddingStatus = "PROCESSING";
            }
          },
          markChunksFailed: async (ids) => {
            for (const ch of sourceChunks) {
              if (ids.includes(ch.chunkId)) ch.embeddingStatus = "FAILED";
            }
          },
          generateBatch: async (texts) => {
            batchAttempt += 1;
            if (batchAttempt === 2) {
              throw new Error("Simulated Ollama crash");
            }
            return texts.map((_, idx) => makeVector(100 + idx));
          },
          persistBatch: async (items, prov) => {
            for (const item of items) {
              const ch = sourceChunks.find((s) => s.chunkId === item.chunkId)!;
              ch.embeddingStatus = "COMPLETED";
              ch.vectorText = JSON.stringify(item.embedding);
              ch.metadata = {
                ...(ch.metadata as Record<string, unknown>),
                embeddingProvider: prov.embeddingProvider,
                embeddingModel: prov.embeddingModel,
                embeddedAt: prov.embeddedAt,
              };
            }
            return items.length;
          },
        },
      }),
    (err: unknown) => {
      const e = err as Error & { stats?: { succeeded: number; failed: number; remaining: number } };
      return (
        /Migration stopped cleanly/.test(e.message) &&
        e.stats?.succeeded === 5 &&
        e.stats?.failed === 5 &&
        e.stats?.remaining === 7
      );
    }
  );
  assert.equal(lockReleasedOnFail, true);
  assert.equal(sourceChunks[5].embeddingStatus, "FAILED");

  // 3. Resume migration -> skips already-migrated first 5 chunks, migrates remaining 7 (5 + 2)
  const resumedBatches: number[] = [];
  const resumeStats = await runGeminiToOllamaMigration({
    documentId: "doc-fin",
    expectedChunkCount: 12,
    batchSize: 5,
    deps: {
      acquireLock: async () => async () => {},
      checkOllamaReady: async () => {},
      findDocument: async () => ({
        id: "doc-fin",
        originalName: "Financial.pdf",
        pageCount: 254,
      }),
      loadSourceChunks: async () => sourceChunks,
      loadBackupChunks: async () => backupChunks,
      markChunksProcessing: async (ids) => {
        for (const ch of sourceChunks) {
          if (ids.includes(ch.chunkId)) ch.embeddingStatus = "PROCESSING";
        }
      },
      markChunksFailed: async () => {},
      generateBatch: async (texts) => {
        resumedBatches.push(texts.length);
        return texts.map((_, idx) => makeVector(200 + idx));
      },
      persistBatch: async (items, prov) => {
        for (const item of items) {
          const ch = sourceChunks.find((s) => s.chunkId === item.chunkId)!;
          ch.embeddingStatus = "COMPLETED";
          ch.vectorText = JSON.stringify(item.embedding);
          ch.metadata = {
            ...(ch.metadata as Record<string, unknown>),
            embeddingProvider: prov.embeddingProvider,
            embeddingModel: prov.embeddingModel,
            embeddedAt: prov.embeddedAt,
          };
        }
        return items.length;
      },
    },
  });

  assert.equal(resumeStats.skippedAlreadyMigrated, 5);
  assert.equal(resumeStats.pendingToMigrate, 7);
  assert.equal(resumeStats.succeeded, 7);
  assert.equal(resumeStats.failed, 0);
  assert.deepEqual(resumedBatches, [5, 2]);

  // 4. Independent snapshot verification passes on completed migration
  const verification = evaluateOllamaMigrationSnapshot({
    documentId: "doc-fin",
    expectedChunkCount: 12,
    sourceChunks,
    backupChunks,
    totalPages: 12,
    completedPages: 12,
  });
  assert.equal(verification.passed, true);
  assert.equal(verification.ollamaProviderCount, 12);
  assert.equal(verification.geminiOrMissingProvenanceCount, 0);
  assert.equal(verification.preservedOriginalMetadataMismatchCount, 0);

  // 5. Independent snapshot verification fails if any chunk still has Gemini provenance
  const mixedCopy = sourceChunks.map((c, idx) =>
    idx === 11 ? { ...c, metadata: { file_name: "Financial.pdf" } } : c
  );
  const mixedReport = evaluateOllamaMigrationSnapshot({
    documentId: "doc-fin",
    expectedChunkCount: 12,
    sourceChunks: mixedCopy,
    backupChunks,
    totalPages: 12,
    completedPages: 12,
  });
  assert.equal(mixedReport.passed, false);
  assert.equal(mixedReport.geminiOrMissingProvenanceCount, 1);
});

test("runCorpusGeminiToOllamaMigration migrates both documents under shared locks and verifies global corpus invariants", async () => {
  const lockedDocIds: string[][] = [];
  let releasedSharedLocks = false;

  const docAChunks: MigrationSourceChunk[] = Array.from({ length: 6 }, (_, i) => ({
    chunkId: `00000000-0000-0000-0001-${String(i + 1).padStart(12, "0")}`,
    pageNumber: i + 1,
    chunkIndex: 0,
    content: `Financial doc chunk ${i + 1}`,
    contentHash: `fa-${i + 1}`,
    embeddingStatus: "COMPLETED",
    metadata: { file_name: "Financial.pdf" },
    vectorText: makeVectorText(i + 1),
    vectorDims: 768,
  }));
  const docBChunks: MigrationSourceChunk[] = [
    {
      chunkId: "00000000-0000-0000-0002-000000000001",
      pageNumber: 1,
      chunkIndex: 0,
      content: "Cloud computing provides scalable computing resources over the internet.",
      contentHash: null,
      embeddingStatus: "COMPLETED",
      metadata: null,
      vectorText: makeVectorText(99),
      vectorDims: 768,
    },
  ];

  const makeBackups = (docId: string, rows: MigrationSourceChunk[]): MigrationBackupChunk[] =>
    rows.map((s) => ({
      chunkId: s.chunkId,
      documentId: docId,
      embeddingStatus: "COMPLETED",
      contentHash: s.contentHash,
      originalMetadata: s.metadata ? { ...(s.metadata as Record<string, unknown>) } : null,
      originalProvider: "gemini",
      originalModel: "gemini-embedding-001",
      vectorText: s.vectorText,
      vectorDims: 768,
    }));

  const backupsMap = new Map<string, MigrationBackupChunk[]>([
    ["doc-fin", makeBackups("doc-fin", docAChunks)],
    ["doc-test", makeBackups("doc-test", docBChunks)],
  ]);
  const sourcesMap = new Map<string, MigrationSourceChunk[]>([
    ["doc-fin", docAChunks],
    ["doc-test", docBChunks],
  ]);

  // 1. Acquire failure on second doc lock releases first doc lock cleanly
  const releasedKeys: string[] = [];
  await assert.rejects(
    () =>
      acquireStrictMigrationLocks(["doc-z", "doc-a"], {
        redisClientFactory: () =>
          ({
            connect: async () => {},
            ping: async () => "PONG",
            set: async (key: string) =>
              key.endsWith("doc-a") ? "OK" : null,
            eval: async (_script: string, _numKeys: number, key: string) => {
              releasedKeys.push(key);
              return 1;
            },
            quit: async () => "OK",
          }) as unknown as Redis,
      }),
    (err: unknown) => err instanceof MigrationLockError
  );
  assert.deepEqual(releasedKeys, ["embed:doc-lock:doc-a"]);

  // 2. Full two-document migration runs sequentially under one shared lock/pause
  const corpusStats = await runCorpusGeminiToOllamaMigration({
    targets: [
      { documentId: "doc-fin", expectedChunkCount: 6, label: "Financial.pdf", requireCompletedPages: true },
      { documentId: "doc-test", expectedChunkCount: 1, label: "test-document.pdf", requireCompletedPages: false },
    ],
    batchSize: 5,
    deps: {
      acquireLocks: async (docIds) => {
        lockedDocIds.push(docIds);
        return async () => {
          releasedSharedLocks = true;
        };
      },
      checkOllamaReady: async () => {},
      findDocument: async (docId) => ({
        id: docId,
        originalName: docId === "doc-fin" ? "Financial.pdf" : "test-document.pdf",
        pageCount: docId === "doc-fin" ? 6 : null,
      }),
      loadSourceChunks: async (docId) => sourcesMap.get(docId)!,
      loadBackupChunks: async (docId) => backupsMap.get(docId)!,
      markChunksProcessing: async () => {},
      markChunksFailed: async () => {},
      generateBatch: async (texts) => texts.map((_, idx) => makeVector(500 + idx)),
      persistBatch: async (items, prov) => {
        for (const item of items) {
          const all = [...docAChunks, ...docBChunks];
          const ch = all.find((s) => s.chunkId === item.chunkId)!;
          ch.embeddingStatus = "COMPLETED";
          ch.vectorText = JSON.stringify(item.embedding);
          ch.metadata = {
            ...((ch.metadata as Record<string, unknown> | null) ?? {}),
            embeddingProvider: prov.embeddingProvider,
            embeddingModel: prov.embeddingModel,
            embeddedAt: prov.embeddedAt,
          };
        }
        return items.length;
      },
    },
  });

  assert.deepEqual(lockedDocIds, [["doc-fin", "doc-test"]]);
  assert.equal(releasedSharedLocks, true);
  assert.equal(corpusStats.totalChunks, 7);
  assert.equal(corpusStats.succeeded, 7);
  assert.equal(corpusStats.failed, 0);
  assert.equal(corpusStats.documents.length, 2);

  // 3. Evaluate corpus verification (even though test-document.pdf has PENDING page status)
  const finReport = evaluateOllamaMigrationSnapshot({
    documentId: "doc-fin",
    expectedChunkCount: 6,
    requireCompletedPages: true,
    sourceChunks: docAChunks,
    backupChunks: backupsMap.get("doc-fin")!,
    totalPages: 6,
    completedPages: 6,
  });
  const testDocReport = evaluateOllamaMigrationSnapshot({
    documentId: "doc-test",
    expectedChunkCount: 1,
    requireCompletedPages: false,
    sourceChunks: docBChunks,
    backupChunks: backupsMap.get("doc-test")!,
    totalPages: 1,
    completedPages: 0,
  });

  const corpusVerifyPass = evaluateCorpusVerification({
    expectedTotalChunks: 7,
    documentReports: [finReport, testDocReport],
    dbTotals: {
      totalChunksInDb: 7,
      totalNonNullVectorsInDb: 7,
      totalValid768InDb: 7,
      totalOllamaInDb: 7,
      totalNomicModelInDb: 7,
      totalGeminiOrMissingInDb: 0,
      totalBackupRowsInDb: 7,
    },
  });
  assert.equal(corpusVerifyPass.passed, true);

  // Reject if an extra unmigrated vector exists anywhere in DB
  const corpusVerifyFail = evaluateCorpusVerification({
    expectedTotalChunks: 7,
    documentReports: [finReport, testDocReport],
    dbTotals: {
      totalChunksInDb: 8,
      totalNonNullVectorsInDb: 8,
      totalValid768InDb: 8,
      totalOllamaInDb: 7,
      totalNomicModelInDb: 7,
      totalGeminiOrMissingInDb: 1,
      totalBackupRowsInDb: 7,
    },
  });
  assert.equal(corpusVerifyFail.passed, false);
  assert.ok(corpusVerifyFail.failures.some((f) => /still using Gemini or missing/i.test(f)));
});
