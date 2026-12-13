import assert from "node:assert/strict";
import test from "node:test";
import type { Prisma } from "@prisma/client";

import {
  EmbeddingDocumentLockError,
  generatePendingEmbeddingsForDocument,
  type PendingChunkRecord,
} from "../../src/services/document/document-processing.service.js";
import { OllamaHttpError } from "../../src/services/embedding/ollama-embedding.service.js";
import { storeEmbeddingsBatch } from "../../src/services/embedding/vector.service.js";

function makeVector(marker: number, dims = 768): number[] {
  const vec = new Array<number>(dims).fill(0.001);
  vec[0] = marker;
  return vec;
}

test("storeEmbeddingsBatch validates vectors before opening a transaction", async () => {
  let txOpened = false;
  const neverCalledTx = async () => {
    txOpened = true;
    return 0;
  };

  await assert.rejects(
    () => storeEmbeddingsBatch([], { transactionRunner: neverCalledTx }),
    /batch cannot be empty/i
  );
  await assert.rejects(
    () =>
      storeEmbeddingsBatch(
        [
          { chunkId: "c1", embedding: makeVector(1, 768) },
          { chunkId: "c1", embedding: makeVector(2, 768) },
        ],
        { transactionRunner: neverCalledTx }
      ),
    /Duplicate chunkId/
  );
  await assert.rejects(
    () =>
      storeEmbeddingsBatch([{ chunkId: "c1", embedding: makeVector(1, 512) }], {
        transactionRunner: neverCalledTx,
      }),
    /Expected 768 dimensions/
  );
  await assert.rejects(
    () => {
      const bad = makeVector(1, 768);
      bad[42] = Number.NaN;
      return storeEmbeddingsBatch([{ chunkId: "c1", embedding: bad }], {
        transactionRunner: neverCalledTx,
      });
    },
    /invalid numerical values/
  );
  assert.equal(txOpened, false);
});

test("storeEmbeddingsBatch persists vectors atomically and preserves existing metadata via jsonb merge", async () => {
  interface FakeRow {
    embedding: string | null;
    embeddingStatus: string;
    metadata: Record<string, unknown> | null;
  }

  const fakeTable = new Map<string, FakeRow>([
    [
      "chunk-1",
      {
        embedding: null,
        embeddingStatus: "PROCESSING",
        metadata: { source: "table", pageTag: "p144" },
      },
    ],
    [
      "chunk-2",
      {
        embedding: null,
        embeddingStatus: "PROCESSING",
        metadata: null,
      },
    ],
  ]);

  const txRunner = async <T>(fn: (tx: Prisma.TransactionClient) => Promise<T>) => {
    // Work on a cloned snapshot so thrown errors simulate PostgreSQL transaction rollback.
    const staged = new Map(
      Array.from(fakeTable.entries()).map(([k, v]) => [
        k,
        { ...v, metadata: v.metadata ? { ...v.metadata } : null },
      ])
    );

    const mockTx = {
      $executeRaw: async (strings: TemplateStringsArray, ...values: unknown[]) => {
        const sql = strings.join(" ");
        assert.match(sql, /COALESCE\("metadata", '\{\}'::jsonb\) \|\|/);
        assert.match(sql, /"embeddingStatus" = 'COMPLETED'/);

        const vectorStr = String(values[0]);
        const metaPatch = JSON.parse(String(values[1])) as Record<string, unknown>;
        const chunkId = String(values[2]);

        const row = staged.get(chunkId);
        if (!row) return 0;
        row.embedding = vectorStr;
        row.embeddingStatus = "COMPLETED";
        row.metadata = { ...(row.metadata ?? {}), ...metaPatch };
        return 1;
      },
    } as unknown as Prisma.TransactionClient;

    const result = await fn(mockTx);
    for (const [k, v] of staged.entries()) {
      fakeTable.set(k, v);
    }
    return result;
  };

  const count = await storeEmbeddingsBatch(
    [
      { chunkId: "chunk-1", embedding: makeVector(1.25) },
      { chunkId: "chunk-2", embedding: makeVector(2.5) },
    ],
    {
      provenance: {
        embeddingProvider: "ollama",
        embeddingModel: "nomic-embed-text",
        embeddedAt: "2026-12-13T12:00:00.000Z",
      },
      transactionRunner: txRunner,
    }
  );

  assert.equal(count, 2);
  assert.equal(fakeTable.get("chunk-1")?.embeddingStatus, "COMPLETED");
  assert.deepEqual(fakeTable.get("chunk-1")?.metadata, {
    source: "table",
    pageTag: "p144",
    embeddingProvider: "ollama",
    embeddingModel: "nomic-embed-text",
    embeddedAt: "2026-12-13T12:00:00.000Z",
  });
  assert.deepEqual(fakeTable.get("chunk-2")?.metadata, {
    embeddingProvider: "ollama",
    embeddingModel: "nomic-embed-text",
    embeddedAt: "2026-12-13T12:00:00.000Z",
  });

  // Missing second chunk must roll back the entire failed batch transaction cleanly
  await assert.rejects(
    () =>
      storeEmbeddingsBatch(
        [
          { chunkId: "chunk-1", embedding: makeVector(9.99) },
          { chunkId: "missing-chunk", embedding: makeVector(8.88) },
        ],
        {
          provenance: {
            embeddingProvider: "ollama",
            embeddingModel: "nomic-embed-text",
          },
          transactionRunner: txRunner,
        }
      ),
    /DocumentChunk not found: missing-chunk/
  );

  assert.ok(fakeTable.get("chunk-1")?.embedding?.startsWith("[1.25,"));
});

test("sequential Ollama batches of 5 map each chunk ID to its exact vector", async () => {
  const chunks: PendingChunkRecord[] = Array.from({ length: 12 }, (_, idx) => ({
    id: `chunk-${idx + 1}`,
    chunkIndex: idx,
    content: `Chunk content #${idx + 1}`,
    tokenCount: 15,
    documentPage: { pageNumber: Math.floor(idx / 3) + 1 },
  }));

  const batchSizesSeen: number[] = [];
  let activeCalls = 0;
  let maxConcurrent = 0;
  const persisted = new Map<string, number>();

  const result = await generatePendingEmbeddingsForDocument("doc-seq-1", {
    provider: "ollama",
    batchSize: 5,
    deps: {
      acquireDocumentLock: async () => async () => {},
      reclaimStaleProcessingChunks: async () => 0,
      findPendingChunks: async () => chunks,
      countTotalChunks: async () => 12,
      countCompletedChunks: async () => 0,
      markChunksProcessing: async () => {},
      markChunkFailed: async () => {},
      generateBatch: async (texts) => {
        activeCalls += 1;
        maxConcurrent = Math.max(maxConcurrent, activeCalls);
        batchSizesSeen.push(texts.length);
        try {
          return texts.map((txt) => {
            const num = Number(txt.split("#")[1]);
            return makeVector(num);
          });
        } finally {
          activeCalls -= 1;
        }
      },
      persistBatch: async (items, prov) => {
        assert.equal(prov.embeddingProvider, "ollama");
        assert.equal(prov.embeddingModel, "nomic-embed-text");
        for (const item of items) {
          persisted.set(item.chunkId, item.embedding[0]);
        }
        return items.length;
      },
    },
  });

  assert.equal(maxConcurrent, 1);
  assert.deepEqual(batchSizesSeen, [5, 5, 2]);
  assert.equal(result.generated, 12);
  assert.equal(result.failed, 0);
  assert.equal(result.batchesProcessed, 3);
  for (let i = 1; i <= 12; i++) {
    assert.equal(persisted.get(`chunk-${i}`), i);
  }
});

test("failed batch isolates context-length errors without losing prior batches or truncating content", async () => {
  const chunks: PendingChunkRecord[] = Array.from({ length: 12 }, (_, idx) => ({
    id: `c-${idx + 1}`,
    chunkIndex: idx,
    content: idx === 6 ? "OVERSIZED_TABLE_CHUNK_DO_NOT_TRUNCATE" : `Text ${idx + 1}`,
    tokenCount: idx === 6 ? 2400 : 20,
    documentPage: { pageNumber: idx + 1 },
  }));

  const statuses = new Map<string, string>(chunks.map((c) => [c.id, "PENDING"]));
  const persistedVectors = new Map<string, number[]>();

  const result = await generatePendingEmbeddingsForDocument("doc-ctx-1", {
    provider: "ollama",
    batchSize: 5,
    deps: {
      acquireDocumentLock: async () => async () => {},
      reclaimStaleProcessingChunks: async () => 0,
      findPendingChunks: async () => chunks,
      countTotalChunks: async () => 12,
      countCompletedChunks: async () => 0,
      markChunksProcessing: async (ids) => {
        for (const id of ids) statuses.set(id, "PROCESSING");
      },
      markChunkFailed: async (id) => {
        statuses.set(id, "FAILED");
      },
      generateBatch: async (texts) => {
        if (texts.some((t) => t.includes("OVERSIZED"))) {
          throw new OllamaHttpError(
            400,
            "Ollama /api/embed failed with HTTP 400: input length exceeds the context length"
          );
        }
        return texts.map((_, idx) => makeVector(idx + 1));
      },
      generateSingle: async (text) => {
        if (text.includes("OVERSIZED")) {
          throw new OllamaHttpError(
            400,
            "Ollama /api/embed failed with HTTP 400: input length exceeds the context length"
          );
        }
        return makeVector(100);
      },
      persistBatch: async (items) => {
        for (const item of items) {
          persistedVectors.set(item.chunkId, item.embedding);
          statuses.set(item.chunkId, "COMPLETED");
        }
        return items.length;
      },
    },
  });

  assert.equal(result.generated, 11);
  assert.equal(result.failed, 1);
  assert.equal(result.contextLengthFailures, 1);
  assert.equal(result.unrecoverableChunks.length, 1);
  assert.equal(result.unrecoverableChunks[0].chunkId, "c-7");
  assert.equal(result.unrecoverableChunks[0].reason, "CONTEXT_LENGTH_EXCEEDED");
  assert.equal(chunks[6].content, "OVERSIZED_TABLE_CHUNK_DO_NOT_TRUNCATE");
  assert.equal(statuses.get("c-7"), "FAILED");
  assert.equal(statuses.get("c-1"), "COMPLETED");
  assert.equal(statuses.get("c-6"), "COMPLETED");
  assert.equal(statuses.get("c-12"), "COMPLETED");
  assert.equal(persistedVectors.size, 11);
});

test("interrupted job recovery skips COMPLETED, reclaims stale PROCESSING, and preserves active PROCESSING", async () => {
  const now = Date.now();
  const dbRows = [
    {
      id: "done-1",
      chunkIndex: 0,
      content: "Done 1",
      tokenCount: 5,
      embeddingStatus: "COMPLETED",
      updatedAt: new Date(now - 600_000),
      documentPage: { pageNumber: 1 },
    },
    {
      id: "done-2",
      chunkIndex: 1,
      content: "Done 2",
      tokenCount: 5,
      embeddingStatus: "COMPLETED",
      updatedAt: new Date(now - 600_000),
      documentPage: { pageNumber: 1 },
    },
    {
      id: "stale-proc",
      chunkIndex: 2,
      content: "Orphaned chunk",
      tokenCount: 10,
      embeddingStatus: "PROCESSING",
      updatedAt: new Date(now - 10 * 60_000), // 10m old -> orphaned
      documentPage: { pageNumber: 2 },
    },
    {
      id: "active-proc",
      chunkIndex: 3,
      content: "Actively processing chunk",
      tokenCount: 10,
      embeddingStatus: "PROCESSING",
      updatedAt: new Date(now - 5_000), // 5s old -> active, must NOT be reset
      documentPage: { pageNumber: 2 },
    },
    {
      id: "failed-1",
      chunkIndex: 4,
      content: "Previously failed",
      tokenCount: 10,
      embeddingStatus: "FAILED",
      updatedAt: new Date(now - 30_000),
      documentPage: { pageNumber: 3 },
    },
  ];

  const embeddedIds: string[] = [];

  const result = await generatePendingEmbeddingsForDocument("doc-recover-1", {
    provider: "ollama",
    batchSize: 5,
    staleProcessingMs: 120_000,
    deps: {
      acquireDocumentLock: async () => async () => {},
      reclaimStaleProcessingChunks: async (_docId, staleBefore) => {
        let count = 0;
        for (const r of dbRows) {
          if (r.embeddingStatus === "PROCESSING" && r.updatedAt < staleBefore) {
            r.embeddingStatus = "PENDING";
            count += 1;
          }
        }
        return count;
      },
      findPendingChunks: async () =>
        dbRows.filter((r) =>
          ["PENDING", "FAILED"].includes(r.embeddingStatus)
        ),
      countTotalChunks: async () => dbRows.length,
      countCompletedChunks: async () =>
        dbRows.filter((r) => r.embeddingStatus === "COMPLETED").length,
      markChunksProcessing: async (ids) => {
        for (const r of dbRows) {
          if (ids.includes(r.id)) r.embeddingStatus = "PROCESSING";
        }
      },
      markChunkFailed: async () => {},
      generateBatch: async (texts) => texts.map((_, idx) => makeVector(idx + 1)),
      persistBatch: async (items) => {
        for (const item of items) {
          embeddedIds.push(item.chunkId);
          const row = dbRows.find((r) => r.id === item.chunkId);
          if (row) row.embeddingStatus = "COMPLETED";
        }
        return items.length;
      },
    },
  });

  assert.equal(result.recoveredOrphaned, 1);
  assert.equal(result.skipped, 2);
  assert.equal(result.generated, 2);
  assert.deepEqual(embeddedIds, ["stale-proc", "failed-1"]);
  assert.equal(
    dbRows.find((r) => r.id === "active-proc")?.embeddingStatus,
    "PROCESSING"
  );
});

test("rejects concurrent execution on the same document via document lock and preserves Gemini mode", async () => {
  let releaseFirst!: () => void;
  const firstEntered = new Promise<void>((resolve) => {
    releaseFirst = resolve;
  });
  let unblockFirst!: () => void;
  const holdFirst = new Promise<void>((resolve) => {
    unblockFirst = resolve;
  });

  const firstRun = generatePendingEmbeddingsForDocument("doc-lock-test", {
    provider: "gemini",
    deps: {
      reclaimStaleProcessingChunks: async () => 0,
      findPendingChunks: async () => [
        { id: "g-1", chunkIndex: 0, content: "Gemini chunk", tokenCount: 4 },
      ],
      countTotalChunks: async () => 1,
      countCompletedChunks: async () => 0,
      markChunksProcessing: async () => {},
      markChunkFailed: async () => {},
      generateSingle: async () => {
        releaseFirst();
        await holdFirst;
        return makeVector(7);
      },
      persistSingle: async () => {},
    },
  });

  await firstEntered;

  await assert.rejects(
    () =>
      generatePendingEmbeddingsForDocument("doc-lock-test", {
        provider: "gemini",
        deps: {
          reclaimStaleProcessingChunks: async () => 0,
          findPendingChunks: async () => [],
          countTotalChunks: async () => 1,
          countCompletedChunks: async () => 0,
        },
      }),
    (err: unknown) => err instanceof EmbeddingDocumentLockError
  );

  unblockFirst();
  const res = await firstRun;
  assert.equal(res.provider, "gemini");
  assert.equal(res.batchSize, 1);
  assert.equal(res.generated, 1);
});
