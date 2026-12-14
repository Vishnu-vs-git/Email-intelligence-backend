import { randomUUID } from "node:crypto";
import Redis from "ioredis";
import prisma from "../../config/database.js";
import { env } from "../../config/env.js";
import { getRedisConnectionOptions } from "../../config/redis.js";
import { ApiError } from "../../utils/api-error.js";
import { extractAndStoreAttachments } from "../email/attachment-extraction.service.js";
import { secureAttachment } from "../security/attachment-security.service.js";
import { approveAttachment } from "../storage/approved-storage.service.js";
import {
  generateEmbedding,
  generateEmbeddingsBatch,
  getActiveEmbeddingProvider,
  type EmbeddingGenerationOptions,
  type EmbeddingProvider,
} from "../embedding/embedding.service.js";
import { isOllamaContextLengthError } from "../embedding/ollama-embedding.service.js";
import {
  storeEmbedding,
  storeEmbeddingsBatch,
  type BatchEmbeddingItem,
  type EmbeddingProvenanceMetadata,
} from "../embedding/vector.service.js";
import {
  createOrReuseDocumentForAttachment,
  linkOrCreateDocumentForAttachment,
  persistDocumentExtraction,
} from "../../repositories/document.repository.js";
import { runPythonDocumentExtraction } from "../../workers/document-worker/python-runner.service.js";

export interface DocumentProcessingOptions {
  pages?: string;
  skipEmbeddings?: boolean;
}

export interface UnrecoverableChunkReport {
  chunkId: string;
  pageNumber?: number;
  chunkIndex?: number;
  contentLength: number;
  tokenCount: number | null;
  reason: "CONTEXT_LENGTH_EXCEEDED" | "EMBEDDING_FAILED";
  error: string;
}

export interface EmbeddingBatchRunResult {
  generated: number;
  failed: number;
  skipped: number;
  recoveredOrphaned: number;
  batchesProcessed: number;
  contextLengthFailures: number;
  unrecoverableChunks: UnrecoverableChunkReport[];
  provider: EmbeddingProvider;
  model: string;
  batchSize: number;
}

export interface PendingChunkRecord {
  id: string;
  chunkIndex: number;
  content: string;
  tokenCount: number | null;
  documentPage?: { pageNumber: number } | null;
}

export interface EmbeddingRunDependencies {
  acquireDocumentLock?: (
    documentId: string
  ) => Promise<() => Promise<void>>;
  countTotalChunks?: (documentId: string) => Promise<number>;
  countCompletedChunks?: (documentId: string) => Promise<number>;
  reclaimStaleProcessingChunks?: (
    documentId: string,
    staleBefore: Date
  ) => Promise<number>;
  findPendingChunks?: (documentId: string) => Promise<PendingChunkRecord[]>;
  markChunksProcessing?: (chunkIds: string[]) => Promise<void>;
  markChunkFailed?: (chunkId: string) => Promise<void>;
  generateSingle?: (
    text: string,
    taskType: "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY",
    options?: EmbeddingGenerationOptions
  ) => Promise<number[]>;
  generateBatch?: (
    texts: string[],
    taskType: "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY",
    options?: EmbeddingGenerationOptions
  ) => Promise<number[][]>;
  persistSingle?: (chunkId: string, embedding: number[]) => Promise<void>;
  persistBatch?: (
    items: BatchEmbeddingItem[],
    provenance: EmbeddingProvenanceMetadata
  ) => Promise<number>;
}

export interface GeneratePendingEmbeddingsOptions {
  provider?: EmbeddingProvider;
  batchSize?: number;
  staleProcessingMs?: number;
  embeddingOptions?: EmbeddingGenerationOptions;
  deps?: EmbeddingRunDependencies;
}

export class EmbeddingDocumentLockError extends Error {
  readonly documentId: string;

  constructor(documentId: string) {
    super(
      `Embedding generation is already locked by another worker for document ${documentId}`
    );
    this.name = "EmbeddingDocumentLockError";
    this.documentId = documentId;
  }
}

const DEFAULT_STALE_PROCESSING_MS = Number(
  process.env.EMBEDDING_STALE_PROCESSING_MS || 120_000
);
const LOCK_TTL_MS = 300_000;
const LOCK_RENEW_INTERVAL_MS = 60_000;
const activeInProcessDocumentLocks = new Set<string>();

const RELEASE_REDIS_LOCK_LUA = `
if redis.call("get", KEYS[1]) == ARGV[1] then
  return redis.call("del", KEYS[1])
else
  return 0
end
`;

const EXTEND_REDIS_LOCK_LUA = `
if redis.call("get", KEYS[1]) == ARGV[1] then
  return redis.call("pexpire", KEYS[1], ARGV[2])
else
  return 0
end
`;

async function defaultAcquireDocumentLock(
  documentId: string
): Promise<() => Promise<void>> {
  if (activeInProcessDocumentLocks.has(documentId)) {
    throw new EmbeddingDocumentLockError(documentId);
  }
  activeInProcessDocumentLocks.add(documentId);

  const lockKey = `embed:doc-lock:${documentId}`;
  const lockToken = randomUUID();
  let redisClient: Redis | null = null;
  let renewTimer: ReturnType<typeof setInterval> | null = null;

  try {
    const client = new Redis({
      ...getRedisConnectionOptions(),
      maxRetriesPerRequest: 1,
      connectTimeout: 500,
      lazyConnect: true,
      retryStrategy: () => null,
    });
    client.on("error", () => {
      // Handled safely via fallback if Redis is unavailable.
    });

    try {
      await client.connect();
      const acquired = await client.set(
        lockKey,
        lockToken,
        "PX",
        LOCK_TTL_MS,
        "NX"
      );
      if (acquired !== "OK") {
        await client.quit().catch(() => {});
        activeInProcessDocumentLocks.delete(documentId);
        throw new EmbeddingDocumentLockError(documentId);
      }
      redisClient = client;
      renewTimer = setInterval(() => {
        redisClient
          ?.eval(EXTEND_REDIS_LOCK_LUA, 1, lockKey, lockToken, String(LOCK_TTL_MS))
          .catch(() => {});
      }, LOCK_RENEW_INTERVAL_MS);
      renewTimer.unref();
    } catch (err) {
      if (err instanceof EmbeddingDocumentLockError) {
        throw err;
      }
      await client.quit().catch(() => {});
      // Redis unavailable (e.g. sync fallback mode): rely on in-process lock + stale guard.
    }
  } catch (err) {
    if (err instanceof EmbeddingDocumentLockError) {
      throw err;
    }
  }

  let released = false;
  return async () => {
    if (released) return;
    released = true;
    if (renewTimer) {
      clearInterval(renewTimer);
      renewTimer = null;
    }
    try {
      if (redisClient) {
        await redisClient
          .eval(RELEASE_REDIS_LOCK_LUA, 1, lockKey, lockToken)
          .catch(() => {});
        await redisClient.quit().catch(() => {});
      }
    } finally {
      activeInProcessDocumentLocks.delete(documentId);
    }
  };
}

function resolveBatchSize(
  provider: EmbeddingProvider,
  explicitBatchSize?: number
): number {
  if (provider === "gemini") {
    return 1;
  }
  const size = Number(
    explicitBatchSize ??
      process.env.OLLAMA_EMBEDDING_BATCH_SIZE ??
      env.ollamaEmbeddingBatchSize
  );
  if (!Number.isInteger(size) || size <= 0) {
    throw new Error(`Invalid embedding batch size: ${size}`);
  }
  return size;
}

function resolveActiveModel(provider: EmbeddingProvider): string {
  if (provider === "ollama") {
    return (
      process.env.OLLAMA_EMBEDDING_MODEL ||
      env.ollamaEmbeddingModel ||
      "nomic-embed-text"
    );
  }
  return (
    process.env.GEMINI_EMBEDDING_MODEL ||
    env.geminiEmbeddingModel ||
    "gemini-embedding-001"
  );
}

export async function generatePendingEmbeddingsForDocument(
  documentId: string,
  options: GeneratePendingEmbeddingsOptions = {}
): Promise<EmbeddingBatchRunResult> {
  const provider = getActiveEmbeddingProvider(options.provider);
  const model = resolveActiveModel(provider);
  const batchSize = resolveBatchSize(provider, options.batchSize);
  const staleProcessingMs =
    options.staleProcessingMs ?? DEFAULT_STALE_PROCESSING_MS;
  const deps = options.deps ?? {};

  const acquireLock = deps.acquireDocumentLock ?? defaultAcquireDocumentLock;
  const countTotalChunks =
    deps.countTotalChunks ??
    ((docId: string) =>
      prisma.documentChunk.count({
        where: { documentPage: { documentId: docId } },
      }));
  const countCompletedChunks =
    deps.countCompletedChunks ??
    ((docId: string) =>
      prisma.documentChunk.count({
        where: {
          documentPage: { documentId: docId },
          embeddingStatus: "COMPLETED",
        },
      }));
  const reclaimStaleProcessingChunks =
    deps.reclaimStaleProcessingChunks ??
    (async (docId: string, staleBefore: Date) => {
      const updated = await prisma.documentChunk.updateMany({
        where: {
          documentPage: { documentId: docId },
          embeddingStatus: "PROCESSING",
          updatedAt: { lt: staleBefore },
        },
        data: { embeddingStatus: "PENDING" },
      });
      return updated.count;
    });
  const findPendingChunks =
    deps.findPendingChunks ??
    ((docId: string) =>
      prisma.documentChunk.findMany({
        where: {
          documentPage: { documentId: docId },
          embeddingStatus: { in: ["PENDING", "FAILED"] },
        },
        select: {
          id: true,
          chunkIndex: true,
          content: true,
          tokenCount: true,
          documentPage: { select: { pageNumber: true } },
        },
        orderBy: [
          { documentPage: { pageNumber: "asc" } },
          { chunkIndex: "asc" },
        ],
      }));
  const markChunksProcessing =
    deps.markChunksProcessing ??
    (async (chunkIds: string[]) => {
      if (chunkIds.length === 0) return;
      await prisma.documentChunk.updateMany({
        where: { id: { in: chunkIds } },
        data: { embeddingStatus: "PROCESSING" },
      });
    });
  const markChunkFailed =
    deps.markChunkFailed ??
    (async (chunkId: string) => {
      await prisma.documentChunk.update({
        where: { id: chunkId },
        data: { embeddingStatus: "FAILED" },
      });
    });
  const generateSingle = deps.generateSingle ?? generateEmbedding;
  const generateBatch = deps.generateBatch ?? generateEmbeddingsBatch;
  const persistSingle = deps.persistSingle ?? storeEmbedding;
  const persistBatch =
    deps.persistBatch ??
    ((items: BatchEmbeddingItem[], provenance: EmbeddingProvenanceMetadata) =>
      storeEmbeddingsBatch(items, { provenance }));

  const releaseLock = await acquireLock(documentId);

  try {
    // Only reclaim PROCESSING chunks whose updatedAt predates the stale threshold,
    // leaving any freshly active PROCESSING rows untouched.
    const staleBefore = new Date(Date.now() - staleProcessingMs);
    const recoveredOrphaned = await reclaimStaleProcessingChunks(
      documentId,
      staleBefore
    );

    const pendingChunks = await findPendingChunks(documentId);
    const [totalChunks, completedCount] = await Promise.all([
      countTotalChunks(documentId),
      countCompletedChunks(documentId),
    ]);
    const skipped = Math.max(
      0,
      Math.min(totalChunks, completedCount)
    );

    let generated = 0;
    let failed = 0;
    let batchesProcessed = 0;
    let contextLengthFailures = 0;
    const unrecoverableChunks: UnrecoverableChunkReport[] = [];

    const recordChunkFailure = async (
      chunk: PendingChunkRecord,
      error: unknown
    ) => {
      failed += 1;
      const msg = error instanceof Error ? error.message : String(error);
      const isContextErr = isOllamaContextLengthError(error);
      if (isContextErr) {
        contextLengthFailures += 1;
      }
      const report: UnrecoverableChunkReport = {
        chunkId: chunk.id,
        pageNumber: chunk.documentPage?.pageNumber,
        chunkIndex: chunk.chunkIndex,
        contentLength: chunk.content.length,
        tokenCount: chunk.tokenCount,
        reason: isContextErr ? "CONTEXT_LENGTH_EXCEEDED" : "EMBEDDING_FAILED",
        error: msg,
      };
      unrecoverableChunks.push(report);
      console.error(
        `Failed embedding chunk ${chunk.id} (reason=${report.reason}, chars=${chunk.content.length}, tokens=${chunk.tokenCount ?? "unknown"}): ${msg}`
      );
      await markChunkFailed(chunk.id);
    };

    if (provider === "gemini") {
      // Preserve existing single-request Gemini behavior and pacing.
      for (let i = 0; i < pendingChunks.length; i++) {
        const chunk = pendingChunks[i];
        try {
          await markChunksProcessing([chunk.id]);
          const vector = await generateSingle(
            chunk.content,
            "RETRIEVAL_DOCUMENT",
            options.embeddingOptions
          );
          await persistSingle(chunk.id, vector);
          generated += 1;
          batchesProcessed += 1;
          // Stay safely under Free Tier 100 RPM embedding quota during multi-chunk batches.
          if (pendingChunks.length > 5 && i < pendingChunks.length - 1) {
            await new Promise((resolve) => setTimeout(resolve, 650));
          }
        } catch (error) {
          await recordChunkFailure(chunk, error);
        }
      }
    } else {
      // Ollama sequential batch execution (default batch size: 5).
      for (let i = 0; i < pendingChunks.length; i += batchSize) {
        const batch = pendingChunks.slice(i, i + batchSize);
        const batchIds = batch.map((c) => c.id);

        try {
          await markChunksProcessing(batchIds);
          const vectors = await generateBatch(
            batch.map((c) => c.content),
            "RETRIEVAL_DOCUMENT",
            {
              provider,
              batchSize: batch.length,
              ...options.embeddingOptions,
            }
          );

          if (!Array.isArray(vectors) || vectors.length !== batch.length) {
            throw new Error(
              `Vector count mismatch for batch starting at ${i}: expected ${batch.length}, got ${
                Array.isArray(vectors) ? vectors.length : 0
              }`
            );
          }

          const mappedItems: BatchEmbeddingItem[] = batch.map((chunk, idx) => ({
            chunkId: chunk.id,
            embedding: vectors[idx],
          }));

          const written = await persistBatch(mappedItems, {
            embeddingProvider: provider,
            embeddingModel: model,
            embeddedAt: new Date().toISOString(),
          });

          generated += written;
          batchesProcessed += 1;
        } catch (batchError) {
          console.warn(
            `Ollama batch failed (${batch.length} chunk(s), isolating individually):`,
            batchError instanceof Error ? batchError.message : String(batchError)
          );

          // Isolate batch failure chunk-by-chunk so one oversized/bad chunk does not block siblings.
          for (const chunk of batch) {
            try {
              await markChunksProcessing([chunk.id]);
              const vector = await generateSingle(
                chunk.content,
                "RETRIEVAL_DOCUMENT",
                {
                  provider,
                  ...options.embeddingOptions,
                }
              );
              await persistBatch(
                [{ chunkId: chunk.id, embedding: vector }],
                {
                  embeddingProvider: provider,
                  embeddingModel: model,
                  embeddedAt: new Date().toISOString(),
                }
              );
              generated += 1;
            } catch (chunkError) {
              await recordChunkFailure(chunk, chunkError);
            }
          }
          batchesProcessed += 1;
        }
      }
    }

    return {
      generated,
      failed,
      skipped,
      recoveredOrphaned,
      batchesProcessed,
      contextLengthFailures,
      unrecoverableChunks,
      provider,
      model,
      batchSize,
    };
  } finally {
    await releaseLock();
  }
}

export async function processApprovedAttachmentDocument(
  attachmentId: string,
  options: DocumentProcessingOptions = {}
) {
  const { document: doc, createdNew } =
    await linkOrCreateDocumentForAttachment(attachmentId);

  if (!createdNew && doc.status === "COMPLETED" && !options.pages) {
    if (!options.skipEmbeddings) {
      const pendingChunkCount = await prisma.documentChunk.count({
        where: {
          documentPage: { documentId: doc.id },
          embeddingStatus: { in: ["PENDING", "FAILED", "PROCESSING"] },
        },
      });
      if (pendingChunkCount > 0) {
        try {
          const embeddingResult = await generatePendingEmbeddingsForDocument(
            doc.id
          );
          if (doc.processingError) {
            await prisma.document.update({
              where: { id: doc.id },
              data: { processingError: null },
            });
          }
          return {
            documentId: doc.id,
            status: doc.status,
            originalName: doc.originalName,
            deduplicated: true,
            extractionSkipped: true,
            embeddings: embeddingResult,
          };
        } catch (embedError) {
          const embedMsg =
            embedError instanceof Error
              ? embedError.message
              : "Unknown embedding retry failure";
          await prisma.document.update({
            where: { id: doc.id },
            data: {
              // Keep extraction status COMPLETED so retries skip Python extraction.
              processingError: `Embedding retry pending: ${embedMsg}`,
            },
          });
          throw embedError;
        }
      }
    }

    return {
      documentId: doc.id,
      status: doc.status,
      originalName: doc.originalName,
      deduplicated: true,
      embeddings: { generated: 0, failed: 0, skipped: 0 },
    };
  }

  await prisma.document.update({
    where: { id: doc.id },
    data: {
      status: "PROCESSING",
      processingError: null,
    },
  });

  let persisted: Awaited<ReturnType<typeof persistDocumentExtraction>>;
  try {
    const attOrigin = await prisma.attachment.findUnique({
      where: { id: attachmentId },
      select: { emailId: true },
    });

    const extraction = await runPythonDocumentExtraction({
      documentId: doc.id,
      pdfPath: doc.storageUrl,
      emailId: attOrigin?.emailId,
      attachmentId,
      pages: options.pages,
    });

    persisted = await persistDocumentExtraction(doc.id, extraction);
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Unknown document processing failure";
    await prisma.document.update({
      where: { id: doc.id },
      data: {
        status: "FAILED",
        processingError: message,
      },
    });
    throw error;
  }

  let embeddingResult:
    | Awaited<ReturnType<typeof generatePendingEmbeddingsForDocument>>
    | { generated: number; failed: number; skipped: number } = {
    generated: 0,
    failed: 0,
    skipped: 0,
  };

  if (!options.skipEmbeddings) {
    try {
      embeddingResult = await generatePendingEmbeddingsForDocument(doc.id);
    } catch (embedError) {
      const embedMsg =
        embedError instanceof Error
          ? embedError.message
          : "Unknown embedding generation failure";
      await prisma.document.update({
        where: { id: doc.id },
        data: {
          // Extraction succeeded; keep persisted.status intact so retries do not re-run OCR/PDF extraction.
          processingError: `Embedding generation failed (extraction preserved): ${embedMsg}`,
        },
      });
      throw embedError;
    }
  }

  return {
    ...persisted,
    originalName: doc.originalName,
    deduplicated: false,
    embeddings: embeddingResult,
  };
}

export async function processEmailEndToEnd(
  emailId: string,
  options: DocumentProcessingOptions = {}
) {
  const email = await prisma.email.findUnique({ where: { id: emailId } });
  if (!email) {
    throw new ApiError(404, "Email record not found.");
  }
  if (email.scanStatus !== "CLEAN") {
    throw new ApiError(
      403,
      `Email cannot be processed unless scanStatus is CLEAN (current: ${email.scanStatus}).`
    );
  }

  await prisma.email.update({
    where: { id: email.id },
    data: { status: "PROCESSING" },
  });

  try {
    // 1. Parse EML, persist metadata, and store attachment occurrences in quarantine.
    const extractedAttachments = await extractAndStoreAttachments(email.id);
    const processedDocuments: Array<Record<string, unknown>> = [];
    const attachmentOutcomes: Array<Record<string, unknown>> = [];
    let partialFailureCount = 0;

    for (const att of extractedAttachments) {
      try {
        const currentRecord = await prisma.attachment.findUnique({
          where: { id: att.id },
        });
        if (!currentRecord) continue;

        let effectiveIsPdf = currentRecord.isPdf;

        if (currentRecord.approvalStatus !== "APPROVED") {
          // 2. Integrity + ClamAV scan + separate PyMuPDF structural check.
          const securityOutcome = await secureAttachment(att.id);
          effectiveIsPdf = Boolean(securityOutcome.isPdf);

          if (securityOutcome.status !== "CLEAN") {
            partialFailureCount += 1;
            attachmentOutcomes.push({
              attachmentId: att.id,
              attachmentIndex: att.attachmentIndex,
              originalName: att.originalName,
              scanStatus: securityOutcome.status,
              isPdf: effectiveIsPdf,
              approved: false,
              message: securityOutcome.message,
            });
            continue;
          }

          if (!effectiveIsPdf) {
            attachmentOutcomes.push({
              attachmentId: att.id,
              attachmentIndex: att.attachmentIndex,
              originalName: att.originalName,
              scanStatus: "CLEAN",
              isPdf: false,
              approved: false,
              message: "Clean non-PDF attachment retained in quarantine; skipped PDF extraction.",
            });
            continue;
          }

          // 3. Approve verified CLEAN + VALID_PDF attachment and move to approved storage.
          await approveAttachment(att.id);
        }

        // 4. Link/deduplicate Document and extract/embed if not already COMPLETED.
        const docOutcome = await processApprovedAttachmentDocument(att.id, options);
        attachmentOutcomes.push({
          attachmentId: att.id,
          attachmentIndex: att.attachmentIndex,
          originalName: att.originalName,
          scanStatus: "CLEAN",
          isPdf: true,
          approved: true,
          deduplicated: Boolean(docOutcome.deduplicated),
          documentId: docOutcome.documentId,
        });
        processedDocuments.push(docOutcome);
      } catch (attError) {
        partialFailureCount += 1;
        attachmentOutcomes.push({
          attachmentId: att.id,
          attachmentIndex: att.attachmentIndex,
          originalName: att.originalName,
          scanStatus: "ERROR",
          approved: false,
          message: attError instanceof Error ? attError.message : String(attError),
        });
      }
    }

    const finalEmailStatus =
      partialFailureCount > 0 && processedDocuments.length === 0 && extractedAttachments.some((a) => a.isPdf)
        ? "FAILED"
        : "COMPLETED";

    await prisma.email.update({
      where: { id: email.id },
      data: { status: finalEmailStatus },
    });

    return {
      emailId: email.id,
      status: finalEmailStatus,
      partialFailureCount,
      attachments: attachmentOutcomes,
      documents: processedDocuments,
    };
  } catch (error) {
    await prisma.email.update({
      where: { id: email.id },
      data: { status: "FAILED" },
    });
    throw error;
  }
}
