import prisma from "../../config/database.js";
import { env } from "../../config/env.js";
import { acquireStrictMigrationLocks } from "./embedding-migration-guard.js";
import { generateOllamaEmbeddingsBatch } from "./ollama-embedding.service.js";
import {
  storeEmbeddingsBatch,
  validateVector,
  type BatchEmbeddingItem,
  type EmbeddingProvenanceMetadata,
} from "./vector.service.js";

export const FINANCIAL_PDF_DOCUMENT_ID = "f292a509-2189-4166-8320-660ba9e46a6d";
export const EXPECTED_FINANCIAL_PDF_CHUNKS = 1059;
export const TEST_DOCUMENT_PDF_ID = "10440d7f-323f-4231-94af-7b5bd09bf064";
export const EXPECTED_TEST_DOCUMENT_CHUNKS = 1;
export const EXPECTED_TOTAL_CORPUS_CHUNKS =
  EXPECTED_FINANCIAL_PDF_CHUNKS + EXPECTED_TEST_DOCUMENT_CHUNKS;

export const TARGET_OLLAMA_PROVIDER = "ollama";
export const TARGET_OLLAMA_MODEL = "nomic-embed-text";
export const TARGET_DIMENSIONS = 768;
export const DEFAULT_MIGRATION_BATCH_SIZE = 5;

export interface MigrationTargetConfig {
  documentId: string;
  expectedChunkCount: number;
  label?: string;
  requireCompletedPages?: boolean;
}

export const FULL_CORPUS_MIGRATION_TARGETS: MigrationTargetConfig[] = [
  {
    documentId: FINANCIAL_PDF_DOCUMENT_ID,
    expectedChunkCount: EXPECTED_FINANCIAL_PDF_CHUNKS,
    label: "Financial.pdf",
    requireCompletedPages: true,
  },
  {
    documentId: TEST_DOCUMENT_PDF_ID,
    expectedChunkCount: EXPECTED_TEST_DOCUMENT_CHUNKS,
    label: "test-document.pdf",
    requireCompletedPages: false,
  },
];

export interface MigrationSourceChunk {
  chunkId: string;
  pageNumber: number;
  chunkIndex: number;
  content: string;
  contentHash: string | null;
  embeddingStatus: string;
  metadata: unknown;
  vectorText: string | null;
  vectorDims: number | null;
}

export interface MigrationBackupChunk {
  chunkId: string;
  documentId: string;
  embeddingStatus: string;
  contentHash: string | null;
  originalMetadata: unknown;
  originalProvider: string;
  originalModel: string | null;
  vectorText: string | null;
  vectorDims: number | null;
}

export interface MigrationStats {
  documentId: string;
  documentName: string;
  totalChunks: number;
  backupVerifiedCount: number;
  skippedAlreadyMigrated: number;
  pendingToMigrate: number;
  succeeded: number;
  failed: number;
  remaining: number;
  batchesProcessed: number;
  batchSize: number;
  provider: string;
  model: string;
  elapsedMs: number;
  stoppedOnError?: string;
}

export interface CorpusMigrationStats {
  totalChunks: number;
  backupVerifiedCount: number;
  skippedAlreadyMigrated: number;
  pendingToMigrate: number;
  succeeded: number;
  failed: number;
  remaining: number;
  batchesProcessed: number;
  batchSize: number;
  provider: string;
  model: string;
  elapsedMs: number;
  documents: MigrationStats[];
  stoppedOnError?: string;
}

export interface MigrationDependencies {
  acquireLock?: (documentId: string) => Promise<() => Promise<void>>;
  acquireLocks?: (documentIds: string[]) => Promise<() => Promise<void>>;
  checkOllamaReady?: (model: string) => Promise<void>;
  findDocument?: (
    documentId: string
  ) => Promise<{ id: string; originalName: string; pageCount: number | null } | null>;
  loadSourceChunks?: (documentId: string) => Promise<MigrationSourceChunk[]>;
  loadBackupChunks?: (documentId: string) => Promise<MigrationBackupChunk[]>;
  markChunksProcessing?: (chunkIds: string[]) => Promise<void>;
  markChunksFailed?: (chunkIds: string[]) => Promise<void>;
  generateBatch?: (texts: string[]) => Promise<number[][]>;
  persistBatch?: (
    items: BatchEmbeddingItem[],
    provenance: EmbeddingProvenanceMetadata
  ) => Promise<number>;
}

export interface MigrationRunOptions {
  documentId?: string;
  expectedChunkCount?: number;
  batchSize?: number;
  model?: string;
  onProgress?: (stats: Omit<MigrationStats, "elapsedMs" | "documentName">) => void;
  deps?: MigrationDependencies;
}

export interface CorpusMigrationRunOptions {
  targets?: MigrationTargetConfig[];
  batchSize?: number;
  model?: string;
  onProgress?: (stats: Omit<MigrationStats, "elapsedMs" | "documentName">) => void;
  deps?: MigrationDependencies;
}

function canonicalJson(value: unknown): string {
  if (value === null || value === undefined) return "null";
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalJson(item)).join(",")}]`;
  }
  if (typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).sort();
    return `{${keys
      .map((k) => `${JSON.stringify(k)}:${canonicalJson(obj[k])}`)
      .join(",")}}`;
  }
  return JSON.stringify(value);
}

function hasValidVectorText(vectorText: string | null, dims: number | null): boolean {
  if (!vectorText || dims !== TARGET_DIMENSIONS) return false;
  try {
    const parsed = JSON.parse(vectorText) as unknown;
    if (!Array.isArray(parsed) || parsed.length !== TARGET_DIMENSIONS) {
      return false;
    }
    return parsed.every((v) => typeof v === "number" && Number.isFinite(v));
  } catch {
    return false;
  }
}

export function isChunkAlreadyMigratedToOllama(
  chunk: MigrationSourceChunk,
  targetModel = TARGET_OLLAMA_MODEL
): boolean {
  if (chunk.embeddingStatus !== "COMPLETED") return false;
  if (!hasValidVectorText(chunk.vectorText, chunk.vectorDims)) return false;
  if (!chunk.metadata || typeof chunk.metadata !== "object" || Array.isArray(chunk.metadata)) {
    return false;
  }
  const meta = chunk.metadata as Record<string, unknown>;
  return (
    meta.embeddingProvider === TARGET_OLLAMA_PROVIDER &&
    meta.embeddingModel === targetModel
  );
}

async function defaultCheckOllamaReady(model: string): Promise<void> {
  const baseUrl = env.ollamaUrl.replace(/\/+$/, "");
  const res = await fetch(`${baseUrl}/api/tags`);
  if (!res.ok) {
    throw new Error(`Ollama health check failed at ${baseUrl}/api/tags: HTTP ${res.status}`);
  }
  const data = (await res.json()) as {
    models?: Array<{ name?: string; model?: string; details?: { embedding_length?: number } }>;
  };
  const found = data.models?.find(
    (m) => m.name === model || m.name === `${model}:latest` || m.model === model
  );
  if (!found) {
    throw new Error(`Required Ollama model "${model}" is not available at ${baseUrl}`);
  }
}

async function defaultLoadSourceChunks(
  documentId: string
): Promise<MigrationSourceChunk[]> {
  return prisma.$queryRaw<MigrationSourceChunk[]>`
    SELECT
      dc."id"::text AS "chunkId",
      dp."pageNumber"::int AS "pageNumber",
      dc."chunkIndex"::int AS "chunkIndex",
      dc."content",
      dc."contentHash",
      dc."embeddingStatus"::text AS "embeddingStatus",
      dc."metadata",
      dc."embedding"::text AS "vectorText",
      vector_dims(dc."embedding")::int AS "vectorDims"
    FROM "DocumentChunk" dc
    INNER JOIN "DocumentPage" dp
      ON dp."id" = dc."documentPageId"
    WHERE dp."documentId" = ${documentId}::uuid
    ORDER BY dp."pageNumber" ASC, dc."chunkIndex" ASC
  `;
}

async function defaultLoadBackupChunks(
  documentId: string
): Promise<MigrationBackupChunk[]> {
  return prisma.$queryRaw<MigrationBackupChunk[]>`
    SELECT
      "chunkId"::text AS "chunkId",
      "documentId"::text AS "documentId",
      "embeddingStatus",
      "contentHash",
      "originalMetadata",
      "originalProvider",
      "originalModel",
      "embedding"::text AS "vectorText",
      vector_dims("embedding")::int AS "vectorDims"
    FROM "DocumentChunkEmbeddingBackup"
    WHERE "documentId" = ${documentId}::uuid
    ORDER BY "chunkId" ASC
  `;
}

interface PreparedTargetWork {
  target: MigrationTargetConfig;
  documentName: string;
  sourceChunks: MigrationSourceChunk[];
  backupCount: number;
  skippedAlreadyMigrated: number;
  toMigrate: MigrationSourceChunk[];
}

export async function runCorpusGeminiToOllamaMigration(
  options: CorpusMigrationRunOptions = {}
): Promise<CorpusMigrationStats> {
  const startedAt = Date.now();
  const targets = options.targets ?? FULL_CORPUS_MIGRATION_TARGETS;
  if (targets.length === 0) {
    throw new Error("At least one migration target document must be specified");
  }

  const batchSize = options.batchSize ?? DEFAULT_MIGRATION_BATCH_SIZE;
  const model = options.model ?? TARGET_OLLAMA_MODEL;
  const deps = options.deps ?? {};

  if (!Number.isInteger(batchSize) || batchSize <= 0) {
    throw new Error(`Invalid migration batchSize: ${batchSize}`);
  }

  const acquireLocks =
    deps.acquireLocks ??
    (deps.acquireLock
      ? async (docIds: string[]) => deps.acquireLock!(docIds[0])
      : (docIds: string[]) =>
          acquireStrictMigrationLocks(docIds, {
            pauseReason:
              "Semantic retrieval is temporarily paused while document embeddings migrate from Gemini to Ollama.",
          }));
  const checkOllamaReady = deps.checkOllamaReady ?? defaultCheckOllamaReady;
  const findDocument =
    deps.findDocument ??
    ((docId: string) =>
      prisma.document.findUnique({
        where: { id: docId },
        select: { id: true, originalName: true, pageCount: true },
      }));
  const loadSourceChunks = deps.loadSourceChunks ?? defaultLoadSourceChunks;
  const loadBackupChunks = deps.loadBackupChunks ?? defaultLoadBackupChunks;
  const markChunksProcessing =
    deps.markChunksProcessing ??
    (async (chunkIds: string[]) => {
      await prisma.documentChunk.updateMany({
        where: { id: { in: chunkIds } },
        data: { embeddingStatus: "PROCESSING" },
      });
    });
  const markChunksFailed =
    deps.markChunksFailed ??
    (async (chunkIds: string[]) => {
      await prisma.documentChunk.updateMany({
        where: { id: { in: chunkIds } },
        data: { embeddingStatus: "FAILED" },
      });
    });
  const generateBatch =
    deps.generateBatch ??
    ((texts: string[]) =>
      generateOllamaEmbeddingsBatch(texts, "RETRIEVAL_DOCUMENT", {
        model,
        expectedDimensions: TARGET_DIMENSIONS,
        batchSize,
      }));
  const persistBatch =
    deps.persistBatch ??
    ((items: BatchEmbeddingItem[], provenance: EmbeddingProvenanceMetadata) =>
      storeEmbeddingsBatch(items, { provenance }));

  // 1. Acquire strict Redis locks for ALL targets + global retrieval pause before any DB/API work.
  const releaseLocks = await acquireLocks(targets.map((t) => t.documentId));

  try {
    await checkOllamaReady(model);

    // 2. Preflight EVERY target document before modifying any chunk in any document.
    const preparedTargets: PreparedTargetWork[] = [];
    for (const target of targets) {
      const doc = await findDocument(target.documentId);
      if (!doc) {
        throw new Error(`Target document not found: ${target.documentId}`);
      }

      const [sourceChunks, backupChunks] = await Promise.all([
        loadSourceChunks(target.documentId),
        loadBackupChunks(target.documentId),
      ]);

      if (sourceChunks.length !== target.expectedChunkCount) {
        throw new Error(
          `Source chunk count mismatch for ${doc.originalName} (${target.documentId}): expected ${target.expectedChunkCount}, found ${sourceChunks.length}`
        );
      }

      if (backupChunks.length !== target.expectedChunkCount) {
        throw new Error(
          `Backup chunk count mismatch for ${doc.originalName} (${target.documentId}): expected ${target.expectedChunkCount}, found ${backupChunks.length}. Run backup-gemini-embeddings.ts before migrating.`
        );
      }

      const backupById = new Map<string, MigrationBackupChunk>();
      for (const bak of backupChunks) {
        if (backupById.has(bak.chunkId)) {
          throw new Error(`Duplicate backup chunkId detected: ${bak.chunkId}`);
        }
        if (!hasValidVectorText(bak.vectorText, bak.vectorDims)) {
          throw new Error(
            `Backup chunk ${bak.chunkId} does not have a valid ${TARGET_DIMENSIONS}-dim finite vector.`
          );
        }
        backupById.set(bak.chunkId, bak);
      }

      const sourceSeen = new Set<string>();
      const toMigrate: MigrationSourceChunk[] = [];
      let skippedAlreadyMigrated = 0;

      for (const src of sourceChunks) {
        if (sourceSeen.has(src.chunkId)) {
          throw new Error(`Duplicate source chunkId detected: ${src.chunkId}`);
        }
        sourceSeen.add(src.chunkId);
        if (!backupById.has(src.chunkId)) {
          throw new Error(
            `Source chunk ${src.chunkId} is missing from DocumentChunkEmbeddingBackup; refusing unbacked migration.`
          );
        }
        if (isChunkAlreadyMigratedToOllama(src, model)) {
          skippedAlreadyMigrated += 1;
        } else {
          toMigrate.push(src);
        }
      }

      preparedTargets.push({
        target,
        documentName: doc.originalName,
        sourceChunks,
        backupCount: backupChunks.length,
        skippedAlreadyMigrated,
        toMigrate,
      });
    }

    // 3. Migrate each target sequentially in batches of 5; halt cleanly on any batch error.
    const docStatsList: MigrationStats[] = [];

    for (const prep of preparedTargets) {
      const docStart = Date.now();
      let succeeded = 0;
      let failed = 0;
      let batchesProcessed = 0;

      for (let i = 0; i < prep.toMigrate.length; i += batchSize) {
        const batch = prep.toMigrate.slice(i, i + batchSize);
        const batchIds = batch.map((c) => c.chunkId);

        try {
          await markChunksProcessing(batchIds);

          const vectors = await generateBatch(batch.map((c) => c.content));
          if (!Array.isArray(vectors) || vectors.length !== batch.length) {
            throw new Error(
              `Ollama vector count mismatch at batch offset ${i}: expected ${batch.length}, got ${
                Array.isArray(vectors) ? vectors.length : 0
              }`
            );
          }

          const items: BatchEmbeddingItem[] = batch.map((chunk, idx) => {
            validateVector(
              vectors[idx],
              TARGET_DIMENSIONS,
              `Ollama embedding for chunk ${chunk.chunkId}`
            );
            return {
              chunkId: chunk.chunkId,
              embedding: vectors[idx],
            };
          });

          const persisted = await persistBatch(items, {
            embeddingProvider: TARGET_OLLAMA_PROVIDER,
            embeddingModel: model,
            embeddedAt: new Date().toISOString(),
          });

          if (persisted !== batch.length) {
            throw new Error(
              `Batch persistence mismatch: expected ${batch.length}, persisted ${persisted}`
            );
          }

          succeeded += persisted;
          batchesProcessed += 1;

          options.onProgress?.({
            documentId: prep.target.documentId,
            totalChunks: prep.sourceChunks.length,
            backupVerifiedCount: prep.backupCount,
            skippedAlreadyMigrated: prep.skippedAlreadyMigrated,
            pendingToMigrate: prep.toMigrate.length,
            succeeded,
            failed,
            remaining: prep.toMigrate.length - succeeded - failed,
            batchesProcessed,
            batchSize,
            provider: TARGET_OLLAMA_PROVIDER,
            model,
          });
        } catch (batchErr) {
          const msg =
            batchErr instanceof Error ? batchErr.message : String(batchErr);
          await markChunksFailed(batchIds).catch(() => {});
          failed += batch.length;

          const failedDocStat: MigrationStats = {
            documentId: prep.target.documentId,
            documentName: prep.documentName,
            totalChunks: prep.sourceChunks.length,
            backupVerifiedCount: prep.backupCount,
            skippedAlreadyMigrated: prep.skippedAlreadyMigrated,
            pendingToMigrate: prep.toMigrate.length,
            succeeded,
            failed,
            remaining: Math.max(0, prep.toMigrate.length - succeeded),
            batchesProcessed,
            batchSize,
            provider: TARGET_OLLAMA_PROVIDER,
            model,
            elapsedMs: Date.now() - docStart,
            stoppedOnError: msg,
          };

          const partialCorpus = summarizeCorpusStats(
            [...docStatsList, failedDocStat],
            batchSize,
            model,
            Date.now() - startedAt,
            msg
          );
          const error = new Error(
            `Migration stopped cleanly at document ${prep.documentName} batch index ${i} (${batchIds[0]}): ${msg}`
          ) as Error & { stats?: MigrationStats; corpusStats?: CorpusMigrationStats };
          error.stats = failedDocStat;
          error.corpusStats = partialCorpus;
          throw error;
        }
      }

      docStatsList.push({
        documentId: prep.target.documentId,
        documentName: prep.documentName,
        totalChunks: prep.sourceChunks.length,
        backupVerifiedCount: prep.backupCount,
        skippedAlreadyMigrated: prep.skippedAlreadyMigrated,
        pendingToMigrate: prep.toMigrate.length,
        succeeded,
        failed,
        remaining: 0,
        batchesProcessed,
        batchSize,
        provider: TARGET_OLLAMA_PROVIDER,
        model,
        elapsedMs: Date.now() - docStart,
      });
    }

    return summarizeCorpusStats(
      docStatsList,
      batchSize,
      model,
      Date.now() - startedAt
    );
  } finally {
    await releaseLocks();
  }
}

function summarizeCorpusStats(
  documents: MigrationStats[],
  batchSize: number,
  model: string,
  elapsedMs: number,
  stoppedOnError?: string
): CorpusMigrationStats {
  return {
    totalChunks: documents.reduce((s, d) => s + d.totalChunks, 0),
    backupVerifiedCount: documents.reduce((s, d) => s + d.backupVerifiedCount, 0),
    skippedAlreadyMigrated: documents.reduce(
      (s, d) => s + d.skippedAlreadyMigrated,
      0
    ),
    pendingToMigrate: documents.reduce((s, d) => s + d.pendingToMigrate, 0),
    succeeded: documents.reduce((s, d) => s + d.succeeded, 0),
    failed: documents.reduce((s, d) => s + d.failed, 0),
    remaining: documents.reduce((s, d) => s + d.remaining, 0),
    batchesProcessed: documents.reduce((s, d) => s + d.batchesProcessed, 0),
    batchSize,
    provider: TARGET_OLLAMA_PROVIDER,
    model,
    elapsedMs,
    documents,
    ...(stoppedOnError ? { stoppedOnError } : {}),
  };
}

export async function runGeminiToOllamaMigration(
  options: MigrationRunOptions = {}
): Promise<MigrationStats> {
  const documentId = options.documentId ?? FINANCIAL_PDF_DOCUMENT_ID;
  const expectedChunkCount =
    options.expectedChunkCount ?? EXPECTED_FINANCIAL_PDF_CHUNKS;

  const corpusResult = await runCorpusGeminiToOllamaMigration({
    targets: [{ documentId, expectedChunkCount }],
    batchSize: options.batchSize,
    model: options.model,
    onProgress: options.onProgress,
    deps: options.deps,
  });

  return corpusResult.documents[0];
}

export interface MigrationVerificationReport {
  passed: boolean;
  documentId: string;
  expectedChunkCount: number;
  totalChunks: number;
  completedCount: number;
  nonNullVectors: number;
  nullVectors: number;
  valid768DimVectors: number;
  invalidDimVectors: number;
  nonFiniteVectors: number;
  ollamaProviderCount: number;
  nomicModelCount: number;
  geminiOrMissingProvenanceCount: number;
  duplicateChunkIds: number;
  missingFromBackupCount: number;
  extraInBackupCount: number;
  backupRowCount: number;
  backupValidVectorCount: number;
  contentHashMismatchCount: number;
  emptyContentCount: number;
  preservedOriginalMetadataMismatchCount: number;
  totalPages: number;
  completedPages: number;
  failures: string[];
}

export interface CorpusVerificationReport {
  passed: boolean;
  expectedTotalChunks: number;
  totalActiveChunksWithEmbeddings: number;
  totalChunksInDb: number;
  ollamaProviderCount: number;
  nomicModelCount: number;
  geminiOrMissingCount: number;
  valid768DimVectors: number;
  invalidOrNullVectors: number;
  totalBackupRowsInDb: number;
  totalContentHashMismatches: number;
  totalMetadataMismatches: number;
  documents: MigrationVerificationReport[];
  failures: string[];
}

export function evaluateOllamaMigrationSnapshot(params: {
  documentId: string;
  expectedChunkCount: number;
  targetModel?: string;
  requireCompletedPages?: boolean;
  sourceChunks: MigrationSourceChunk[];
  backupChunks: MigrationBackupChunk[];
  totalPages: number;
  completedPages: number;
}): MigrationVerificationReport {
  const targetModel = params.targetModel ?? TARGET_OLLAMA_MODEL;
  const requireCompletedPages = params.requireCompletedPages ?? true;
  const { documentId, expectedChunkCount, sourceChunks, backupChunks } = params;

  const seenSourceIds = new Set<string>();
  let duplicateChunkIds = 0;
  let completedCount = 0;
  let nonNullVectors = 0;
  let nullVectors = 0;
  let valid768DimVectors = 0;
  let invalidDimVectors = 0;
  let nonFiniteVectors = 0;
  let ollamaProviderCount = 0;
  let nomicModelCount = 0;
  let geminiOrMissingProvenanceCount = 0;
  let emptyContentCount = 0;

  const sourceById = new Map<string, MigrationSourceChunk>();
  for (const ch of sourceChunks) {
    if (seenSourceIds.has(ch.chunkId)) duplicateChunkIds += 1;
    seenSourceIds.add(ch.chunkId);
    sourceById.set(ch.chunkId, ch);

    if (!ch.content || !ch.content.trim()) emptyContentCount += 1;
    if (ch.embeddingStatus === "COMPLETED") completedCount += 1;

    if (ch.vectorText === null) {
      nullVectors += 1;
    } else {
      nonNullVectors += 1;
      if (ch.vectorDims !== TARGET_DIMENSIONS) {
        invalidDimVectors += 1;
      } else if (hasValidVectorText(ch.vectorText, ch.vectorDims)) {
        valid768DimVectors += 1;
      } else {
        nonFiniteVectors += 1;
      }
    }

    const meta =
      ch.metadata && typeof ch.metadata === "object" && !Array.isArray(ch.metadata)
        ? (ch.metadata as Record<string, unknown>)
        : null;
    const provider = meta?.embeddingProvider;
    const model = meta?.embeddingModel;
    if (provider === TARGET_OLLAMA_PROVIDER) {
      ollamaProviderCount += 1;
    } else {
      geminiOrMissingProvenanceCount += 1;
    }
    if (model === targetModel) {
      nomicModelCount += 1;
    }
  }

  const backupById = new Map<string, MigrationBackupChunk>();
  let backupValidVectorCount = 0;
  for (const bak of backupChunks) {
    backupById.set(bak.chunkId, bak);
    if (hasValidVectorText(bak.vectorText, bak.vectorDims)) {
      backupValidVectorCount += 1;
    }
  }

  let missingFromBackupCount = 0;
  let extraInBackupCount = 0;
  let contentHashMismatchCount = 0;
  let preservedOriginalMetadataMismatchCount = 0;

  for (const src of sourceChunks) {
    const bak = backupById.get(src.chunkId);
    if (!bak) {
      missingFromBackupCount += 1;
      continue;
    }
    if ((src.contentHash ?? null) !== (bak.contentHash ?? null)) {
      contentHashMismatchCount += 1;
    }
    if (
      bak.originalMetadata &&
      typeof bak.originalMetadata === "object" &&
      !Array.isArray(bak.originalMetadata)
    ) {
      const orig = bak.originalMetadata as Record<string, unknown>;
      const curr =
        src.metadata && typeof src.metadata === "object" && !Array.isArray(src.metadata)
          ? (src.metadata as Record<string, unknown>)
          : {};
      for (const [k, v] of Object.entries(orig)) {
        if (
          k === "embeddingProvider" ||
          k === "embeddingModel" ||
          k === "embeddedAt"
        ) {
          continue;
        }
        if (canonicalJson(curr[k]) !== canonicalJson(v)) {
          preservedOriginalMetadataMismatchCount += 1;
          break;
        }
      }
    }
  }

  for (const bak of backupChunks) {
    if (!sourceById.has(bak.chunkId)) {
      extraInBackupCount += 1;
    }
  }

  const failures: string[] = [];
  if (sourceChunks.length !== expectedChunkCount)
    failures.push(`Expected ${expectedChunkCount} source chunks, found ${sourceChunks.length}`);
  if (completedCount !== expectedChunkCount)
    failures.push(`Expected ${expectedChunkCount} COMPLETED chunks, found ${completedCount}`);
  if (nonNullVectors !== expectedChunkCount || nullVectors > 0)
    failures.push(`Expected ${expectedChunkCount} non-null vectors, found ${nonNullVectors} (null=${nullVectors})`);
  if (valid768DimVectors !== expectedChunkCount || invalidDimVectors > 0 || nonFiniteVectors > 0)
    failures.push(`Invalid or non-finite vectors detected (invalidDims=${invalidDimVectors}, nonFinite=${nonFiniteVectors})`);
  if (ollamaProviderCount !== expectedChunkCount || geminiOrMissingProvenanceCount > 0)
    failures.push(`Not all chunks have Ollama provenance (ollama=${ollamaProviderCount}, nonOllama=${geminiOrMissingProvenanceCount})`);
  if (nomicModelCount !== expectedChunkCount)
    failures.push(`Not all chunks use ${targetModel} (matched=${nomicModelCount})`);
  if (duplicateChunkIds > 0 || missingFromBackupCount > 0 || extraInBackupCount > 0)
    failures.push(`Chunk ID alignment failed (dups=${duplicateChunkIds}, missingBackup=${missingFromBackupCount}, extraBackup=${extraInBackupCount})`);
  if (backupChunks.length !== expectedChunkCount || backupValidVectorCount !== expectedChunkCount)
    failures.push(`Gemini backup integrity mismatch (rows=${backupChunks.length}, validVectors=${backupValidVectorCount})`);
  if (contentHashMismatchCount > 0 || emptyContentCount > 0 || preservedOriginalMetadataMismatchCount > 0)
    failures.push(`Chunk integrity mismatch (hashDrift=${contentHashMismatchCount}, emptyContent=${emptyContentCount}, metadataDrift=${preservedOriginalMetadataMismatchCount})`);
  if (requireCompletedPages && (params.totalPages === 0 || params.completedPages !== params.totalPages))
    failures.push(`Page completion mismatch (${params.completedPages}/${params.totalPages})`);

  return {
    passed: failures.length === 0,
    documentId,
    expectedChunkCount,
    totalChunks: sourceChunks.length,
    completedCount,
    nonNullVectors,
    nullVectors,
    valid768DimVectors,
    invalidDimVectors,
    nonFiniteVectors,
    ollamaProviderCount,
    nomicModelCount,
    geminiOrMissingProvenanceCount,
    duplicateChunkIds,
    missingFromBackupCount,
    extraInBackupCount,
    backupRowCount: backupChunks.length,
    backupValidVectorCount,
    contentHashMismatchCount,
    emptyContentCount,
    preservedOriginalMetadataMismatchCount,
    totalPages: params.totalPages,
    completedPages: params.completedPages,
    failures,
  };
}

export async function verifyOllamaMigration(
  documentId = FINANCIAL_PDF_DOCUMENT_ID,
  expectedChunkCount = EXPECTED_FINANCIAL_PDF_CHUNKS,
  requireCompletedPages = true
): Promise<MigrationVerificationReport> {
  const [sourceChunks, backupChunks, totalPages, completedPages] =
    await Promise.all([
      defaultLoadSourceChunks(documentId),
      defaultLoadBackupChunks(documentId),
      prisma.documentPage.count({ where: { documentId } }),
      prisma.documentPage.count({
        where: { documentId, extractionStatus: "COMPLETED" },
      }),
    ]);

  return evaluateOllamaMigrationSnapshot({
    documentId,
    expectedChunkCount,
    requireCompletedPages,
    sourceChunks,
    backupChunks,
    totalPages,
    completedPages,
  });
}

export function evaluateCorpusVerification(params: {
  expectedTotalChunks: number;
  documentReports: MigrationVerificationReport[];
  dbTotals: {
    totalChunksInDb: number;
    totalNonNullVectorsInDb: number;
    totalValid768InDb: number;
    totalOllamaInDb: number;
    totalNomicModelInDb: number;
    totalGeminiOrMissingInDb: number;
    totalBackupRowsInDb: number;
  };
}): CorpusVerificationReport {
  const { expectedTotalChunks, documentReports, dbTotals } = params;
  const failures: string[] = [];

  for (const docReport of documentReports) {
    if (!docReport.passed) {
      for (const f of docReport.failures) {
        failures.push(`[${docReport.documentId}] ${f}`);
      }
    }
  }

  if (dbTotals.totalChunksInDb !== expectedTotalChunks) {
    failures.push(
      `Global DocumentChunk count mismatch: expected ${expectedTotalChunks}, found ${dbTotals.totalChunksInDb}`
    );
  }
  if (dbTotals.totalNonNullVectorsInDb !== expectedTotalChunks) {
    failures.push(
      `Global active vectors mismatch: expected ${expectedTotalChunks}, found ${dbTotals.totalNonNullVectorsInDb}`
    );
  }
  if (dbTotals.totalValid768InDb !== expectedTotalChunks) {
    failures.push(
      `Global 768-dim vector count mismatch: expected ${expectedTotalChunks}, found ${dbTotals.totalValid768InDb}`
    );
  }
  if (dbTotals.totalOllamaInDb !== expectedTotalChunks) {
    failures.push(
      `Global Ollama provider count mismatch: expected ${expectedTotalChunks}, found ${dbTotals.totalOllamaInDb}`
    );
  }
  if (dbTotals.totalNomicModelInDb !== expectedTotalChunks) {
    failures.push(
      `Global ${TARGET_OLLAMA_MODEL} model count mismatch: expected ${expectedTotalChunks}, found ${dbTotals.totalNomicModelInDb}`
    );
  }
  if (dbTotals.totalGeminiOrMissingInDb !== 0) {
    failures.push(
      `Found ${dbTotals.totalGeminiOrMissingInDb} vector(s) in PostgreSQL still using Gemini or missing provider provenance`
    );
  }
  if (dbTotals.totalBackupRowsInDb !== expectedTotalChunks) {
    failures.push(
      `Global backup count mismatch: expected ${expectedTotalChunks}, found ${dbTotals.totalBackupRowsInDb}`
    );
  }

  return {
    passed: failures.length === 0,
    expectedTotalChunks,
    totalActiveChunksWithEmbeddings: dbTotals.totalNonNullVectorsInDb,
    totalChunksInDb: dbTotals.totalChunksInDb,
    ollamaProviderCount: dbTotals.totalOllamaInDb,
    nomicModelCount: dbTotals.totalNomicModelInDb,
    geminiOrMissingCount: dbTotals.totalGeminiOrMissingInDb,
    valid768DimVectors: dbTotals.totalValid768InDb,
    invalidOrNullVectors: Math.max(
      0,
      dbTotals.totalChunksInDb - dbTotals.totalValid768InDb
    ),
    totalBackupRowsInDb: dbTotals.totalBackupRowsInDb,
    totalContentHashMismatches: documentReports.reduce(
      (s, d) => s + d.contentHashMismatchCount,
      0
    ),
    totalMetadataMismatches: documentReports.reduce(
      (s, d) => s + d.preservedOriginalMetadataMismatchCount,
      0
    ),
    documents: documentReports,
    failures,
  };
}

export async function verifyCorpusOllamaMigration(
  targets: MigrationTargetConfig[] = FULL_CORPUS_MIGRATION_TARGETS
): Promise<CorpusVerificationReport> {
  const documentReports = await Promise.all(
    targets.map((t) =>
      verifyOllamaMigration(
        t.documentId,
        t.expectedChunkCount,
        t.requireCompletedPages ?? true
      )
    )
  );

  const [dbChunkStats, backupCountRows] = await Promise.all([
    prisma.$queryRaw<
      Array<{
        totalChunks: bigint;
        nonNullVectors: bigint;
        valid768Vectors: bigint;
        ollamaCount: bigint;
        nomicModelCount: bigint;
        geminiOrMissingCount: bigint;
      }>
    >`
      SELECT
        COUNT(*) AS "totalChunks",
        COUNT(*) FILTER (WHERE "embedding" IS NOT NULL) AS "nonNullVectors",
        COUNT(*) FILTER (WHERE "embedding" IS NOT NULL AND vector_dims("embedding") = 768) AS "valid768Vectors",
        COUNT(*) FILTER (WHERE "metadata"->>'embeddingProvider' = 'ollama') AS "ollamaCount",
        COUNT(*) FILTER (WHERE "metadata"->>'embeddingModel' = ${TARGET_OLLAMA_MODEL}) AS "nomicModelCount",
        COUNT(*) FILTER (WHERE "metadata"->>'embeddingProvider' IS NULL OR "metadata"->>'embeddingProvider' <> 'ollama') AS "geminiOrMissingCount"
      FROM "DocumentChunk"
    `,
    prisma.$queryRaw<Array<{ cnt: bigint }>>`
      SELECT COUNT(*) AS cnt FROM "DocumentChunkEmbeddingBackup"
    `,
  ]);

  const row = dbChunkStats[0];
  const expectedTotalChunks = targets.reduce(
    (s, t) => s + t.expectedChunkCount,
    0
  );

  return evaluateCorpusVerification({
    expectedTotalChunks,
    documentReports,
    dbTotals: {
      totalChunksInDb: Number(row?.totalChunks ?? 0n),
      totalNonNullVectorsInDb: Number(row?.nonNullVectors ?? 0n),
      totalValid768InDb: Number(row?.valid768Vectors ?? 0n),
      totalOllamaInDb: Number(row?.ollamaCount ?? 0n),
      totalNomicModelInDb: Number(row?.nomicModelCount ?? 0n),
      totalGeminiOrMissingInDb: Number(row?.geminiOrMissingCount ?? 0n),
      totalBackupRowsInDb: Number(backupCountRows[0]?.cnt ?? 0n),
    },
  });
}
