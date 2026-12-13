import "dotenv/config";
import prisma from "../src/config/database.js";
import { env } from "../src/config/env.js";

const DEFAULT_DOCUMENT_ID = "f292a509-2189-4166-8320-660ba9e46a6d";
const EXPECTED_DIMENSIONS = 768;
const INSERT_BATCH_SIZE = 100;

interface SourceChunkRow {
  chunkId: string;
  documentId: string;
  embeddingStatus: string;
  contentHash: string | null;
  metadata: unknown;
  vectorText: string | null;
  vectorDims: number | null;
}

interface BackupChunkRow {
  chunkId: string;
  documentId: string;
  embeddingStatus: string;
  contentHash: string | null;
  originalMetadata: unknown;
  originalProvider: string;
  originalModel: string | null;
  backedUpAt: Date;
  vectorText: string | null;
  vectorDims: number | null;
}

function parseCliArgs(argv: string[]) {
  const docArg = argv.find((a) => a.startsWith("--document-id="));
  const documentId = docArg
    ? docArg.slice("--document-id=".length).trim()
    : DEFAULT_DOCUMENT_ID;
  const verifyOnly = argv.includes("--verify-only");
  return { documentId, verifyOnly };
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

function parseVectorNumbers(vectorText: string | null): number[] {
  if (!vectorText) {
    throw new Error("Null vector cannot be parsed");
  }
  const parsed = JSON.parse(vectorText) as unknown;
  if (!Array.isArray(parsed) || parsed.length !== EXPECTED_DIMENSIONS) {
    throw new Error(
      `Expected ${EXPECTED_DIMENSIONS} dimensions, received ${
        Array.isArray(parsed) ? parsed.length : "non-array"
      }`
    );
  }
  for (let i = 0; i < parsed.length; i++) {
    const val = parsed[i];
    if (typeof val !== "number" || !Number.isFinite(val)) {
      throw new Error(`Non-finite float at index ${i}`);
    }
  }
  return parsed as number[];
}

function resolveOriginalProvenance(metadata: unknown): {
  provider: string;
  model: string;
} {
  if (metadata && typeof metadata === "object" && !Array.isArray(metadata)) {
    const m = metadata as Record<string, unknown>;
    const provider =
      typeof m.embeddingProvider === "string" && m.embeddingProvider.trim()
        ? m.embeddingProvider.trim()
        : "gemini";
    const model =
      typeof m.embeddingModel === "string" && m.embeddingModel.trim()
        ? m.embeddingModel.trim()
        : env.geminiEmbeddingModel;
    return { provider, model };
  }
  return { provider: "gemini", model: env.geminiEmbeddingModel };
}

async function ensureBackupTable(): Promise<void> {
  await prisma.$executeRawUnsafe(`
    CREATE TABLE IF NOT EXISTS "DocumentChunkEmbeddingBackup" (
      "chunkId" UUID NOT NULL,
      "documentId" UUID NOT NULL,
      "embedding" vector(768),
      "embeddingStatus" TEXT NOT NULL,
      "originalMetadata" JSONB,
      "contentHash" TEXT,
      "originalProvider" TEXT NOT NULL,
      "originalModel" TEXT,
      "backedUpAt" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      CONSTRAINT "DocumentChunkEmbeddingBackup_pkey" PRIMARY KEY ("chunkId")
    );
  `);

  await prisma.$executeRawUnsafe(`
    CREATE INDEX IF NOT EXISTS "DocumentChunkEmbeddingBackup_documentId_idx"
      ON "DocumentChunkEmbeddingBackup"("documentId");
  `);
}

async function loadSourceChunks(documentId: string): Promise<SourceChunkRow[]> {
  return prisma.$queryRaw<SourceChunkRow[]>`
    SELECT
      dc."id"::text AS "chunkId",
      dp."documentId"::text AS "documentId",
      dc."embeddingStatus"::text AS "embeddingStatus",
      dc."contentHash",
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

async function loadBackupChunks(documentId: string): Promise<BackupChunkRow[]> {
  return prisma.$queryRaw<BackupChunkRow[]>`
    SELECT
      "chunkId"::text AS "chunkId",
      "documentId"::text AS "documentId",
      "embeddingStatus",
      "contentHash",
      "originalMetadata",
      "originalProvider",
      "originalModel",
      "backedUpAt",
      "embedding"::text AS "vectorText",
      vector_dims("embedding")::int AS "vectorDims"
    FROM "DocumentChunkEmbeddingBackup"
    WHERE "documentId" = ${documentId}::uuid
    ORDER BY "chunkId" ASC
  `;
}

async function verifyBackupAgainstSource(documentId: string) {
  const [sourceRows, backupRows] = await Promise.all([
    loadSourceChunks(documentId),
    loadBackupChunks(documentId),
  ]);

  const sourceById = new Map<string, SourceChunkRow>();
  for (const row of sourceRows) {
    sourceById.set(row.chunkId, row);
  }
  const backupById = new Map<string, BackupChunkRow>();
  for (const row of backupRows) {
    backupById.set(row.chunkId, row);
  }

  const missingInBackup: string[] = [];
  const extraInBackup: string[] = [];
  const dimensionMismatches: string[] = [];
  const vectorMismatches: string[] = [];
  const metadataMismatches: string[] = [];
  const statusMismatches: string[] = [];
  const contentHashMismatches: string[] = [];

  let sourceNonNullVectors = 0;
  let backupNonNullVectors = 0;
  let exactTextVectorMatches = 0;

  for (const src of sourceRows) {
    if (src.vectorText !== null) sourceNonNullVectors += 1;
    const bak = backupById.get(src.chunkId);
    if (!bak) {
      missingInBackup.push(src.chunkId);
      continue;
    }

    if (bak.embeddingStatus !== src.embeddingStatus) {
      statusMismatches.push(src.chunkId);
    }

    if ((bak.contentHash ?? null) !== (src.contentHash ?? null)) {
      contentHashMismatches.push(src.chunkId);
    }

    if (canonicalJson(bak.originalMetadata) !== canonicalJson(src.metadata)) {
      metadataMismatches.push(src.chunkId);
    }

    if (bak.vectorText !== null) {
      backupNonNullVectors += 1;
      if (bak.vectorDims !== EXPECTED_DIMENSIONS) {
        dimensionMismatches.push(src.chunkId);
      }
    }

    if ((src.vectorText === null) !== (bak.vectorText === null)) {
      vectorMismatches.push(src.chunkId);
    } else if (src.vectorText !== null && bak.vectorText !== null) {
      if (src.vectorText === bak.vectorText) {
        exactTextVectorMatches += 1;
      }
      const srcNums = parseVectorNumbers(src.vectorText);
      const bakNums = parseVectorNumbers(bak.vectorText);
      let floatsMatch = srcNums.length === bakNums.length;
      if (floatsMatch) {
        for (let i = 0; i < srcNums.length; i++) {
          if (srcNums[i] !== bakNums[i]) {
            floatsMatch = false;
            break;
          }
        }
      }
      if (!floatsMatch) {
        vectorMismatches.push(src.chunkId);
      }
    }
  }

  for (const bak of backupRows) {
    if (!sourceById.has(bak.chunkId)) {
      extraInBackup.push(bak.chunkId);
    }
  }

  const passed =
    sourceRows.length > 0 &&
    sourceRows.length === backupRows.length &&
    sourceNonNullVectors === backupNonNullVectors &&
    missingInBackup.length === 0 &&
    extraInBackup.length === 0 &&
    dimensionMismatches.length === 0 &&
    vectorMismatches.length === 0 &&
    metadataMismatches.length === 0 &&
    statusMismatches.length === 0 &&
    contentHashMismatches.length === 0;

  return {
    passed,
    documentId,
    sourceChunkCount: sourceRows.length,
    backupRowCount: backupRows.length,
    sourceNonNullVectors,
    backupNonNullVectors,
    exactTextVectorMatches,
    missingInBackupCount: missingInBackup.length,
    extraInBackupCount: extraInBackup.length,
    dimensionMismatchCount: dimensionMismatches.length,
    vectorMismatchCount: vectorMismatches.length,
    metadataMismatchCount: metadataMismatches.length,
    statusMismatchCount: statusMismatches.length,
    contentHashMismatchCount: contentHashMismatches.length,
    sampleBackupProvenance: backupRows[0]
      ? {
          originalProvider: backupRows[0].originalProvider,
          originalModel: backupRows[0].originalModel,
          backedUpAt: backupRows[0].backedUpAt,
        }
      : null,
  };
}

async function main() {
  const { documentId, verifyOnly } = parseCliArgs(process.argv.slice(2));

  await ensureBackupTable();

  const sourceRows = await loadSourceChunks(documentId);
  if (sourceRows.length === 0) {
    throw new Error(`No DocumentChunk records found for document ${documentId}`);
  }

  const existingBackupRows = await loadBackupChunks(documentId);
  let mode: "CREATED_BACKUP" | "IDEMPOTENT_REUSE_EXISTING" | "VERIFY_ONLY" =
    "VERIFY_ONLY";
  let insertedCount = 0;

  if (!verifyOnly) {
    if (existingBackupRows.length > 0) {
      // Never overwrite an existing backup silently.
      mode = "IDEMPOTENT_REUSE_EXISTING";
    } else {
      // Validate all source rows before starting the transactional backup insert.
      const seenIds = new Set<string>();
      for (const row of sourceRows) {
        if (seenIds.has(row.chunkId)) {
          throw new Error(`Duplicate source chunkId detected: ${row.chunkId}`);
        }
        seenIds.add(row.chunkId);
        if (row.vectorText === null) {
          throw new Error(
            `Source chunk ${row.chunkId} has NULL embedding; refusing incomplete Gemini backup.`
          );
        }
        if (row.vectorDims !== EXPECTED_DIMENSIONS) {
          throw new Error(
            `Source chunk ${row.chunkId} has ${row.vectorDims} dimensions (expected ${EXPECTED_DIMENSIONS}).`
          );
        }
        parseVectorNumbers(row.vectorText);
      }

      const backedUpAt = new Date();
      insertedCount = await prisma.$transaction(
        async (tx) => {
          let totalInserted = 0;
          for (let i = 0; i < sourceRows.length; i += INSERT_BATCH_SIZE) {
            const batch = sourceRows.slice(i, i + INSERT_BATCH_SIZE);
            for (const row of batch) {
              const { provider, model } = resolveOriginalProvenance(row.metadata);
              const metaJson =
                row.metadata !== null && row.metadata !== undefined
                  ? JSON.stringify(row.metadata)
                  : null;
              const affected = await tx.$executeRaw`
                INSERT INTO "DocumentChunkEmbeddingBackup" (
                  "chunkId",
                  "documentId",
                  "embedding",
                  "embeddingStatus",
                  "originalMetadata",
                  "contentHash",
                  "originalProvider",
                  "originalModel",
                  "backedUpAt"
                )
                VALUES (
                  ${row.chunkId}::uuid,
                  ${row.documentId}::uuid,
                  ${row.vectorText}::vector,
                  ${row.embeddingStatus},
                  ${metaJson}::jsonb,
                  ${row.contentHash},
                  ${provider},
                  ${model},
                  ${backedUpAt}
                )
                ON CONFLICT ("chunkId") DO NOTHING
              `;
              totalInserted += affected;
            }
          }
          return totalInserted;
        },
        { timeout: 60_000, maxWait: 10_000 }
      );
      mode = "CREATED_BACKUP";
    }
  }

  const verification = await verifyBackupAgainstSource(documentId);

  console.log(
    JSON.stringify(
      {
        mode,
        insertedCount,
        verification,
      },
      null,
      2
    )
  );

  if (!verification.passed) {
    process.exitCode = 1;
  }
}

main()
  .catch((err) => {
    console.error("Gemini backup failed:", err);
    process.exitCode = 1;
  })
  .finally(async () => {
    await prisma.$disconnect();
  });
