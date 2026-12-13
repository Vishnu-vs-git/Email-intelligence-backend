import "dotenv/config";
import prisma from "../src/config/database.js";

const EXPECTED_DIMENSIONS = 768;

interface BackupRowForRestore {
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

interface TargetChunkForRestore {
  chunkId: string;
  contentHash: string | null;
}

function parseArgs(argv: string[]) {
  const docArg = argv.find((a) => a.startsWith("--document-id="));
  const documentId = docArg
    ? docArg.slice("--document-id=".length).trim()
    : "";
  const allDocuments = argv.includes("--all-documents");
  const confirmRestore = argv.includes("--confirm-restore");
  const dryRun = argv.includes("--dry-run");
  return { documentId, allDocuments, confirmRestore, dryRun };
}

function validateVectorText(vectorText: string | null, chunkId: string): void {
  if (!vectorText) {
    throw new Error(`Backup vector is NULL for chunk ${chunkId}`);
  }
  const parsed = JSON.parse(vectorText) as unknown;
  if (!Array.isArray(parsed) || parsed.length !== EXPECTED_DIMENSIONS) {
    throw new Error(
      `Backup vector for chunk ${chunkId} does not have ${EXPECTED_DIMENSIONS} dimensions`
    );
  }
  for (let i = 0; i < parsed.length; i++) {
    const val = parsed[i];
    if (typeof val !== "number" || !Number.isFinite(val)) {
      throw new Error(
        `Backup vector for chunk ${chunkId} contains non-finite value at index ${i}`
      );
    }
  }
}

async function validateBackupCompletenessForDocument(documentId: string) {
  const [backupRows, targetChunks] = await Promise.all([
    prisma.$queryRaw<BackupRowForRestore[]>`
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
    `,
    prisma.$queryRaw<TargetChunkForRestore[]>`
      SELECT
        dc."id"::text AS "chunkId",
        dc."contentHash"
      FROM "DocumentChunk" dc
      INNER JOIN "DocumentPage" dp
        ON dp."id" = dc."documentPageId"
      WHERE dp."documentId" = ${documentId}::uuid
    `,
  ]);

  if (backupRows.length === 0) {
    throw new Error(`No backup rows found for document ${documentId}`);
  }
  if (targetChunks.length === 0) {
    throw new Error(`No DocumentChunk rows found for document ${documentId}`);
  }

  const backupById = new Map<string, BackupRowForRestore>();
  for (const row of backupRows) {
    if (backupById.has(row.chunkId)) {
      throw new Error(`Duplicate backup chunkId detected: ${row.chunkId}`);
    }
    if (row.vectorDims !== EXPECTED_DIMENSIONS) {
      throw new Error(
        `Backup chunk ${row.chunkId} has ${row.vectorDims} dimensions (expected ${EXPECTED_DIMENSIONS})`
      );
    }
    validateVectorText(row.vectorText, row.chunkId);
    backupById.set(row.chunkId, row);
  }

  const missingInBackup: string[] = [];
  const contentHashDrift: string[] = [];
  for (const target of targetChunks) {
    const bak = backupById.get(target.chunkId);
    if (!bak) {
      missingInBackup.push(target.chunkId);
      continue;
    }
    if ((bak.contentHash ?? null) !== (target.contentHash ?? null)) {
      contentHashDrift.push(target.chunkId);
    }
  }

  if (
    missingInBackup.length > 0 ||
    backupRows.length !== targetChunks.length
  ) {
    throw new Error(
      `Incomplete backup for document ${documentId}: target=${targetChunks.length}, backup=${backupRows.length}, missing=${missingInBackup.length}`
    );
  }

  if (contentHashDrift.length > 0) {
    throw new Error(
      `Refusing rollback: ${contentHashDrift.length} chunk(s) changed contentHash since backup (first: ${contentHashDrift[0]}).`
    );
  }

  return {
    documentId,
    backupCount: backupRows.length,
    targetCount: targetChunks.length,
    sampleProvider: backupRows[0].originalProvider,
    sampleModel: backupRows[0].originalModel,
  };
}

async function resolveTargetDocumentIds(
  documentId: string,
  allDocuments: boolean
): Promise<string[]> {
  const tableCheck = await prisma.$queryRaw<Array<{ exists: boolean }>>`
    SELECT EXISTS (
      SELECT 1
      FROM information_schema.tables
      WHERE table_schema = 'public'
        AND table_name = 'DocumentChunkEmbeddingBackup'
    ) AS "exists"
  `;
  if (!tableCheck[0]?.exists) {
    throw new Error(
      `Backup table "DocumentChunkEmbeddingBackup" does not exist.`
    );
  }

  if (!allDocuments) {
    return [documentId];
  }

  const rows = await prisma.$queryRaw<Array<{ documentId: string }>>`
    SELECT DISTINCT "documentId"::text AS "documentId"
    FROM "DocumentChunkEmbeddingBackup"
    ORDER BY "documentId" ASC
  `;
  if (rows.length === 0) {
    throw new Error(`Backup table "DocumentChunkEmbeddingBackup" is empty.`);
  }
  return rows.map((r) => r.documentId);
}

async function main() {
  const { documentId, allDocuments, confirmRestore, dryRun } = parseArgs(
    process.argv.slice(2)
  );

  if (!documentId && !allDocuments) {
    throw new Error(
      "Missing target selector: pass --document-id=<uuid> or --all-documents."
    );
  }

  if (documentId && allDocuments) {
    throw new Error(
      "Specify either --document-id=<uuid> or --all-documents, not both."
    );
  }

  const targetIds = await resolveTargetDocumentIds(documentId, allDocuments);
  const preflights = await Promise.all(
    targetIds.map((id) => validateBackupCompletenessForDocument(id))
  );
  const totalTargetCount = preflights.reduce((s, p) => s + p.targetCount, 0);

  if (dryRun) {
    console.log(
      JSON.stringify(
        {
          mode: "DRY_RUN_VERIFIED",
          scope: allDocuments ? "ALL_DOCUMENTS" : "SINGLE_DOCUMENT",
          totalBackupCount: preflights.reduce((s, p) => s + p.backupCount, 0),
          totalTargetCount,
          documents: preflights,
          backupPreserved: true,
          message:
            "Backup verified complete; no DocumentChunk rows were modified.",
        },
        null,
        2
      )
    );
    return;
  }

  if (!confirmRestore) {
    throw new Error(
      "Explicit confirmation required: pass --confirm-restore to restore embeddings from backup (or --dry-run to validate only)."
    );
  }

  const restoredRows = await prisma.$transaction(
    async (tx) => {
      let totalUpdated = 0;
      for (const pf of preflights) {
        const updatedCount = await tx.$executeRaw`
          UPDATE "DocumentChunk" dc
          SET "embedding" = bak."embedding",
              "embeddingStatus" = bak."embeddingStatus"::"ChunkEmbeddingStatus",
              "metadata" = bak."originalMetadata",
              "updatedAt" = (NOW() AT TIME ZONE 'UTC')
          FROM "DocumentChunkEmbeddingBackup" bak
          WHERE dc."id" = bak."chunkId"
            AND bak."documentId" = ${pf.documentId}::uuid
        `;

        if (updatedCount !== pf.targetCount) {
          throw new Error(
            `Atomic rollback count mismatch for ${pf.documentId}: updated ${updatedCount}, expected ${pf.targetCount}`
          );
        }
        totalUpdated += updatedCount;
      }

      return totalUpdated;
    },
    { timeout: 60_000, maxWait: 10_000 }
  );

  const remainingBackup = await prisma.$queryRaw<Array<{ cnt: bigint }>>`
    SELECT COUNT(*) AS cnt
    FROM "DocumentChunkEmbeddingBackup"
  `;

  console.log(
    JSON.stringify(
      {
        mode: "RESTORED_FROM_BACKUP",
        scope: allDocuments ? "ALL_DOCUMENTS" : "SINGLE_DOCUMENT",
        restoredRows,
        backupRowsRetained: Number(remainingBackup[0]?.cnt ?? 0n),
      },
      null,
      2
    )
  );
}

main()
  .catch((err) => {
    console.error("Rollback failed:", err);
    process.exitCode = 1;
  })
  .finally(async () => {
    await prisma.$disconnect();
  });
