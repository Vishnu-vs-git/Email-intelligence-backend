import type { Prisma } from "@prisma/client";
import prisma from "../../config/database.js";

const EMBEDDING_DIMENSIONS = 768;

export interface EmbeddingProvenanceMetadata {
  embeddingProvider: string;
  embeddingModel: string;
  embeddedAt?: string;
}

export interface BatchEmbeddingItem {
  chunkId: string;
  embedding: number[];
  metadata?: Record<string, unknown>;
}

export interface StoreEmbeddingsBatchOptions {
  provenance?: EmbeddingProvenanceMetadata;
  expectedDimensions?: number;
  transactionRunner?: <T>(
    fn: (tx: Prisma.TransactionClient) => Promise<T>
  ) => Promise<T>;
}

export function validateVector(
  embedding: number[],
  expectedDimensions: number = EMBEDDING_DIMENSIONS,
  label: string = "Embedding"
): void {
  if (!Array.isArray(embedding)) {
    throw new Error(`${label} must be an array`);
  }

  if (embedding.length !== expectedDimensions) {
    throw new Error(
      `Expected ${expectedDimensions} dimensions, received ${embedding.length}`
    );
  }

  if (!embedding.every((val) => typeof val === "number" && Number.isFinite(val))) {
    throw new Error(`${label} contains invalid numerical values`);
  }
}

export async function storeEmbedding(
  chunkId: string,
  embedding: number[],
  provenance?: EmbeddingProvenanceMetadata
): Promise<void> {
  validateVector(embedding, EMBEDDING_DIMENSIONS);

  const vectorString = `[${embedding.join(",")}]`;

  const updatedRows = provenance
    ? await prisma.$executeRaw`
        UPDATE "DocumentChunk"
        SET "embedding" = ${vectorString}::vector,
            "embeddingStatus" = 'COMPLETED',
            "metadata" = COALESCE("metadata", '{}'::jsonb) || ${JSON.stringify({
              embeddingProvider: provenance.embeddingProvider,
              embeddingModel: provenance.embeddingModel,
              embeddedAt: provenance.embeddedAt ?? new Date().toISOString(),
            })}::jsonb,
            "updatedAt" = (NOW() AT TIME ZONE 'UTC')
        WHERE "id" = ${chunkId}::uuid
      `
    : await prisma.$executeRaw`
        UPDATE "DocumentChunk"
        SET "embedding" = ${vectorString}::vector,
            "embeddingStatus" = 'COMPLETED'
        WHERE "id" = ${chunkId}::uuid
      `;

  if (updatedRows !== 1) {
    throw new Error(`DocumentChunk not found: ${chunkId}`);
  }
}

export async function storeEmbeddingsBatch(
  items: BatchEmbeddingItem[],
  options: StoreEmbeddingsBatchOptions = {}
): Promise<number> {
  if (!Array.isArray(items) || items.length === 0) {
    throw new Error("Embedding batch cannot be empty");
  }

  const expectedDimensions = options.expectedDimensions ?? EMBEDDING_DIMENSIONS;
  const seenIds = new Set<string>();

  // Validate all vectors and chunk IDs before opening a database transaction.
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (!item || typeof item.chunkId !== "string" || !item.chunkId.trim()) {
      throw new Error(`Invalid chunkId at batch index ${i}`);
    }
    if (seenIds.has(item.chunkId)) {
      throw new Error(`Duplicate chunkId in batch: ${item.chunkId}`);
    }
    seenIds.add(item.chunkId);
    validateVector(
      item.embedding,
      expectedDimensions,
      `Embedding for chunk ${item.chunkId}`
    );
  }

  const embeddedAt = options.provenance?.embeddedAt ?? new Date().toISOString();
  const runTransaction =
    options.transactionRunner ??
    ((fn: (tx: Prisma.TransactionClient) => Promise<number>) =>
      prisma.$transaction(fn));

  return runTransaction(async (tx) => {
    let updatedCount = 0;

    for (const item of items) {
      const vectorString = `[${item.embedding.join(",")}]`;
      const metaPatch: Record<string, unknown> = {
        ...(item.metadata ?? {}),
        ...(options.provenance
          ? {
              embeddingProvider: options.provenance.embeddingProvider,
              embeddingModel: options.provenance.embeddingModel,
              embeddedAt,
            }
          : {}),
      };

      const hasMetaPatch = Object.keys(metaPatch).length > 0;
      const updatedRows = hasMetaPatch
        ? await tx.$executeRaw`
            UPDATE "DocumentChunk"
            SET "embedding" = ${vectorString}::vector,
                "embeddingStatus" = 'COMPLETED',
                "metadata" = COALESCE("metadata", '{}'::jsonb) || ${JSON.stringify(
                  metaPatch
                )}::jsonb,
                "updatedAt" = (NOW() AT TIME ZONE 'UTC')
            WHERE "id" = ${item.chunkId}::uuid
          `
        : await tx.$executeRaw`
            UPDATE "DocumentChunk"
            SET "embedding" = ${vectorString}::vector,
                "embeddingStatus" = 'COMPLETED',
                "updatedAt" = (NOW() AT TIME ZONE 'UTC')
            WHERE "id" = ${item.chunkId}::uuid
          `;

      if (updatedRows !== 1) {
        throw new Error(`DocumentChunk not found: ${item.chunkId}`);
      }
      updatedCount += 1;
    }

    return updatedCount;
  });
}
