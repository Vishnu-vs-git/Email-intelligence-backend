
import prisma from "../../config/database.js";

const EMBEDDING_DIMENSIONS = 768;

export async function storeEmbedding(
  chunkId: string,
  embedding: number[]
): Promise<void> {
  if (embedding.length !== EMBEDDING_DIMENSIONS) {
    throw new Error(
      `Expected ${EMBEDDING_DIMENSIONS} dimensions, received ${embedding.length}`
    );
  }

  if (!embedding.every(Number.isFinite)) {
    throw new Error("Embedding contains invalid numerical values");
  }

  const vectorString = `[${embedding.join(",")}]`;

  const updatedRows = await prisma.$executeRaw`
    UPDATE "DocumentChunk"
    SET "embedding" = ${vectorString}::vector,
        "embeddingStatus" = 'COMPLETED'
    WHERE "id" = ${chunkId}::uuid
  `;

  if (updatedRows !== 1) {
    throw new Error(`DocumentChunk not found: ${chunkId}`);
  }
}
