
import prisma from "../../config/database.js";
import { generateEmbedding } from "../embedding/embedding.service.js";

interface VectorSearchResult {
  id: string;
  content: string;
  distance: number;
  pageNumber: number;
  documentId: string;
  documentName: string;
}

export async function searchSimilarChunks(
  query: string,
  limit: number = 5
): Promise<VectorSearchResult[]> {
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new Error("Limit must be an integer between 1 and 100");
  }

  // 1. Generate embedding for the user's question
  const queryEmbedding = await generateEmbedding(
    query,
    "RETRIEVAL_QUERY"
  );

  // 2. Convert the numerical array into pgvector format
  const vectorString = `[${queryEmbedding.join(",")}]`;

  // 3. Search PostgreSQL using cosine distance
  const results = await prisma.$queryRaw<VectorSearchResult[]>`
    SELECT
      dc."id",
      dc."content",
      dp."pageNumber",
      d."id" AS "documentId",
      d."originalName" AS "documentName",
      dc."embedding" <=> ${vectorString}::vector AS "distance"
    FROM "DocumentChunk" dc
    INNER JOIN "DocumentPage" dp
      ON dc."documentPageId" = dp."id"
    INNER JOIN "Document" d
      ON dp."documentId" = d."id"
    WHERE dc."embedding" IS NOT NULL
    ORDER BY dc."embedding" <=> ${vectorString}::vector ASC
    LIMIT ${limit}
  `;

  return results;
}
