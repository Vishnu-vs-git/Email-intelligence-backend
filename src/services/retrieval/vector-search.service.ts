import prisma from "../../config/database.js";
import { generateEmbedding } from "../embedding/embedding.service.js";

export interface RetrievalFilters {
  documentId?: string;
  contentType?: string;
  pageNumber?: number;
}

export interface VectorSearchResult {
  id: string;
  content: string;
  contentType: string;
  headingContext: string | null;
  confidence: number | null;
  distance: number;
  pageNumber: number;
  documentId: string;
  documentName: string;
}

export async function searchSimilarChunks(
  query: string,
  limit: number = 5,
  filters?: RetrievalFilters
): Promise<VectorSearchResult[]> {
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new Error("Limit must be an integer between 1 and 100");
  }

  const queryEmbedding = await generateEmbedding(query, "RETRIEVAL_QUERY");
  const vectorString = `[${queryEmbedding.join(",")}]`;

  const docId = filters?.documentId ?? null;
  const contentType = filters?.contentType ?? null;
  const pageNum = filters?.pageNumber ?? null;

  const results = await prisma.$queryRaw<VectorSearchResult[]>`
    SELECT
      dc."id",
      dc."content",
      dc."contentType",
      dc."headingContext",
      dc."confidence",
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
      AND (${docId}::uuid IS NULL OR d."id" = ${docId}::uuid)
      AND (${contentType}::text IS NULL OR dc."contentType" = ${contentType}::text)
      AND (${pageNum}::int IS NULL OR dp."pageNumber" = ${pageNum}::int)
    ORDER BY dc."embedding" <=> ${vectorString}::vector ASC
    LIMIT ${limit}
  `;

  return results;
}
