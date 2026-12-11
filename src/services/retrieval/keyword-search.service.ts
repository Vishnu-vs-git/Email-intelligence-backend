
import prisma from "../../config/database.js";

interface KeywordSearchResult {
  id: string;
  content: string;
  rank: number;
  pageNumber: number;
  documentId: string;
  documentName: string;
}

export async function searchKeywordChunks(
  query: string,
  limit: number = 5
): Promise<KeywordSearchResult[]> {
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new Error("Limit must be an integer between 1 and 100");
  }

  const results = await prisma.$queryRaw<KeywordSearchResult[]>`
    SELECT
      dc."id",
      dc."content",
      ts_rank(
        to_tsvector('english', dc."content"),
        plainto_tsquery('english', ${query})
      ) AS "rank",
      dp."pageNumber",
      d."id" AS "documentId",
      d."originalName" AS "documentName"
    FROM "DocumentChunk" dc
    INNER JOIN "DocumentPage" dp
      ON dc."documentPageId" = dp."id"
    INNER JOIN "Document" d
      ON dp."documentId" = d."id"
    WHERE to_tsvector('english', dc."content")
      @@ plainto_tsquery('english', ${query})
    ORDER BY "rank" DESC
    LIMIT ${limit}
  `;

  return results;
}
