import prisma from "../../config/database.js";
import type { RetrievalFilters } from "./vector-search.service.js";

export interface KeywordSearchResult {
  id: string;
  content: string;
  contentType: string;
  headingContext: string | null;
  confidence: number | null;
  rank: number;
  pageNumber: number;
  documentId: string;
  documentName: string;
  tableId?: string | null;
  tableType?: string | null;
}

export async function searchKeywordChunks(
  query: string,
  limit: number = 5,
  filters?: RetrievalFilters
): Promise<KeywordSearchResult[]> {
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new Error("Limit must be an integer between 1 and 100");
  }

  const tenantId = filters?.tenantId ?? null;
  const ownerId = filters?.ownerId ?? null;
  const docId = filters?.documentId ?? null;
  const contentType = filters?.contentType ?? null;
  const pageNum = filters?.pageNumber ?? null;

  // Search both English stemmed text + simple exact tokens (for financial codes like 12.2, SoCTE, 2024-25).
  const results = await prisma.$queryRaw<KeywordSearchResult[]>`
    SELECT
      dc."id",
      dc."content",
      dc."contentType",
      dc."headingContext",
      dc."confidence",
      dc."metadata"->>'table_id' AS "tableId",
      dc."metadata"->>'table_type' AS "tableType",
      (
        ts_rank(
          to_tsvector('english', coalesce(dc."headingContext", '') || ' ' || dc."content"),
          plainto_tsquery('english', ${query})
        ) +
        0.5 * ts_rank(
          to_tsvector('simple', coalesce(dc."headingContext", '') || ' ' || dc."content"),
          plainto_tsquery('simple', ${query})
        )
      ) AS "rank",
      dp."pageNumber",
      d."id" AS "documentId",
      d."originalName" AS "documentName"
    FROM "DocumentChunk" dc
    INNER JOIN "DocumentPage" dp
      ON dc."documentPageId" = dp."id"
    INNER JOIN "Document" d
      ON dp."documentId" = d."id"
    WHERE (
        to_tsvector('english', coalesce(dc."headingContext", '') || ' ' || dc."content")
          @@ plainto_tsquery('english', ${query})
        OR to_tsvector('simple', coalesce(dc."headingContext", '') || ' ' || dc."content")
          @@ plainto_tsquery('simple', ${query})
      )
      AND (${tenantId}::text IS NULL OR d."tenantId" = ${tenantId}::text)
      AND (${ownerId}::text IS NULL OR d."ownerId" = ${ownerId}::text)
      AND (${docId}::uuid IS NULL OR d."id" = ${docId}::uuid)
      AND (${contentType}::text IS NULL OR dc."contentType" = ${contentType}::text)
      AND (${pageNum}::int IS NULL OR dp."pageNumber" = ${pageNum}::int)
    ORDER BY "rank" DESC
    LIMIT ${limit}
  `;

  return results;
}
