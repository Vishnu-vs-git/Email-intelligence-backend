import prisma from "../../config/database.js";
import type { RetrievalFilters } from "./vector-search.service.js";

export interface KeywordSearchResult {
  id: string;
  content: string;
  contentType: string;
  headingContext: string | null;
  confidence: number | null;
  extractionMethod?: string | null;
  sourceCoordinates?: Record<string, unknown> | null;
  metadata?: Record<string, unknown> | null;
  rank: number;
  pageNumber: number;
  documentId: string;
  documentName: string;
  tableId?: string | null;
  tableType?: string | null;
}

export async function strictThenFallback<T>(
  strict: () => Promise<T[]>,
  fallback: () => Promise<T[]>
): Promise<T[]> {
  const results = await strict();
  return results.length > 0 ? results : fallback();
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

  const runSearch = (fallback: boolean) => prisma.$queryRaw<KeywordSearchResult[]>`
    SELECT
      dc."id",
      dc."content",
      dc."contentType",
      dc."headingContext",
      dc."confidence",
      dc."extractionMethod",
      dc."sourceCoordinates",
      dc."metadata",
      dc."metadata"->>'table_id' AS "tableId",
      dc."metadata"->>'table_type' AS "tableType",
      (
        ts_rank(
          to_tsvector('english', coalesce(dc."headingContext", '') || ' ' || dc."content"),
          CASE WHEN ${fallback}::boolean THEN websearch_to_tsquery('english', ${query}) ELSE plainto_tsquery('english', ${query}) END
        ) +
        0.5 * ts_rank(
          to_tsvector('simple', coalesce(dc."headingContext", '') || ' ' || dc."content"),
          CASE WHEN ${fallback}::boolean THEN websearch_to_tsquery('simple', ${query}) ELSE plainto_tsquery('simple', ${query}) END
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
          @@ CASE WHEN ${fallback}::boolean THEN websearch_to_tsquery('english', ${query}) ELSE plainto_tsquery('english', ${query}) END
        OR to_tsvector('simple', coalesce(dc."headingContext", '') || ' ' || dc."content")
          @@ CASE WHEN ${fallback}::boolean THEN websearch_to_tsquery('simple', ${query}) ELSE plainto_tsquery('simple', ${query}) END
      )
      AND (${tenantId}::text IS NULL OR d."tenantId" = ${tenantId}::text)
      AND (${ownerId}::text IS NULL OR d."ownerId" = ${ownerId}::text)
      AND (${docId}::uuid IS NULL OR d."id" = ${docId}::uuid)
      AND (${contentType}::text IS NULL OR dc."contentType" = ${contentType}::text)
      AND (${pageNum}::int IS NULL OR dp."pageNumber" = ${pageNum}::int)
    ORDER BY "rank" DESC
    LIMIT ${limit}
  `;

  // Keep the precision of the original AND query; relax to PostgreSQL's parsed OR
  // semantics only when strict search found nothing. Scope filters are identical.
  return strictThenFallback(() => runSearch(false), () => runSearch(true));
}
