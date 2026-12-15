import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";
import {
  generateEmbedding,
  getActiveEmbeddingProvider,
  type EmbeddingProvider,
} from "../embedding/embedding.service.js";
import {
  isRetrievalPausedByMigration,
  type RetrievalPauseState,
} from "../embedding/embedding-migration-guard.js";

export interface RetrievalFilters {
  tenantId?: string;
  ownerId?: string;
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
  extractionMethod?: string | null;
  sourceCoordinates?: Record<string, unknown> | null;
  metadata?: Record<string, unknown> | null;
  distance: number;
  pageNumber: number;
  documentId: string;
  documentName: string;
  tableId?: string | null;
  tableType?: string | null;
}

export interface VectorSearchDependencies {
  checkRetrievalPause?: (documentId?: string) => Promise<RetrievalPauseState>;
  getStoredProviders?: (filters?: RetrievalFilters) => Promise<string[]>;
  getActiveProvider?: () => EmbeddingProvider;
  embedQuery?: (
    query: string,
    taskType: "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY"
  ) => Promise<number[]>;
  querySimilarRows?: (
    vectorString: string,
    limit: number,
    filters?: RetrievalFilters
  ) => Promise<VectorSearchResult[]>;
}

async function fetchStoredProvidersForScope(
  filters?: RetrievalFilters
): Promise<string[]> {
  const tenantId = filters?.tenantId ?? null;
  const ownerId = filters?.ownerId ?? null;
  const docId = filters?.documentId ?? null;
  const contentType = filters?.contentType ?? null;
  const pageNum = filters?.pageNumber ?? null;

  const rows = await prisma.$queryRaw<Array<{ provider: string }>>`
    SELECT DISTINCT
      COALESCE(dc."metadata"->>'embeddingProvider', 'gemini') AS "provider"
    FROM "DocumentChunk" dc
    INNER JOIN "DocumentPage" dp
      ON dc."documentPageId" = dp."id"
    INNER JOIN "Document" d
      ON dp."documentId" = d."id"
    WHERE dc."embedding" IS NOT NULL
      AND (${tenantId}::text IS NULL OR d."tenantId" = ${tenantId}::text)
      AND (${ownerId}::text IS NULL OR d."ownerId" = ${ownerId}::text)
      AND (${docId}::uuid IS NULL OR d."id" = ${docId}::uuid)
      AND (${contentType}::text IS NULL OR dc."contentType" = ${contentType}::text)
      AND (${pageNum}::int IS NULL OR dp."pageNumber" = ${pageNum}::int)
  `;

  return rows.map((r) => r.provider.trim().toLowerCase());
}

async function fetchSimilarRowsFromDb(
  vectorString: string,
  limit: number,
  filters?: RetrievalFilters
): Promise<VectorSearchResult[]> {
  const tenantId = filters?.tenantId ?? null;
  const ownerId = filters?.ownerId ?? null;
  const docId = filters?.documentId ?? null;
  const contentType = filters?.contentType ?? null;
  const pageNum = filters?.pageNumber ?? null;

  return prisma.$queryRaw<VectorSearchResult[]>`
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
      AND (${tenantId}::text IS NULL OR d."tenantId" = ${tenantId}::text)
      AND (${ownerId}::text IS NULL OR d."ownerId" = ${ownerId}::text)
      AND (${docId}::uuid IS NULL OR d."id" = ${docId}::uuid)
      AND (${contentType}::text IS NULL OR dc."contentType" = ${contentType}::text)
      AND (${pageNum}::int IS NULL OR dp."pageNumber" = ${pageNum}::int)
    ORDER BY dc."embedding" <=> ${vectorString}::vector ASC
    LIMIT ${limit}
  `;
}

export async function assertVectorRetrievalReady(
  filters?: RetrievalFilters,
  deps: Pick<
    VectorSearchDependencies,
    "checkRetrievalPause" | "getStoredProviders" | "getActiveProvider"
  > = {}
): Promise<EmbeddingProvider> {
  const checkPause = deps.checkRetrievalPause ?? isRetrievalPausedByMigration;
  const pauseState = await checkPause(filters?.documentId);
  if (pauseState.paused) {
    throw new ApiError(
      503,
      pauseState.reason ??
        "Semantic retrieval is temporarily paused during embedding migration."
    );
  }

  const getActiveProvider = deps.getActiveProvider ?? getActiveEmbeddingProvider;
  const activeProvider = getActiveProvider();

  const getStoredProviders =
    deps.getStoredProviders ?? fetchStoredProvidersForScope;
  const storedProviders = await getStoredProviders(filters);

  if (storedProviders.length > 1) {
    throw new ApiError(
      503,
      `Mixed embedding providers detected (${storedProviders.join(
        ", "
      )}); semantic retrieval is blocked until migration completes.`
    );
  }

  if (storedProviders.length === 1 && storedProviders[0] !== activeProvider) {
    throw new ApiError(
      503,
      `Embedding provider mismatch: active query provider is "${activeProvider}" while stored vectors belong to "${storedProviders[0]}".`
    );
  }

  return activeProvider;
}

export async function searchSimilarChunks(
  query: string,
  limit: number = 5,
  filters?: RetrievalFilters,
  deps: VectorSearchDependencies = {}
): Promise<VectorSearchResult[]> {
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new Error("Limit must be an integer between 1 and 100");
  }

  await assertVectorRetrievalReady(filters, deps);

  const embedQuery =
    deps.embedQuery ??
    ((q: string, taskType: "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY") =>
      generateEmbedding(q, taskType));

  const queryEmbedding = await embedQuery(query, "RETRIEVAL_QUERY");
  const vectorString = `[${queryEmbedding.join(",")}]`;

  const queryRows = deps.querySimilarRows ?? fetchSimilarRowsFromDb;
  return queryRows(vectorString, limit, filters);
}
