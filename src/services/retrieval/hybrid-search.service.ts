import prisma from "../../config/database.js";
import {
  searchSimilarChunks,
  type RetrievalFilters,
  type VectorSearchResult,
} from "./vector-search.service.js";
import {
  searchKeywordChunks,
  type KeywordSearchResult,
} from "./keyword-search.service.js";

const RRF_K = 60;

const QUANTITATIVE_QUERY_RE =
  /(\d|£|total|balance|net\s+expenditure|assets|liabilities|equity|provisions|receivable|payable|pension|note\s+\d|socte|socne|figure\s+\d|chart|table|how\s+much|compare)/i;

const CHART_QUERY_RE = /(figure\s+\d|chart|graph|trend|del|ame|legend|axis)/i;

export interface FinancialMetricSpec {
  id: string;
  label: string;
  keywordQuery: string;
  contentPatterns: RegExp[];
}

const FINANCIAL_METRIC_DEFINITIONS: Array<{
  id: string;
  label: string;
  queryPattern: RegExp;
  keywordQuery: string;
  contentPatterns: RegExp[];
}> = [
  {
    id: "total_assets",
    label: "Total assets",
    queryPattern: /\btotal\s+assets\b/i,
    keywordQuery: "total assets",
    contentPatterns: [/\btotal\s+assets\b(?!\s+less)/i],
  },
  {
    id: "current_assets",
    label: "Current assets",
    queryPattern: /\b(?:total\s+)?current\s+assets\b/i,
    keywordQuery: "current assets",
    contentPatterns: [/\btotal\s+current\s+assets\b/i, /\bcurrent\s+assets\b/i],
  },
  {
    id: "non_current_assets",
    label: "Non-current assets",
    queryPattern: /\b(?:total\s+)?non[-\s]?current\s+assets\b/i,
    keywordQuery: "non-current assets",
    contentPatterns: [/\bnon[-\s]?current\s+assets\b/i],
  },
  {
    id: "total_liabilities",
    label: "Total liabilities",
    queryPattern: /\btotal\s+liabilities\b/i,
    keywordQuery: "total current liabilities",
    contentPatterns: [
      /\btotal\s+liabilities\b/i,
      /\btotal\s+current\s+liabilities\b/i,
      /\btotal\s+non[-\s]?current\s+liabilities\b/i,
    ],
  },
  {
    id: "current_liabilities",
    label: "Current liabilities",
    queryPattern: /\b(?:total\s+)?current\s+liabilities\b/i,
    keywordQuery: "total current liabilities",
    contentPatterns: [/\btotal\s+current\s+liabilities\b/i, /\bcurrent\s+liabilities\b/i],
  },
  {
    id: "non_current_liabilities",
    label: "Non-current liabilities",
    queryPattern: /\b(?:total\s+)?non[-\s]?current\s+liabilities\b/i,
    keywordQuery: "total non-current liabilities",
    contentPatterns: [
      /\btotal\s+non[-\s]?current\s+liabilities\b/i,
      /\bnon[-\s]?current\s+liabilities\b/i,
    ],
  },
  {
    id: "taxpayers_equity",
    label: "Taxpayers' equity",
    queryPattern: /\b(?:total\s+)?taxpayers['’]?\s*equity\b/i,
    keywordQuery: "total taxpayers equity",
    contentPatterns: [/\btaxpayers['’]?\s*equity\b/i],
  },
];

export interface HybridSearchResult {
  id: string;
  content: string;
  contentType?: string;
  headingContext?: string | null;
  confidence?: number | null;
  extractionMethod?: string | null;
  sourceCoordinates?: Record<string, unknown> | null;
  metadata?: Record<string, unknown> | null;
  pageNumber: number;
  documentId: string;
  documentName: string;
  rrfScore: number;
  vectorRank?: number;
  keywordRank?: number;
  documentPageId?: string;
  tableId?: string | null;
  tableType?: string | null;
  matchedMetrics?: string[];
  expansionSource?: "sibling_table" | "metric_keyword";
}

export interface TableChunkWithContext {
  id: string;
  documentPageId: string;
  tableId: string | null;
  tableType?: string | null;
  content: string;
  contentType: string;
  headingContext: string | null;
  confidence: number | null;
  extractionMethod?: string | null;
  sourceCoordinates?: Record<string, unknown> | null;
  metadata?: Record<string, unknown> | null;
  pageNumber: number;
  documentId: string;
  documentName: string;
}

export interface HybridSearchDependencies {
  vectorSearch?: (
    query: string,
    limit: number,
    filters?: RetrievalFilters
  ) => Promise<VectorSearchResult[]>;
  keywordSearch?: (
    query: string,
    limit: number,
    filters?: RetrievalFilters
  ) => Promise<KeywordSearchResult[]>;
  fetchSiblingTableChunks?: (
    seedChunkIds: string[],
    filters?: RetrievalFilters
  ) => Promise<TableChunkWithContext[]>;
}

/**
 * Identifies requested financial statement metrics in the user query.
 * Avoids double-counting sub-phrases such as `current liabilities` when
 * `total current liabilities` is also present.
 */
export function detectRequestedFinancialMetrics(
  query: string
): FinancialMetricSpec[] {
  const matched: FinancialMetricSpec[] = [];
  const hasExplicitCurrentAssets = /\bcurrent\s+assets\b/i.test(query);
  const hasExplicitCurrentLiabilities = /\bcurrent\s+liabilities\b/i.test(query);
  const hasExplicitNonCurrentAssets = /\bnon[-\s]?current\s+assets\b/i.test(query);
  const hasExplicitNonCurrentLiabilities = /\bnon[-\s]?current\s+liabilities\b/i.test(query);

  for (const def of FINANCIAL_METRIC_DEFINITIONS) {
    if (
      def.id === "current_assets" &&
      hasExplicitNonCurrentAssets &&
      !/\b(?<!non[-\s])current\s+assets\b/i.test(query)
    ) {
      continue;
    }
    if (
      def.id === "current_liabilities" &&
      hasExplicitNonCurrentLiabilities &&
      !/\b(?<!non[-\s])current\s+liabilities\b/i.test(query)
    ) {
      continue;
    }
    // Skip redundant generic current_* if user wrote e.g. "total current liabilities"
    if (
      def.id === "total_assets" &&
      hasExplicitCurrentAssets &&
      !/\btotal\s+assets\b/i.test(query)
    ) {
      continue;
    }
    if (
      def.id === "total_liabilities" &&
      hasExplicitCurrentLiabilities &&
      !/\btotal\s+liabilities\b/i.test(query)
    ) {
      continue;
    }

    if (def.queryPattern.test(query)) {
      matched.push({
        id: def.id,
        label: def.label,
        keywordQuery: def.keywordQuery,
        contentPatterns: def.contentPatterns,
      });
    }
  }

  return matched;
}

export function matchMetricsInChunkContent(
  content: string,
  metrics: FinancialMetricSpec[]
): string[] {
  if (!content || metrics.length === 0) return [];
  const hits: string[] = [];
  for (const metric of metrics) {
    if (metric.contentPatterns.some((re) => re.test(content))) {
      hits.push(metric.id);
    }
  }
  return hits;
}

function extractQueryPeriodAndEntityHints(query: string): {
  yearHint: string | null;
  entityHint: "group" | "core" | null;
} {
  const yearMatch = query.match(/\b(20\d{2})\b/);
  const yearHint = yearMatch ? yearMatch[1] : null;
  const entityHint = /departmental\s+group|\bgroup\b/i.test(query)
    ? "group"
    : /core\s+department|&\s*agencies/i.test(query)
      ? "core"
      : null;
  return { yearHint, entityHint };
}

function matchesQueryQualifiers(
  content: string,
  yearHint: string | null,
  entityHint: "group" | "core" | null
): boolean {
  if (yearHint && !content.includes(yearHint)) {
    return false;
  }
  if (entityHint === "group" && !/\bGroup\b/i.test(content)) {
    return false;
  }
  if (
    entityHint === "core" &&
    !/Core\s+Department|&\s*Agencies/i.test(content)
  ) {
    return false;
  }
  return true;
}

async function defaultFetchSiblingTableChunks(
  seedChunkIds: string[],
  filters?: RetrievalFilters
): Promise<TableChunkWithContext[]> {
  if (seedChunkIds.length === 0) return [];

  const tenantId = filters?.tenantId ?? null;
  const ownerId = filters?.ownerId ?? null;
  const docId = filters?.documentId ?? null;
  const contentType = filters?.contentType ?? null;
  const pageNum = filters?.pageNumber ?? null;

  return prisma.$queryRaw<TableChunkWithContext[]>`
    WITH seed_tables AS (
      SELECT DISTINCT
        dc."documentPageId",
        dc."metadata"->>'table_id' AS "tableId"
      FROM "DocumentChunk" dc
      WHERE dc."id" = ANY(${seedChunkIds}::uuid[])
        AND dc."contentType" = 'FINANCIAL_TABLE'
        AND dc."metadata"->>'table_id' IS NOT NULL
    )
    SELECT
      sib."id"::text AS "id",
      sib."documentPageId"::text AS "documentPageId",
      sib."metadata"->>'table_id' AS "tableId",
      sib."metadata"->>'table_type' AS "tableType",
      sib."content",
      sib."contentType",
      sib."headingContext",
      sib."confidence",
      sib."extractionMethod",
      sib."sourceCoordinates",
      sib."metadata",
      dp."pageNumber"::int AS "pageNumber",
      d."id"::text AS "documentId",
      d."originalName" AS "documentName"
    FROM "DocumentChunk" sib
    INNER JOIN seed_tables st
      ON sib."documentPageId" = st."documentPageId"
     AND sib."metadata"->>'table_id' = st."tableId"
    INNER JOIN "DocumentPage" dp
      ON sib."documentPageId" = dp."id"
    INNER JOIN "Document" d
      ON dp."documentId" = d."id"
    WHERE sib."contentType" = 'FINANCIAL_TABLE'
      AND NOT (sib."id" = ANY(${seedChunkIds}::uuid[]))
      AND (${tenantId}::text IS NULL OR d."tenantId" = ${tenantId}::text)
      AND (${ownerId}::text IS NULL OR d."ownerId" = ${ownerId}::text)
      AND (${docId}::uuid IS NULL OR d."id" = ${docId}::uuid)
      AND (${contentType}::text IS NULL OR sib."contentType" = ${contentType}::text)
      AND (${pageNum}::int IS NULL OR dp."pageNumber" = ${pageNum}::int)
    ORDER BY dp."pageNumber" ASC, sib."chunkIndex" ASC
    LIMIT 12
  `;
}

function isNonFinancialTableCandidate(candidate: {
  content: string;
  tableType?: string | null;
}): boolean {
  if (candidate.tableType === "non_financial") {
    return true;
  }
  return /^\[Table\s*\|/i.test(candidate.content.trim());
}

export async function hybridSearch(
  query: string,
  limit: number = 5,
  filters?: RetrievalFilters,
  deps: HybridSearchDependencies = {}
): Promise<HybridSearchResult[]> {
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new Error("Limit must be an integer between 1 and 100");
  }

  const runVectorSearch = deps.vectorSearch ?? searchSimilarChunks;
  const runKeywordSearch = deps.keywordSearch ?? searchKeywordChunks;
  const fetchSiblings =
    deps.fetchSiblingTableChunks ?? defaultFetchSiblingTableChunks;

  const requestedMetrics = detectRequestedFinancialMetrics(query);
  const isMultiMetric = requestedMetrics.length >= 2;
  const candidateLimit = Math.min(100, Math.max(limit * 2, limit));

  // Run primary vector and keyword searches in parallel.
  const [vectorResults, keywordResults] = await Promise.all([
    runVectorSearch(query, candidateLimit, filters),
    runKeywordSearch(query, candidateLimit, filters),
  ]);

  const resultMap = new Map<string, HybridSearchResult>();
  const isQuantitative = QUANTITATIVE_QUERY_RE.test(query);
  const isChartFocused = CHART_QUERY_RE.test(query);

  const computeContentBoost = (contentType?: string): number => {
    if (isQuantitative && contentType === "FINANCIAL_TABLE") {
      return 0.004;
    }
    if (isChartFocused && contentType === "CHART") {
      return 0.004;
    }
    return 0;
  };

  vectorResults.forEach((result, index) => {
    const rank = index + 1;
    resultMap.set(result.id, {
      id: result.id,
      content: result.content,
      contentType: result.contentType,
      headingContext: result.headingContext,
      confidence: result.confidence,
      extractionMethod: result.extractionMethod,
      sourceCoordinates: result.sourceCoordinates,
      metadata: result.metadata,
      pageNumber: result.pageNumber,
      documentId: result.documentId,
      documentName: result.documentName,
      tableId: result.tableId ?? null,
      tableType: result.tableType ?? null,
      rrfScore: 1 / (RRF_K + rank) + computeContentBoost(result.contentType),
      vectorRank: rank,
    });
  });

  keywordResults.forEach((result, index) => {
    const rank = index + 1;
    const existing = resultMap.get(result.id);

    if (existing) {
      existing.rrfScore += 1 / (RRF_K + rank);
      existing.keywordRank = rank;
    } else {
      resultMap.set(result.id, {
        id: result.id,
        content: result.content,
        contentType: result.contentType,
        headingContext: result.headingContext,
        confidence: result.confidence,
        extractionMethod: result.extractionMethod,
        sourceCoordinates: result.sourceCoordinates,
        metadata: result.metadata,
        pageNumber: result.pageNumber,
        documentId: result.documentId,
        documentName: result.documentName,
        tableId: result.tableId ?? null,
        tableType: result.tableType ?? null,
        rrfScore: 1 / (RRF_K + rank) + computeContentBoost(result.contentType),
        keywordRank: rank,
      });
    }
  });

  if (isMultiMetric) {
    const { yearHint, entityHint } = extractQueryPeriodAndEntityHints(query);
    const coveredMetrics = new Set<string>();

    // Record metrics already covered by initial candidates.
    for (const item of resultMap.values()) {
      const hits = matchMetricsInChunkContent(item.content, requestedMetrics);
      if (hits.length > 0) {
        item.matchedMetrics = hits;
        if (item.contentType === "FINANCIAL_TABLE") {
          for (const h of hits) coveredMetrics.add(h);
        }
      }
    }

    // 1. Expand complementary sibling slices for the top-ranked FINANCIAL_TABLE seeds
    // whenever a seed table covers only a subset of requested metrics and a sibling
    // slice of the SAME table (documentPageId + table_id) supplies missing metrics.
    const seedTableCandidates = Array.from(resultMap.values())
      .filter((r) => r.contentType === "FINANCIAL_TABLE")
      .sort((a, b) => b.rrfScore - a.rrfScore)
      .slice(0, 3);

    const incompleteSeeds = seedTableCandidates.filter((seed) => {
      const seedHits = seed.matchedMetrics ?? [];
      return seedHits.length < requestedMetrics.length;
    });

    if (incompleteSeeds.length > 0) {
      const siblings = await fetchSiblings(
        incompleteSeeds.map((s) => s.id),
        filters
      );

      for (const sib of siblings) {
        if (resultMap.has(sib.id)) continue;
        if (!matchesQueryQualifiers(sib.content, yearHint, entityHint)) {
          continue;
        }

        const parentSeed = incompleteSeeds.find(
          (s) => s.documentId === sib.documentId && s.pageNumber === sib.pageNumber
        );
        if (!parentSeed) continue;

        const parentHits = parentSeed.matchedMetrics ?? [];
        const sibHits = matchMetricsInChunkContent(sib.content, requestedMetrics);
        const completesSeedWithNewMetric = sibHits.some(
          (m) => !parentHits.includes(m)
        );
        if (!completesSeedWithNewMetric) continue;

        for (const h of sibHits) coveredMetrics.add(h);

        resultMap.set(sib.id, {
          id: sib.id,
          content: sib.content,
          contentType: sib.contentType,
          headingContext: sib.headingContext,
          confidence: sib.confidence,
          extractionMethod: sib.extractionMethod,
          sourceCoordinates: sib.sourceCoordinates,
          metadata: sib.metadata,
          pageNumber: sib.pageNumber,
          documentId: sib.documentId,
          documentName: sib.documentName,
          documentPageId: sib.documentPageId,
          tableId: sib.tableId,
          tableType: sib.tableType ?? null,
          matchedMetrics: sibHits,
          expansionSource: "sibling_table",
          // Inherit parent table rank minus a tiny epsilon so complementary slices stay paired
          rrfScore: Math.max(parentSeed.rrfScore - 0.0002, 1 / (RRF_K + 2)),
        });
      }
    }

    // 2. Targeted per-metric keyword search ONLY for any metrics still uncovered
    // across retrieved FINANCIAL_TABLE candidates.
    const stillUncovered = requestedMetrics.filter(
      (m) => !coveredMetrics.has(m.id)
    );
    if (stillUncovered.length > 0) {
      const perMetricResults = await Promise.all(
        stillUncovered.map((metric) =>
          runKeywordSearch(metric.keywordQuery, 4, {
            ...filters,
            contentType: filters?.contentType ?? "FINANCIAL_TABLE",
          })
        )
      );

      perMetricResults.forEach((hits, mIdx) => {
        const targetMetric = stillUncovered[mIdx];
        hits.forEach((res, idx) => {
          if (!matchesQueryQualifiers(res.content, yearHint, entityHint)) {
            return;
          }
          const matched = matchMetricsInChunkContent(res.content, requestedMetrics);
          if (!matched.includes(targetMetric.id)) {
            return;
          }
          const existing = resultMap.get(res.id);
          const metricRankScore = 1 / (RRF_K + idx + 1) + 0.004;
          if (existing) {
            existing.rrfScore = Math.max(existing.rrfScore, metricRankScore);
            existing.matchedMetrics = Array.from(
              new Set([...(existing.matchedMetrics ?? []), ...matched])
            );
          } else {
            resultMap.set(res.id, {
              id: res.id,
              content: res.content,
              contentType: res.contentType,
              headingContext: res.headingContext,
              confidence: res.confidence,
              extractionMethod: res.extractionMethod,
              sourceCoordinates: res.sourceCoordinates,
              metadata: res.metadata,
              pageNumber: res.pageNumber,
              documentId: res.documentId,
              documentName: res.documentName,
              tableId: res.tableId ?? null,
              tableType: res.tableType ?? null,
              matchedMetrics: matched,
              expansionSource: "metric_keyword",
              rrfScore: metricRankScore,
              keywordRank: idx + 1,
            });
          }
        });
      });
    }

    // 3. Apply bounded metric-coverage boost for FINANCIAL_TABLE candidates so
    // complementary multi-metric tables rank above generic narrative snippets.
    for (const item of resultMap.values()) {
      const metricHits =
        item.matchedMetrics ?? matchMetricsInChunkContent(item.content, requestedMetrics);
      item.matchedMetrics = metricHits;
      if (item.contentType === "FINANCIAL_TABLE" && metricHits.length > 0) {
        item.rrfScore += 0.005 * metricHits.length;
      }
    }
  } else if (requestedMetrics.length === 1) {
    // Single-metric recovery: if vector+keyword candidates missed the requested metric inside a split table,
    // fetch via targeted keyword search without changing sibling expansion rules.
    const singleMetric = requestedMetrics[0];
    const alreadyCovered = Array.from(resultMap.values()).some(
      (item) =>
        item.contentType === "FINANCIAL_TABLE" &&
        matchMetricsInChunkContent(item.content, [singleMetric]).length > 0
    );
    if (!alreadyCovered) {
      const { yearHint, entityHint } = extractQueryPeriodAndEntityHints(query);
      const metricHits = await runKeywordSearch(singleMetric.keywordQuery, 4, {
        ...filters,
        contentType: filters?.contentType ?? "FINANCIAL_TABLE",
      });
      metricHits.forEach((res, idx) => {
        if (!matchesQueryQualifiers(res.content, yearHint, entityHint)) {
          return;
        }
        const matched = matchMetricsInChunkContent(res.content, [singleMetric]);
        if (matched.length === 0) {
          return;
        }
        const metricRankScore = 1 / (RRF_K + idx + 1) + 0.004;
        const existing = resultMap.get(res.id);
        if (existing) {
          existing.rrfScore = Math.max(existing.rrfScore, metricRankScore);
          existing.matchedMetrics = matched;
        } else {
          resultMap.set(res.id, {
            id: res.id,
            content: res.content,
            contentType: res.contentType,
            headingContext: res.headingContext,
            confidence: res.confidence,
              extractionMethod: res.extractionMethod,
              sourceCoordinates: res.sourceCoordinates,
              metadata: res.metadata,
            pageNumber: res.pageNumber,
            documentId: res.documentId,
            documentName: res.documentName,
            tableId: res.tableId ?? null,
            tableType: res.tableType ?? null,
            matchedMetrics: matched,
            expansionSource: "metric_keyword",
            rrfScore: metricRankScore,
            keywordRank: idx + 1,
          });
        }
      });
    }
  } else {
    // General table or non-financial table queries: expand remaining slices of the same page table_id.
    const isGeneralTableQuery =
      /\b(table|schedule|rows?|breakdown|inventory|summary|list|matrix|values)\b/i.test(
        query
      );
    const topTableSeeds = Array.from(resultMap.values())
      .filter((r) => r.contentType === "FINANCIAL_TABLE")
      .sort((a, b) => b.rrfScore - a.rrfScore)
      .slice(0, 3);
    const seedsToExpand = topTableSeeds.filter(
      (seed) => isNonFinancialTableCandidate(seed) || isGeneralTableQuery
    );
    if (seedsToExpand.length > 0) {
      const siblings = await fetchSiblings(
        seedsToExpand.map((s) => s.id),
        filters
      );
      for (const sib of siblings) {
        if (resultMap.has(sib.id)) continue;
        const parentSeed = seedsToExpand.find(
          (s) =>
            s.documentId === sib.documentId &&
            s.pageNumber === sib.pageNumber &&
            (!s.tableId || !sib.tableId || s.tableId === sib.tableId)
        );
        if (!parentSeed) continue;
        resultMap.set(sib.id, {
          id: sib.id,
          content: sib.content,
          contentType: sib.contentType,
          headingContext: sib.headingContext,
          confidence: sib.confidence,
          extractionMethod: sib.extractionMethod,
          sourceCoordinates: sib.sourceCoordinates,
          metadata: sib.metadata,
          pageNumber: sib.pageNumber,
          documentId: sib.documentId,
          documentName: sib.documentName,
          documentPageId: sib.documentPageId,
          tableId: sib.tableId,
          tableType: sib.tableType ?? null,
          expansionSource: "sibling_table",
          rrfScore: Math.max(parentSeed.rrfScore - 0.0002, 1 / (RRF_K + 2)),
        });
      }
    }
  }

  return Array.from(resultMap.values())
    .sort((a, b) => b.rrfScore - a.rrfScore)
    .slice(0, limit);
}
