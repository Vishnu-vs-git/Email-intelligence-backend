import {
  searchSimilarChunks,
  type RetrievalFilters,
} from "./vector-search.service.js";
import { searchKeywordChunks } from "./keyword-search.service.js";

const RRF_K = 60;

const QUANTITATIVE_QUERY_RE =
  /(\d|£|total|balance|net\s+expenditure|assets|liabilities|equity|provisions|receivable|payable|pension|note\s+\d|socte|socne|figure\s+\d|chart|table|how\s+much|compare)/i;

const CHART_QUERY_RE = /(figure\s+\d|chart|graph|trend|del|ame|legend|axis)/i;

export interface HybridSearchResult {
  id: string;
  content: string;
  contentType?: string;
  headingContext?: string | null;
  confidence?: number | null;
  pageNumber: number;
  documentId: string;
  documentName: string;
  rrfScore: number;
  vectorRank?: number;
  keywordRank?: number;
}

export async function hybridSearch(
  query: string,
  limit: number = 5,
  filters?: RetrievalFilters
): Promise<HybridSearchResult[]> {
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new Error("Limit must be an integer between 1 and 100");
  }

  const candidateLimit = Math.min(100, Math.max(limit * 2, limit));

  // Run vector and keyword searches in parallel.
  const [vectorResults, keywordResults] = await Promise.all([
    searchSimilarChunks(query, candidateLimit, filters),
    searchKeywordChunks(query, candidateLimit, filters),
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
      pageNumber: result.pageNumber,
      documentId: result.documentId,
      documentName: result.documentName,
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
        pageNumber: result.pageNumber,
        documentId: result.documentId,
        documentName: result.documentName,
        rrfScore: 1 / (RRF_K + rank) + computeContentBoost(result.contentType),
        keywordRank: rank,
      });
    }
  });

  return Array.from(resultMap.values())
    .sort((a, b) => b.rrfScore - a.rrfScore)
    .slice(0, limit);
}
