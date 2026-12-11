
import { searchSimilarChunks } from "./vector-search.service.js";
import { searchKeywordChunks } from "./keyword-search.service.js";

const RRF_K = 60;

export interface HybridSearchResult {
  id: string;
  content: string;
  pageNumber: number;
  documentId: string;
  documentName: string;
  rrfScore: number;
  vectorRank?: number;
  keywordRank?: number;
}

export async function hybridSearch(
  query: string,
  limit: number = 5
): Promise<HybridSearchResult[]> {
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new Error("Limit must be an integer between 1 and 100");
  }

  // Run vector and keyword searches in parallel.
  const [vectorResults, keywordResults] = await Promise.all([
    searchSimilarChunks(query, limit),
    searchKeywordChunks(query, limit),
  ]);

  const resultMap = new Map<string, HybridSearchResult>();

  // Add vector search results.
  vectorResults.forEach((result, index) => {
    const rank = index + 1;

    resultMap.set(result.id, {
      id: result.id,
      content: result.content,
      pageNumber: result.pageNumber,
      documentId: result.documentId,
      documentName: result.documentName,
      rrfScore: 1 / (RRF_K + rank),
      vectorRank: rank,
    });
  });

  // Add keyword search results and combine scores.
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
        pageNumber: result.pageNumber,
        documentId: result.documentId,
        documentName: result.documentName,
        rrfScore: 1 / (RRF_K + rank),
        keywordRank: rank,
      });
    }
  });

  // Sort by combined RRF score.
  return Array.from(resultMap.values())
    .sort((a, b) => b.rrfScore - a.rrfScore)
    .slice(0, limit);
}
