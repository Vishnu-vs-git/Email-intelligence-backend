
import type { HybridSearchResult } from "./hybrid-search.service.js";
import type { RerankedResult } from "./reranking.service.js";

export function fallbackRerankChunks(
  chunks: HybridSearchResult[]
): RerankedResult[] {
  return chunks
    .map((chunk) => ({
      ...chunk,
      relevanceScore: Math.min(
        100,
        Math.round(chunk.rrfScore * 10000)
      ),
    }))
    .sort((a, b) => b.rrfScore - a.rrfScore);
}
