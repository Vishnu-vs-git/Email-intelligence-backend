
import {
  DEFAULT_GENERATION_MODEL,
  generateContentWithRetry,
} from "../../config/gemini.js";
import type { HybridSearchResult } from "./hybrid-search.service.js";

const GENERATION_MODEL =
  process.env.GEMINI_RERANK_MODEL || DEFAULT_GENERATION_MODEL;

const MAX_SCORE = 100;

interface GeminiRerankingResult {
  index: number;
  score: number;
}

interface GeminiRerankingResponse {
  results: GeminiRerankingResult[];
}

export interface RerankedResult extends HybridSearchResult {
  relevanceScore: number;
}

export async function rerankChunks(
  query: string,
  chunks: HybridSearchResult[]
): Promise<RerankedResult[]> {
  // 1. Validate input.
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (chunks.length === 0) {
    return [];
  }

  // 2. Prepare prompt.
  const prompt = `
You are a document retrieval relevance evaluator.

Evaluate how relevant each document chunk is to the user's question.

User question:
${query}

Document chunks:
${JSON.stringify(
  chunks.map((chunk, index) => ({
    index,
    content: chunk.content,
  }))
)}

Return ONLY valid JSON in this format:
{
  "results": [
    {
      "index": 0,
      "score": 95
    }
  ]
}

Scoring rules:
- 90-100: Directly answers the question.
- 70-89: Highly relevant.
- 40-69: Partially relevant.
- 1-39: Slightly relevant.
- 0: Not relevant.

Include every input chunk exactly once.
Do not invent information.
`;

  // 3. Request relevance scores from Gemini with retry handling.
  const response = await generateContentWithRetry({
    model: GENERATION_MODEL,
    contents: prompt,
    responseMimeType: "application/json",
    label: "Gemini reranking",
  });

  // 4. Extract Gemini response.
  const responseText = response.text?.trim();

  if (!responseText) {
    throw new Error("Gemini returned an empty response");
  }

  // 5. Parse JSON response.
  let parsedResponse: GeminiRerankingResponse;

  try {
    parsedResponse = JSON.parse(responseText);
  } catch {
    throw new Error("Gemini returned invalid JSON");
  }

  // 6. Validate response structure.
  if (
    !parsedResponse ||
    !Array.isArray(parsedResponse.results) ||
    parsedResponse.results.length !== chunks.length
  ) {
    throw new Error("Invalid Gemini reranking response");
  }

  // 7. Validate individual indexes and scores.
  const seenIndexes = new Set<number>();

  for (const result of parsedResponse.results) {
    if (
      !Number.isInteger(result.index) ||
      result.index < 0 ||
      result.index >= chunks.length
    ) {
      throw new Error("Invalid chunk index returned by Gemini");
    }

    if (seenIndexes.has(result.index)) {
      throw new Error("Duplicate chunk index returned by Gemini");
    }

    if (
      typeof result.score !== "number" ||
      !Number.isFinite(result.score) ||
      result.score < 0 ||
      result.score > MAX_SCORE
    ) {
      throw new Error("Invalid relevance score returned by Gemini");
    }

    seenIndexes.add(result.index);
  }

  // 8. Attach relevance scores to original chunks.
  const rerankedResults: RerankedResult[] =
    parsedResponse.results.map((result) => ({
      ...chunks[result.index],
      relevanceScore: result.score,
    }));

  // 9. Sort chunks by relevance score (highest first).
  rerankedResults.sort(
    (a, b) => b.relevanceScore - a.relevanceScore
  );

  return rerankedResults;
}
