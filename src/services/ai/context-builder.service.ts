
import type { RerankedResult } from "../retrieval/reranking.service.js";

// Information about each source used to build the context.
export interface ContextSource {
  sourceId: string;
  documentId: string;
  documentName: string;
  pageNumber: number;
  relevanceScore: number;
}

// Final context returned by the context builder.
export interface BuiltContext {
  contextText: string;
  sources: ContextSource[];
  totalChunks: number;
}

const DEFAULT_MAX_CHUNKS = 5;
const MAX_CHUNKS = 20;

export function buildContext(
  chunks: RerankedResult[],
  maxChunks: number = DEFAULT_MAX_CHUNKS
): BuiltContext {
  // 1. Validate input
  if (!Number.isInteger(maxChunks) || maxChunks < 1 || maxChunks > MAX_CHUNKS) {
    throw new Error(`maxChunks must be between 1 and ${MAX_CHUNKS}`);
  }

  // 2. Handle empty results
  if (chunks.length === 0) {
    return {
      contextText: "",
      sources: [],
      totalChunks: 0,
    };
  }

  // 3. Select the highest-ranked chunks
  const selectedChunks = chunks
    .slice()
    .sort((a, b) => b.relevanceScore - a.relevanceScore)
    .slice(0, maxChunks);

  // 4. Build source information
  const sources: ContextSource[] = selectedChunks.map(
    (chunk, index) => ({
      sourceId: `S${index + 1}`,
      documentId: chunk.documentId,
      documentName: chunk.documentName,
      pageNumber: chunk.pageNumber,
      relevanceScore: chunk.relevanceScore,
    })
  );

  // 5. Build structured context text
  const contextText = selectedChunks
    .map((chunk, index) => {
      const sourceId = `S${index + 1}`;

      return `
<source id="${sourceId}">
Document: ${chunk.documentName}
Page: ${chunk.pageNumber}
Relevance Score: ${chunk.relevanceScore}

Content:
${chunk.content}
</source>
`;
    })
    .join("\n");

  // 6. Return the assembled context
  return {
    contextText,
    sources,
    totalChunks: selectedChunks.length,
  };
}
