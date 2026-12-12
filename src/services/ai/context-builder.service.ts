import type { RerankedResult } from "../retrieval/reranking.service.js";

export interface ContextSource {
  sourceId: string;
  documentId: string;
  documentName: string;
  pageNumber: number;
  relevanceScore: number;
  contentType?: string;
  headingContext?: string | null;
  confidence?: number | null;
  snippet?: string;
}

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
  if (!Number.isInteger(maxChunks) || maxChunks < 1 || maxChunks > MAX_CHUNKS) {
    throw new Error(`maxChunks must be between 1 and ${MAX_CHUNKS}`);
  }

  if (chunks.length === 0) {
    return {
      contextText: "",
      sources: [],
      totalChunks: 0,
    };
  }

  const selectedChunks = chunks
    .slice()
    .sort((a, b) => b.relevanceScore - a.relevanceScore)
    .slice(0, maxChunks);

  const sources: ContextSource[] = selectedChunks.map((chunk, index) => ({
    sourceId: `S${index + 1}`,
    documentId: chunk.documentId,
    documentName: chunk.documentName,
    pageNumber: chunk.pageNumber,
    relevanceScore: chunk.relevanceScore,
    contentType: chunk.contentType ?? "NARRATIVE",
    headingContext: chunk.headingContext ?? null,
    confidence: chunk.confidence ?? null,
    snippet: chunk.content.slice(0, 260).replace(/\s+/g, " ").trim(),
  }));

  const contextText = selectedChunks
    .map((chunk, index) => {
      const sourceId = `S${index + 1}`;
      const cType = chunk.contentType ?? "NARRATIVE";
      const heading = chunk.headingContext ? `\nSection/Reference: ${chunk.headingContext}` : "";
      const conf =
        chunk.confidence !== null && chunk.confidence !== undefined
          ? `\nExtraction Confidence: ${chunk.confidence}%`
          : "";

      return `
<source id="${sourceId}">
Document: ${chunk.documentName}
Page: ${chunk.pageNumber}
Content Type: ${cType}${heading}${conf}
Relevance Score: ${chunk.relevanceScore}

Content:
${chunk.content}
</source>
`;
    })
    .join("\n");

  return {
    contextText,
    sources,
    totalChunks: selectedChunks.length,
  };
}
