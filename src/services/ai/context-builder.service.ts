import type { RerankedResult } from "../retrieval/reranking.service.js";

export interface ContextSource {
  sourceId: string;
  documentId: string;
  documentName: string;
  pageNumber: number;
  relevanceScore: number;
  contentType?: string;
  tableId?: string | null;
  tableType?: string | null;
  headingContext?: string | null;
  confidence?: number | null;
  extractionMethod?: string | null;
  sourceCoordinates?: Record<string, unknown> | null;
  metadata?: Record<string, unknown> | null;
  snippet?: string;
}

export interface BuiltContext {
  contextText: string;
  sources: ContextSource[];
  totalChunks: number;
}

const DEFAULT_MAX_CHUNKS = 5;
const MAX_CHUNKS = 20;

function detectTableCategory(chunk: RerankedResult): "financial" | "non_financial" | null {
  if ((chunk.contentType ?? "NARRATIVE") !== "FINANCIAL_TABLE") {
    return null;
  }
  if (chunk.tableType === "non_financial" || /^\[Table\s*\|/i.test(chunk.content.trim())) {
    return "non_financial";
  }
  return "financial";
}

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
    tableId: chunk.tableId ?? null,
    tableType: detectTableCategory(chunk),
    headingContext: chunk.headingContext ?? null,
    confidence: chunk.confidence ?? null,
    extractionMethod: chunk.extractionMethod ?? null,
    sourceCoordinates: chunk.sourceCoordinates ?? null,
    metadata: chunk.metadata ?? null,
    snippet: chunk.content.slice(0, 260).replace(/\s+/g, " ").trim(),
  }));

  const contextText = selectedChunks
    .map((chunk, index) => {
      const sourceId = `S${index + 1}`;
      const cType = chunk.contentType ?? "NARRATIVE";
      const tableCategory = detectTableCategory(chunk);
      const tableMeta =
        tableCategory === "non_financial"
          ? `\nTable Category: GENERAL_NON_FINANCIAL_TABLE (general tabular data; do not treat values as financial balances)`
          : tableCategory === "financial"
            ? `\nTable Category: FINANCIAL_TABLE`
            : "";
      const tableIdLine = chunk.tableId ? `\nTable ID: ${chunk.tableId}` : "";
      const heading = chunk.headingContext ? `\nSection/Reference: ${chunk.headingContext}` : "";
      const conf =
        chunk.confidence !== null && chunk.confidence !== undefined
          ? `\nExtraction Confidence: ${chunk.confidence}%`
          : "";
      const infographicMeta =
        cType === "INFOGRAPHIC" && chunk.metadata
          ? `\nInfographic KPI Metadata: ${JSON.stringify(chunk.metadata)}`
          : "";
      const coordinates = chunk.sourceCoordinates
        ? `\nSource Coordinates: ${JSON.stringify(chunk.sourceCoordinates)}`
        : "";
      const method = chunk.extractionMethod
        ? `\nExtraction Method: ${chunk.extractionMethod}`
        : "";

      return `
<source id="${sourceId}">
Document: ${chunk.documentName}
Page: ${chunk.pageNumber}
Content Type: ${cType}${tableMeta}${tableIdLine}${heading}${conf}${method}${coordinates}${infographicMeta}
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
