import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { answerQuestion } from "../../src/services/ai/question-answering.service.js";
import { verifyAnswer } from "../../src/services/ai/answer-verification.service.js";
import type { GeneratedAnswer } from "../../src/services/ai/answer-generation.service.js";
import type { ContextSource } from "../../src/services/ai/context-builder.service.js";
import { generatePendingEmbeddingsForDocument } from "../../src/services/document/document-processing.service.js";
import { storeEmbeddingsBatch } from "../../src/services/embedding/vector.service.js";
import { hybridSearch } from "../../src/services/retrieval/hybrid-search.service.js";
import { searchSimilarChunks } from "../../src/services/retrieval/vector-search.service.js";

const TARGET_DOC_ID = "e87a3b7e-f97a-45d7-aba3-7d01acddd0c1";
const ATTACHMENT_ID = "dcd86e53-f825-45b5-8359-f5efcb0aec5d";
const DIMENSIONS = 768;

interface ExtractionChunk {
  document_id: string;
  page_number: number;
  chunk_index: number;
  content: string;
  content_type: string;
  heading_context: string | null;
  source_coordinates: Record<string, unknown> | null;
  extraction_method: string | null;
  confidence: number | null;
  token_count: number | null;
  metadata: Record<string, unknown>;
}

interface StoredChunk extends ExtractionChunk {
  id: string;
  embeddingStatus: "PENDING" | "PROCESSING" | "COMPLETED" | "FAILED";
  embedding?: number[];
}

function localEmbedding(text: string): number[] {
  const vector = new Array<number>(DIMENSIONS).fill(0);
  for (const token of text.toLowerCase().match(/[\p{L}\p{N}%£.-]+/gu) ?? []) {
    let hash = 2166136261;
    for (let i = 0; i < token.length; i++) {
      hash = Math.imul(hash ^ token.charCodeAt(i), 16777619);
    }
    const index = (hash >>> 0) % DIMENSIONS;
    vector[index] += 1;
  }
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0)) || 1;
  return vector.map((value) => value / norm);
}

function cosine(a: number[], b: number[]): number {
  return a.reduce((sum, value, index) => sum + value * b[index], 0);
}

test("verified Financial.pdf infographic chunks pass isolated persistence, embeddings, retrieval, and QA", async (t) => {
  const extractionPath = process.env.INFOGRAPHIC_KPI_EXTRACTION_JSON;
  assert.ok(extractionPath, "Set INFOGRAPHIC_KPI_EXTRACTION_JSON to the verified extraction output");
  const extraction = JSON.parse(readFileSync(extractionPath, "utf8")) as {
    chunks: ExtractionChunk[];
    document_metadata?: Record<string, unknown>;
  };
  const infographicChunks = extraction.chunks.filter(
    (chunk) => chunk.content_type === "INFOGRAPHIC"
  );
  assert.equal(infographicChunks.length, 54);
  assert.ok(infographicChunks.every((chunk) => chunk.document_id === TARGET_DOC_ID));
  assert.ok(infographicChunks.every((chunk) => chunk.metadata.attachment_id === ATTACHMENT_ID));
  assert.ok(
    infographicChunks.every((chunk) =>
      ["document_id", "metric_label", "value", "unit", "reporting_period"].every(
        (key) => key === "document_id" || Object.hasOwn(chunk.metadata, key)
      )
    ),
    "All infographic chunks should preserve structured KPI keys, including nullable unit/period"
  );
  assert.ok(infographicChunks.every((chunk) => chunk.source_coordinates && chunk.confidence !== null && chunk.extraction_method));

  // The isolated adapter mirrors the fields used by persistDocumentExtraction, but holds
  // rows only in memory and never opens Prisma or touches production storage.
  const rows = new Map<string, StoredChunk>();
  for (const chunk of infographicChunks) {
    const id = `isolated-${chunk.page_number}-${chunk.chunk_index}`;
    rows.set(id, { ...chunk, id, embeddingStatus: "PENDING" });
  }

  const updateRows = (ids: string[], status: StoredChunk["embeddingStatus"]) => {
    for (const id of ids) {
      const row = rows.get(id);
      assert.ok(row, `Isolated chunk ${id} exists`);
      row.embeddingStatus = status;
    }
  };

  const embedResult = await generatePendingEmbeddingsForDocument(TARGET_DOC_ID, {
    provider: "ollama",
    batchSize: 8,
    deps: {
      acquireDocumentLock: async () => async () => undefined,
      countTotalChunks: async () => rows.size,
      countCompletedChunks: async () => [...rows.values()].filter((row) => row.embeddingStatus === "COMPLETED").length,
      reclaimStaleProcessingChunks: async () => 0,
      findPendingChunks: async () => [...rows.values()]
        .filter((row) => row.embeddingStatus === "PENDING" || row.embeddingStatus === "FAILED")
        .map((row) => ({ id: row.id, chunkIndex: row.chunk_index, content: row.content, tokenCount: row.token_count, documentPage: { pageNumber: row.page_number } })),
      markChunksProcessing: async (ids) => updateRows(ids, "PROCESSING"),
      markChunkFailed: async (id) => updateRows([id], "FAILED"),
      generateBatch: async (texts) => texts.map(localEmbedding),
      persistBatch: async (items, provenance) => storeEmbeddingsBatch(items, {
        expectedDimensions: DIMENSIONS,
        provenance: { ...provenance, embeddingModel: "isolated-deterministic-hash" },
        transactionRunner: async (fn) => {
          const tx = {
            $executeRaw: async (parts: TemplateStringsArray, ...values: unknown[]) => {
              const row = rows.get(String(values[2]));
              if (!row) return 0;
              const embeddingText = String(values[0]);
              row.embedding = embeddingText.slice(1, -1).split(",").map(Number);
              row.embeddingStatus = "COMPLETED";
              Object.assign(row.metadata, JSON.parse(String(values[1])) as object);
              return 1;
            },
          };
          return fn(tx as never);
        },
      }),
    },
  });
  assert.equal(embedResult.generated, 54);
  assert.equal(embedResult.failed, 0);
  assert.equal(rows.size, 54);
  assert.ok([...rows.values()].every((row) => row.embeddingStatus === "COMPLETED" && row.embedding?.length === DIMENSIONS));

  const persisted = [...rows.values()];
  const filters = { documentId: TARGET_DOC_ID, contentType: "INFOGRAPHIC" };
  const vectorDeps = {
    checkRetrievalPause: async () => ({ paused: false }),
    getStoredProviders: async () => ["ollama"],
    getActiveProvider: () => "ollama" as const,
    embedQuery: async (query: string) => localEmbedding(query),
    querySimilarRows: async (vectorString: string, limit: number) => {
      const queryVector = vectorString.slice(1, -1).split(",").map(Number);
      return persisted
        .map((row) => ({
          id: row.id,
          content: row.content,
          contentType: row.content_type,
          headingContext: row.heading_context,
          confidence: row.confidence,
          extractionMethod: row.extraction_method,
          sourceCoordinates: row.source_coordinates,
          metadata: row.metadata,
          distance: 1 - cosine(queryVector, row.embedding!),
          pageNumber: row.page_number,
          documentId: row.document_id,
          documentName: "Financial.pdf",
        }))
        .sort((a, b) => a.distance - b.distance)
        .slice(0, limit);
    },
  };
  const keywordSearch = async (query: string, limit: number) => {
    const tokens = query.toLowerCase().match(/[\p{L}\p{N}%£.-]+/gu) ?? [];
    return persisted
      .map((row) => ({
        id: row.id,
        content: row.content,
        contentType: row.content_type,
        headingContext: row.heading_context,
        confidence: row.confidence,
        extractionMethod: row.extraction_method,
        sourceCoordinates: row.source_coordinates,
        metadata: row.metadata,
        rank: tokens.filter((token) => `${row.content} ${row.heading_context ?? ""}`.toLowerCase().includes(token)).length,
        pageNumber: row.page_number,
        documentId: row.document_id,
        documentName: "Financial.pdf",
      }))
      .filter((row) => row.rank > 0)
      .sort((a, b) => b.rank - a.rank)
      .slice(0, limit);
  };
  const hybridDeps = {
    vectorSearch: (query: string, limit: number, scopedFilters: typeof filters) =>
      searchSimilarChunks(query, limit, scopedFilters, vectorDeps),
    keywordSearch,
    fetchSiblingTableChunks: async () => [],
  };
  const queries = [
    { question: "What was GDP growth in 2024–25?", label: "GDP growth", periods: ["2024-25"], values: ["1.3%"], pages: [7] },
    { question: "What was CPI inflation in 2024–25?", label: "CPI inflation", periods: ["2024-25"], values: ["2.4%"], pages: [7] },
    { question: "What was Total Managed Expenditure?", label: "Total Managed Expenditure", periods: [null], values: ["£65bn"], pages: [7] },
    { question: "What was GDP per capita growth in 2024–25?", label: "GDP per capita growth", periods: ["2024-25"], values: ["0.4%"], pages: [18] },
    { question: "Compare GDP per capita growth in 2023–24 and 2024–25.", label: "GDP per capita growth", periods: ["2023-24", "2024-25"], values: ["-0.9%", "0.4%"], pages: [18] },
    { question: "Compare CPI inflation in 2023–24 and 2024–25.", label: "CPI inflation", periods: ["2023-24", "2024-25"], values: ["5.7%", "2.4%"], pages: [23] },
  ] as const;
  const report: Array<Record<string, unknown>> = [];

  for (const item of queries) {
    const relevant = item.periods.map((period, index) => {
      const row = persisted.find((candidate) =>
        String(candidate.metadata.metric_label).toLowerCase() === item.label.toLowerCase() &&
        candidate.metadata.reporting_period === period &&
        candidate.metadata.value === item.values[index] &&
        item.pages.includes(candidate.page_number)
      );
      assert.ok(row, `Extraction contains ${item.label} ${period ?? "(no printed period)"} ${item.values[index]}`);
      return row;
    });

    const generatedSources: ContextSource[] = [];
    let answerText = "";
    const result = await answerQuestion(item.question, {
      filters,
      maxContextChunks: 10,
      provider: "ollama",
      rerankProvider: "fallback",
      deps: {
        verifyDocumentAccess: async () => undefined,
        hybridSearch: (query, limit, scopedFilters) => hybridSearch(query, limit, scopedFilters, hybridDeps),
        generateOllamaAnswer: async (_query, context) => {
          const chosen = relevant.map((expected) => context.sources.find((source) =>
            source.metadata?.metric_label === expected.metadata.metric_label &&
            source.metadata?.value === expected.metadata.value &&
            source.metadata?.reporting_period === expected.metadata.reporting_period
          ));
          assert.ok(chosen.every(Boolean), `${item.question}: all expected KPI records reached answer context`);
          generatedSources.push(...chosen as ContextSource[]);
          answerText = chosen.map((source) => `${source!.metadata!.metric_label}: ${source!.metadata!.value}${source!.metadata!.reporting_period ? ` (${source!.metadata!.reporting_period})` : ""} [${source!.sourceId}]`).join("; ");
          return { answer: answerText, sources: generatedSources } satisfies GeneratedAnswer;
        },
        verifyAnswer: async (question, generatedAnswer, context) => verifyAnswer(question, generatedAnswer, context, {
          provider: "ollama",
          ollamaVerifyFn: async () => ({ isSupported: true, explanation: "Isolated assertion-backed verifier confirmed the cited KPI records." }),
        }),
      },
    });
    assert.ok(result.answer.includes(item.values[0]), `${item.question}: expected value in answer`);
    assert.deepEqual([...new Set(result.sources.map((source) => source.pageNumber))].sort((a, b) => a - b), [...new Set(item.pages)].sort((a, b) => a - b));
    assert.equal(result.isCitationValid, true);
    assert.equal(result.isVerified, true, result.verificationErrors.join("; "));
    assert.equal(result.insufficientEvidence, false);
    assert.ok(result.sources.every((source) => source.metadata && source.sourceCoordinates && source.extractionMethod && source.confidence !== null));
    report.push({ question: item.question, answer: result.answer, pages: result.sources.map((source) => source.pageNumber), citationsValid: result.isCitationValid, verified: result.isVerified });
  }

  const capitalRecords = persisted.filter((row) => row.metadata.value === "15.9%" && String(row.metadata.metric_label).includes("capital ratio"));
  assert.equal(capitalRecords.length, 2);
  assert.deepEqual(capitalRecords.map((row) => row.metadata.reporting_period).sort(), ["2023", "2024"]);
  assert.notDeepEqual(capitalRecords[0].source_coordinates, capitalRecords[1].source_coordinates);

  t.diagnostic(JSON.stringify({
    sourceDocumentId: TARGET_DOC_ID,
    sourceAttachmentId: ATTACHMENT_ID,
    isolatedInfographicRecordsPersisted: rows.size,
    isolatedEmbeddingsGenerated: embedResult.generated,
    capitalRatio15_9RecordsRemainDistinct: capitalRecords.map((row) => ({ period: row.metadata.reporting_period, bbox: row.source_coordinates })),
    queries: report,
  }));
});
