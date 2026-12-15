import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import test from "node:test";
import type { ContextSource } from "../../src/services/ai/context-builder.service.js";
import type { GeneratedAnswer } from "../../src/services/ai/answer-generation.service.js";
import { answerQuestion } from "../../src/services/ai/question-answering.service.js";
import { verifyAnswer } from "../../src/services/ai/answer-verification.service.js";
import prisma from "../../src/config/database.js";
import {
  PythonExtractionOutput,
  persistDocumentExtraction,
} from "../../src/repositories/document.repository.js";
import { storeEmbeddingsBatch } from "../../src/services/embedding/vector.service.js";
import { generateEmbedding, generateEmbeddingsBatch } from "../../src/services/embedding/embedding.service.js";
import { hybridSearch } from "../../src/services/retrieval/hybrid-search.service.js";
import { searchSimilarChunks } from "../../src/services/retrieval/vector-search.service.js";

const SOURCE_DOCUMENT_ID = "e87a3b7e-f97a-45d7-aba3-7d01acddd0c1";
const ATTACHMENT_ID = "dcd86e53-f825-45b5-8359-f5efcb0aec5d";
const DB_PREFIX = "financial_kpi_test_20261214_";
const DIMENSIONS = 768;

test("Financial.pdf infographic pipeline persists and retrieves through isolated PostgreSQL/pgvector", async (t) => {
  const databaseUrl = process.env.DATABASE_URL;
  assert.ok(databaseUrl, "DATABASE_URL must point at the isolated test database");
  const parsedUrl = new URL(databaseUrl);
  assert.ok(["localhost", "127.0.0.1", "::1"].includes(parsedUrl.hostname), "Refusing non-loopback PostgreSQL host");
  const databaseName = decodeURIComponent(parsedUrl.pathname.replace(/^\//, ""));
  assert.ok(databaseName.startsWith(DB_PREFIX), `Refusing database outside test prefix: ${databaseName}`);
  assert.equal(process.env.EMBEDDING_PROVIDER?.toLowerCase(), "ollama", "Test vectors use the isolated Ollama provider marker");

  const identity = await prisma.$queryRaw<Array<{ database: string; server: string; port: number; schema: string }>>`
    SELECT current_database() AS database,
           inet_server_addr()::text AS server,
           inet_server_port() AS port,
           current_schema() AS schema
  `;
  assert.equal(identity.length, 1);
  assert.equal(identity[0].database, databaseName);
  assert.ok(["127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(identity[0].server) || /^::1\/\d+$/.test(identity[0].server), `Database server address is outside loopback: ${identity[0].server}`);
  assert.equal(identity[0].port, 5432);
  assert.equal(identity[0].schema, "public");

  const extractionPath = process.env.INFOGRAPHIC_KPI_EXTRACTION_JSON;
  assert.ok(extractionPath, "Set INFOGRAPHIC_KPI_EXTRACTION_JSON to the verified extraction JSON");
  const extraction = JSON.parse(readFileSync(extractionPath, "utf8")) as PythonExtractionOutput;
  const infographicChunks = (extraction.chunks ?? []).filter((chunk) => chunk.content_type === "INFOGRAPHIC");
  assert.equal(infographicChunks.length, 54);
  assert.ok(infographicChunks.every((chunk) => chunk.metadata?.document_id === SOURCE_DOCUMENT_ID));
  assert.ok(infographicChunks.every((chunk) => chunk.metadata?.attachment_id === ATTACHMENT_ID));

  const pageNumbers = new Set(infographicChunks.map((chunk) => chunk.page_number));
  const pages = extraction.pages
    .filter((page) => pageNumbers.has(page.page_number))
    .map((page) => ({ ...page, tables: [], charts: [], images: [] }));
  const testDocumentId = randomUUID();
  const runId = randomUUID();
  const tenantId = `isolated-kpi-test-${runId}`;
  const ownerId = `isolated-kpi-owner-${runId}`;

  const createdDocument = await prisma.document.create({
    data: {
      id: testDocumentId,
      tenantId,
      ownerId,
      originalName: "Financial.pdf (isolated KPI integration)",
      storageUrl: `isolated-test://${runId}/Financial.pdf`,
      fileHash: runId.replaceAll("-", "").padEnd(64, "0"),
      status: "PENDING",
    },
  });
  assert.equal(createdDocument.id, testDocumentId);

  const persistenceResult = await persistDocumentExtraction(testDocumentId, {
    ...extraction,
    document_metadata: {
      ...extraction.document_metadata,
      total_pages: pages.length,
      processed_pages: pages.length,
      failed_pages: 0,
    },
    pages,
    chunks: infographicChunks,
    tables: [],
    charts: [],
    images: [],
  });
  assert.equal(persistenceResult.status, "COMPLETED");
  assert.equal(persistenceResult.upsertedChunks, 54);

  const persistedRows = await prisma.documentChunk.findMany({
    where: { documentPage: { documentId: testDocumentId }, contentType: "INFOGRAPHIC" },
    include: { documentPage: { select: { pageNumber: true } } },
    orderBy: [{ documentPage: { pageNumber: "asc" } }, { chunkIndex: "asc" }],
  });
  assert.equal(persistedRows.length, 54);
  for (const row of persistedRows) {
    const meta = row.metadata as Record<string, unknown>;
    assert.equal(meta.document_id, SOURCE_DOCUMENT_ID);
    assert.equal(meta.attachment_id, ATTACHMENT_ID);
    assert.ok(typeof meta.metric_label === "string");
    assert.ok(Object.hasOwn(meta, "value"));
    assert.ok(Object.hasOwn(meta, "unit"));
    assert.ok(Object.hasOwn(meta, "reporting_period"));
    assert.ok(row.sourceCoordinates);
    assert.ok(row.confidence !== null);
    assert.ok(row.extractionMethod);
  }

  const embeddingItems: Array<{ chunkId: string; embedding: number[] }> = [];
  for (let index = 0; index < persistedRows.length; index += 5) {
    const batch = persistedRows.slice(index, index + 5);
    const vectors = await generateEmbeddingsBatch(
      batch.map((row) => row.content),
      "RETRIEVAL_DOCUMENT",
      { provider: "ollama", batchSize: batch.length }
    );
    assert.equal(vectors.length, batch.length);
    for (let itemIndex = 0; itemIndex < batch.length; itemIndex++) {
      assert.equal(vectors[itemIndex].length, DIMENSIONS);
      embeddingItems.push({ chunkId: batch[itemIndex].id, embedding: vectors[itemIndex] });
    }
  }
  const vectorsWritten = await storeEmbeddingsBatch(
    embeddingItems,
    {
      provenance: { embeddingProvider: "ollama", embeddingModel: process.env.OLLAMA_EMBEDDING_MODEL || "nomic-embed-text" },
    }
  );
  assert.equal(vectorsWritten, 54);

  const vectorRows = await prisma.$queryRaw<Array<{ count: bigint }>>`
    SELECT COUNT(*)::bigint AS count
    FROM "DocumentChunk" dc
    JOIN "DocumentPage" dp ON dp.id = dc."documentPageId"
    WHERE dp."documentId" = ${testDocumentId}::uuid
      AND dc."contentType" = 'INFOGRAPHIC'
      AND dc."embedding" IS NOT NULL
      AND dc."embeddingStatus" = 'COMPLETED'
  `;
  assert.equal(Number(vectorRows[0].count), 54);

  const filters = { documentId: testDocumentId, contentType: "INFOGRAPHIC" };
  const vectorDeps = {
    embedQuery: async (query: string, taskType: "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY") =>
      generateEmbedding(query, taskType, { provider: "ollama" }),
  };
  const runVectorSearch = (query: string, limit: number, scopedFilters?: typeof filters) =>
    searchSimilarChunks(query, limit, scopedFilters, vectorDeps);
  const runHybridSearch = (query: string, limit: number, scopedFilters?: typeof filters) =>
    hybridSearch(query, limit, scopedFilters, { vectorSearch: runVectorSearch });

  const questions = [
    { question: "What was GDP growth in 2024–25?", label: "GDP growth", periods: ["2024-25"], values: ["1.3%"], pages: [7] },
    { question: "What was CPI inflation in 2024–25?", label: "CPI inflation", periods: ["2024-25"], values: ["2.4%"], pages: [7, 23] },
    { question: "What was Total Managed Expenditure?", label: "Total Managed Expenditure", periods: [null], values: ["£65bn"], pages: [7] },
    { question: "What was GDP per capita growth in 2024–25?", label: "GDP per capita growth", periods: ["2024-25"], values: ["0.4%"], pages: [18] },
    { question: "Compare GDP per capita growth in 2023–24 and 2024–25.", label: "GDP per capita growth", periods: ["2023-24", "2024-25"], values: ["-0.9%", "0.4%"], pages: [18] },
    { question: "Compare CPI inflation in 2023–24 and 2024–25.", label: "CPI inflation", periods: ["2023-24", "2024-25"], values: ["5.7%", "2.4%"], pages: [23] },
  ] as const;
  const results: Array<Record<string, unknown>> = [];

  for (const item of questions) {
    const expectedRows = item.periods.map((period, index) => {
      const row = persistedRows.find((candidate) => {
        const meta = candidate.metadata as Record<string, unknown>;
        return String(meta.metric_label).toLowerCase() === item.label.toLowerCase() &&
          meta.reporting_period === period && meta.value === item.values[index] &&
          item.pages.includes(candidate.documentPage.pageNumber);
      });
      assert.ok(row, `Persisted record exists for ${item.label}, ${period ?? "period not printed"}, ${item.values[index]}`);
      return row;
    });

    const vectorEvidence = await runVectorSearch(item.question, 30, filters);
    for (const row of expectedRows) {
      assert.ok(vectorEvidence.some((hit) => hit.id === row.id), `pgvector search returns ${item.label} ${String((row.metadata as Record<string, unknown>).reporting_period)}`);
    }
    assert.ok(vectorEvidence.every((hit) => hit.metadata && hit.sourceCoordinates && hit.extractionMethod));

    const hybridEvidence = await runHybridSearch(item.question, 30, filters);
    for (const row of expectedRows) {
      const hit = hybridEvidence.find((candidate) => candidate.id === row.id);
      assert.ok(hit, `Hybrid search returns expected record ${row.id}`);
      assert.equal(hit.metadata?.metric_label, (row.metadata as Record<string, unknown>).metric_label);
      assert.equal(hit.metadata?.value, (row.metadata as Record<string, unknown>).value);
      assert.equal(hit.metadata?.unit, (row.metadata as Record<string, unknown>).unit);
      assert.equal(hit.metadata?.reporting_period, (row.metadata as Record<string, unknown>).reporting_period);
      assert.deepEqual(hit.sourceCoordinates, row.sourceCoordinates);
      assert.equal(hit.extractionMethod, row.extractionMethod);
      assert.equal(hit.confidence, row.confidence);
    }

    const result = await answerQuestion(item.question, {
      filters,
      maxContextChunks: 20,
      provider: "ollama",
      rerankProvider: "fallback",
      verificationProvider: "ollama",
      deps: {
        verifyDocumentAccess: async () => undefined,
        hybridSearch: runHybridSearch,
        generateOllamaAnswer: async (_question, context) => {
          const cited = expectedRows.map((expected) => {
            const expectedMeta = expected.metadata as Record<string, unknown>;
            const source = context.sources.find((candidate) =>
              candidate.metadata?.metric_label === expectedMeta.metric_label &&
              candidate.metadata?.value === expectedMeta.value &&
              candidate.metadata?.unit === expectedMeta.unit &&
              candidate.metadata?.reporting_period === expectedMeta.reporting_period &&
              item.pages.includes(candidate.pageNumber)
            );
            assert.ok(source, `Context contains ${String(expectedMeta.metric_label)} ${String(expectedMeta.reporting_period)}`);
            return source;
          }) as ContextSource[];
          const answer = cited.map((source) => {
            const meta = source.metadata!;
            const period = meta.reporting_period ? ` (${meta.reporting_period})` : "";
            return `${meta.metric_label}: ${meta.value}${period} [${source.sourceId}]`;
          }).join("; ");
          return { answer, sources: cited } satisfies GeneratedAnswer;
        },
        verifyAnswer: async (question, generatedAnswer, context, verifyOptions) =>
          verifyAnswer(question, generatedAnswer, context, {
            provider: "ollama",
            signal: verifyOptions?.signal,
            ollamaVerifyFn: async () => ({
              isSupported: true,
              explanation: "Assertion-backed isolated verifier matched the cited PostgreSQL KPI row and period.",
            }),
          }),
      },
    });
    for (const value of item.values) assert.ok(result.answer.includes(value));
    for (const period of item.periods) if (period) assert.ok(result.answer.includes(period));
    assert.equal(result.isCitationValid, true);
    assert.equal(result.isVerified, true, result.verificationErrors.join("; "));
    assert.equal(result.insufficientEvidence, false);
    assert.ok(result.sources.every((source) => source.metadata && source.sourceCoordinates && source.extractionMethod && source.confidence !== null));
    assert.ok(result.sources.every((source) => item.pages.includes(source.pageNumber)));
    for (const expected of expectedRows) {
      const expectedMeta = expected.metadata as Record<string, unknown>;
      const source = result.sources.find((candidate) =>
        candidate.metadata?.metric_label === expectedMeta.metric_label &&
        candidate.metadata?.value === expectedMeta.value &&
        candidate.metadata?.unit === expectedMeta.unit &&
        candidate.metadata?.reporting_period === expectedMeta.reporting_period &&
        item.pages.includes(candidate.pageNumber)
      );
      assert.ok(source, `Answer context source retains ${String(expectedMeta.metric_label)} ${String(expectedMeta.reporting_period)}`);
      const sourceRow = persistedRows.find((candidate) => {
        const meta = candidate.metadata as Record<string, unknown>;
        return candidate.documentPage.pageNumber === source.pageNumber &&
          meta.metric_label === expectedMeta.metric_label &&
          meta.value === expectedMeta.value &&
          meta.unit === expectedMeta.unit &&
          meta.reporting_period === expectedMeta.reporting_period;
      });
      assert.ok(sourceRow);
      assert.deepEqual(source.sourceCoordinates, sourceRow.sourceCoordinates);
      assert.equal(source.confidence, sourceRow.confidence);
      assert.equal(source.extractionMethod, sourceRow.extractionMethod);
    }
    results.push({ question: item.question, answer: result.answer, pages: result.sources.map((source) => source.pageNumber), citationsValid: result.isCitationValid, verified: result.isVerified });
  }

  const capitalRecords = persistedRows.filter((row) => {
    const meta = row.metadata as Record<string, unknown>;
    return meta.value === "15.9%" && String(meta.metric_label).includes("capital ratio");
  });
  assert.equal(capitalRecords.length, 2);
  assert.deepEqual(capitalRecords.map((row) => (row.metadata as Record<string, unknown>).reporting_period).sort(), ["2023", "2024"]);
  assert.notDeepEqual(capitalRecords[0].sourceCoordinates, capitalRecords[1].sourceCoordinates);

  t.diagnostic(JSON.stringify({
    database: identity[0],
    testDocumentId,
    sourceDocumentId: SOURCE_DOCUMENT_ID,
    attachmentId: ATTACHMENT_ID,
    recordsPersisted: persistedRows.length,
    embeddingsPersisted: vectorsWritten,
    embeddingProvider: "ollama",
    embeddingModel: process.env.OLLAMA_EMBEDDING_MODEL || "nomic-embed-text",
    answerGeneration: "assertion-backed integration adapter; live Ollama answer generation checked separately",
    capitalRatio15_9: capitalRecords.map((row) => ({ period: (row.metadata as Record<string, unknown>).reporting_period, bbox: row.sourceCoordinates })),
    questions: results,
  }));

  // All database writes above are confined to the explicitly named test database and
  // the uniquely created test document. Keep that database intact for review.
  await t.after(async () => prisma.$disconnect());
});
