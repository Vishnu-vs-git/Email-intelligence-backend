import assert from "node:assert/strict";
import test from "node:test";
import prisma from "../../src/config/database.js";
import { answerQuestion } from "../../src/services/ai/question-answering.service.js";
import { generateAnswerWithLocalQwen35 } from "../../src/services/ai/ollama-qwen35-answer-generation.test-service.js";
import { verifyAnswer } from "../../src/services/ai/answer-verification.service.js";
import type { ContextSource } from "../../src/services/ai/context-builder.service.js";

const TEST_DOCUMENT_ID = "02e2bf2d-f23c-4bab-a6f2-59d4603d6121";
const TEST_DATABASE_PREFIX = "financial_kpi_test_20261214_";

const acceptanceCases = [
  { question: "What was GDP growth in 2024–25?", label: "GDP growth", pairs: [{ period: "2024-25", value: "1.3%" }], pages: [7] },
  { question: "What was CPI inflation in 2024–25?", label: "CPI inflation", pairs: [{ period: "2024-25", value: "2.4%" }], pages: [7, 23] },
  { question: "What was Total Managed Expenditure?", label: "Total Managed Expenditure", pairs: [{ period: null, value: "£65bn" }], pages: [7] },
  { question: "What was GDP per capita growth in 2024–25?", label: "GDP per capita growth", pairs: [{ period: "2024-25", value: "0.4%" }], pages: [18] },
  { question: "Compare GDP per capita growth in 2023–24 and 2024–25.", label: "GDP per capita growth", pairs: [{ period: "2023-24", value: "-0.9%" }, { period: "2024-25", value: "0.4%" }], pages: [18] },
  { question: "Compare CPI inflation in 2023–24 and 2024–25.", label: "CPI inflation", pairs: [{ period: "2023-24", value: "5.7%" }, { period: "2024-25", value: "2.4%" }], pages: [23] },
] as const;

function normalizePeriod(value: string): string {
  return value.toLowerCase().replace(/[–—/]/g, "-").replace(/\s+/g, "");
}

test("live Qwen answers infographic KPI questions from isolated PostgreSQL evidence", async (t) => {
  const databaseUrl = process.env.DATABASE_URL;
  assert.ok(databaseUrl, "DATABASE_URL is required");
  const parsedUrl = new URL(databaseUrl);
  const databaseName = decodeURIComponent(parsedUrl.pathname.replace(/^\//, ""));
  assert.ok(["localhost", "127.0.0.1", "::1"].includes(parsedUrl.hostname));
  assert.ok(databaseName.startsWith(TEST_DATABASE_PREFIX));
  assert.equal(process.env.EMBEDDING_PROVIDER?.toLowerCase(), "ollama");

  const identity = await prisma.$queryRaw<Array<{ database: string; server: string; port: number }>>`
    SELECT current_database() AS database, inet_server_addr()::text AS server, inet_server_port() AS port
  `;
  assert.equal(identity[0].database, databaseName);
  assert.ok(identity[0].server === "::1/128" || identity[0].server === "127.0.0.1");
  assert.equal(identity[0].port, 5432);

  const document = await prisma.document.findUnique({
    where: { id: TEST_DOCUMENT_ID },
    select: { id: true, originalName: true },
  });
  assert.ok(document, "Expected isolated test document to exist");

  const capturedContexts: Array<{ question: string; kpis: unknown[]; contextText: string }> = [];
  const results: Array<Record<string, unknown>> = [];
  const failures: string[] = [];

  for (const item of acceptanceCases) {
    try {
      const result = await answerQuestion(item.question, {
        filters: { documentId: TEST_DOCUMENT_ID, contentType: "INFOGRAPHIC" },
        maxContextChunks: 5,
        provider: "ollama",
        rerankProvider: "fallback",
        verificationProvider: "ollama",
        deps: {
          generateOllamaAnswer: async (question, context, options) => {
            capturedContexts.push({
              question,
              kpis: context.sources
                .filter((source) => source.contentType === "INFOGRAPHIC")
                .map((source) => ({
                  sourceId: source.sourceId,
                  physicalPage: source.pageNumber,
                  metricLabel: source.metadata?.metric_label,
                  value: source.metadata?.value,
                  unit: source.metadata?.unit,
                  reportingPeriod: source.metadata?.reporting_period,
                  bbox: source.sourceCoordinates,
                  confidence: source.confidence,
                  extractionMethod: source.extractionMethod,
                })),
              contextText: context.contextText,
            });
            return generateAnswerWithLocalQwen35(question, context, options);
          },
          verifyAnswer: (question, generated, context, options) =>
            verifyAnswer(question, generated, context, {
              provider: "ollama",
              signal: options?.signal,
            }),
        },
      });

      const answerLower = result.answer.toLowerCase();
      for (const pair of item.pairs) {
        if (!result.answer.includes(pair.value)) {
          failures.push(`${item.question}: expected value ${pair.value}; answer was ${result.answer}`);
        }
        if (pair.period && !answerLower.includes(normalizePeriod(pair.period))) {
          // Keep normalization tolerant of dash glyphs while still requiring the year pair.
          const hasPeriod = result.answer
            .toLowerCase()
            .replace(/[–—/]/g, "-")
            .replace(/\s+/g, "")
            .includes(normalizePeriod(pair.period));
          if (!hasPeriod) failures.push(`${item.question}: omitted period ${pair.period}; answer was ${result.answer}`);
        }
      }

      const inlineCitationIds = new Set(
        [...result.answer.matchAll(/\[(S\d+)\]/g)].map((match) => match[1])
      );
      const citedSources = result.sources.filter((source) =>
        inlineCitationIds.has(source.sourceId)
      );
      const citedPages = [...new Set(citedSources.map((source) => source.pageNumber))];
      if (!citedPages.every((page) => item.pages.includes(page))) {
        failures.push(`${item.question}: unexpected cited pages ${citedPages.join(",")}`);
      }
      if (!item.pages.some((page) => citedPages.includes(page))) {
        failures.push(`${item.question}: no valid physical page cited`);
      }
      for (const pair of item.pairs) {
        const matchingSource = citedSources.find((source: ContextSource) =>
          source.metadata?.metric_label?.toString().toLowerCase() === item.label.toLowerCase() &&
          source.metadata?.value === pair.value &&
          source.metadata?.reporting_period === pair.period &&
          item.pages.includes(source.pageNumber)
        );
        if (!matchingSource) failures.push(`${item.question}: cited source metadata did not contain ${pair.value} / ${pair.period ?? "no printed period"}`);
      }
      if (!result.isCitationValid) failures.push(`${item.question}: invalid citations`);
      if (!result.isVerified) failures.push(`${item.question}: verification failed (${result.verificationErrors.join("; ")})`);
      if (result.insufficientEvidence) failures.push(`${item.question}: answer marked insufficient evidence`);
      if (result.numericalGrounding.ungroundedFigures.length > 0) failures.push(`${item.question}: ungrounded values ${result.numericalGrounding.ungroundedFigures.join(", ")}`);

      results.push({
        question: item.question,
        answer: result.answer,
        pages: citedSources.map((source) => source.pageNumber),
        citationsValid: result.isCitationValid,
        verified: result.isVerified,
        verificationErrors: result.verificationErrors,
      });
    } catch (error) {
      failures.push(`${item.question}: ${error instanceof Error ? error.message : String(error)}`);
      results.push({ question: item.question, error: error instanceof Error ? error.message : String(error) });
    }
  }

  t.diagnostic(JSON.stringify({
    database: identity[0],
    documentId: document.id,
    model: process.env.OLLAMA_QWEN35_MODEL || "qwen3.5:4b",
    contextsPassedToQwen: capturedContexts.map(({ question, kpis }) => ({ question, kpis })),
    firstContextTextPassedToQwen: capturedContexts[0]?.contextText,
    results,
    failures,
  }));
  await t.after(async () => prisma.$disconnect());
  assert.deepEqual(failures, [], failures.join("\n"));
});
