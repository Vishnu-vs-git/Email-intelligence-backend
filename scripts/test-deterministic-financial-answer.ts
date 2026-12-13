import "dotenv/config";
import { performance } from "node:perf_hooks";
import prisma from "../src/config/database.js";
import { hybridSearch } from "../src/services/retrieval/hybrid-search.service.js";
import { fallbackRerankChunks } from "../src/services/retrieval/fallback-reranking.service.js";
import { buildContext } from "../src/services/ai/context-builder.service.js";
import { generateDeterministicFinancialAnswer } from "../src/services/ai/deterministic-financial-answer.test-service.js";

const DOCUMENT_ID = "f292a509-2189-4166-8320-660ba9e46a6d";

const TEST_CASES = [
  {
    id: "Q1",
    question:
      "What were the total assets of the Departmental Group as at 31 March 2025?",
  },
  {
    id: "Q2",
    question:
      "What were the total current liabilities of the Departmental Group as at 31 March 2025?",
  },
  {
    id: "Q3",
    question:
      "What was the total taxpayers' equity of the Departmental Group as at 31 March 2025?",
  },
  {
    id: "Q4",
    question:
      "What were the total assets, total liabilities and total taxpayers' equity of the Departmental Group as at 31 March 2025?",
  },
  {
    id: "U1_UNSUPPORTED",
    question:
      "What is the accounting policy for derecognition of financial assets?",
  },
] as const;

async function main() {
  const totalStart = performance.now();
  const doc = await prisma.document.findUnique({
    where: { id: DOCUMENT_ID },
    select: { id: true, originalName: true },
  });

  if (!doc) {
    throw new Error(`Document ${DOCUMENT_ID} not found`);
  }

  console.log("=== Standalone Deterministic Financial Answer Test ===");
  console.log("Document:", doc);

  const summaryRows: Array<Record<string, unknown>> = [];

  for (const tc of TEST_CASES) {
    const qStart = performance.now();
    const retrievalStart = performance.now();
    const hybridResults = await hybridSearch(tc.question, 10, {
      documentId: DOCUMENT_ID,
    });
    const reranked = fallbackRerankChunks(hybridResults);
    const context = buildContext(reranked, 5);
    const retrievalMs =
      Math.round((performance.now() - retrievalStart) * 100) / 100;

    const orderedTopChunks = reranked
      .slice()
      .sort((a, b) => b.relevanceScore - a.relevanceScore)
      .slice(0, context.sources.length);

    const chunkMetadata = context.sources.map((src, idx) => ({
      sourceId: src.sourceId,
      chunkId: orderedTopChunks[idx]?.id ?? "",
      tableId: orderedTopChunks[idx]?.tableId ?? null,
      pageNumber: src.pageNumber,
      documentId: src.documentId,
      documentName: src.documentName,
    }));

    const result = await generateDeterministicFinancialAnswer({
      question: tc.question,
      context,
      chunkMetadata,
      documentMetadata: {
        documentId: doc.id,
        documentName: doc.originalName,
      },
    });

    const totalResponseMs =
      Math.round((performance.now() - qStart) * 100) / 100;

    console.log(`\n--- ${tc.id} ---`);
    console.log(
      JSON.stringify(
        {
          id: tc.id,
          question: tc.question,
          supported: result.supported,
          isVerified: result.isVerified,
          isCitationValid: result.isCitationValid,
          insufficientEvidence: result.insufficientEvidence,
          answer: result.answer,
          citations: result.citations,
          pageReferences: result.pageReferences,
          directFigures: result.directFigures.map((f) => ({
            metricLabel: f.metricLabel,
            formattedValue: f.formattedValue,
            sourceId: f.sourceId,
            pageNumber: f.pageNumber,
            chunkId: f.chunkId,
            tableId: f.tableId,
            rowLabel: f.rowLabel,
            columnLabel: f.columnLabel,
            reportingPeriod: f.reportingPeriod,
            entity: f.entity,
            currency: f.currency,
            unit: f.unit,
          })),
          derivedFigures: result.derivedFigures.map((f) => ({
            metricLabel: f.metricLabel,
            formattedValue: f.formattedValue,
            sourceId: f.sourceId,
            pageNumber: f.pageNumber,
            chunkId: f.chunkId,
            tableId: f.tableId,
            rowLabel: f.rowLabel,
            columnLabel: f.columnLabel,
            reportingPeriod: f.reportingPeriod,
            entity: f.entity,
            currency: f.currency,
            unit: f.unit,
          })),
          verifiedCalculations: result.verifiedCalculations.map((c) => ({
            label: c.label,
            operation: c.operation,
            formattedResult: c.formattedResult,
            sourceIds: c.sourceIds,
            entity: c.entity,
            period: c.period,
          })),
          numericalGrounding: result.numericalGrounding,
          validationErrors: result.validationErrors,
          performance: {
            retrievalMs,
            evidenceExtractionMs: result.timings.evidenceExtractionMs,
            calculationMs: result.timings.calculationMs,
            verificationMs: result.timings.verificationMs,
            deterministicServiceMs: result.timings.totalServiceMs,
            totalResponseMs,
          },
        },
        null,
        2
      )
    );

    summaryRows.push({
      id: tc.id,
      supported: result.supported,
      isVerified: result.isVerified,
      retrievalMs,
      deterministicServiceMs: result.timings.totalServiceMs,
      totalResponseMs,
    });
  }

  console.log("\n=== Benchmark Summary ===");
  console.log(
    JSON.stringify(
      {
        totalScriptMs:
          Math.round((performance.now() - totalStart) * 100) / 100,
        cases: summaryRows,
      },
      null,
      2
    )
  );
}

main()
  .catch((err) => {
    console.error("Deterministic financial answer test failed:", err);
    process.exit(1);
  })
  .finally(async () => {
    await prisma.$disconnect();
  });
