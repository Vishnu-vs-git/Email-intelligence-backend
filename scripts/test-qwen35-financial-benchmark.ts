import "dotenv/config";
import os from "node:os";
import { performance } from "node:perf_hooks";
import prisma from "../src/config/database.js";
import { hybridSearch } from "../src/services/retrieval/hybrid-search.service.js";
import { fallbackRerankChunks } from "../src/services/retrieval/fallback-reranking.service.js";
import { buildContext } from "../src/services/ai/context-builder.service.js";
import { OllamaAnswerValidationError } from "../src/services/ai/ollama-answer-generation.test-service.js";
import {
  DEFAULT_QWEN35_MODEL,
  generateAnswerWithQwen35,
  type Qwen35AnswerGenerationResult,
} from "../src/services/ai/ollama-qwen35-answer-generation.test-service.js";
import { evaluateAndVerifyCalculations } from "../src/services/ai/financial-calculator.service.js";
import {
  analyzeNumericalGrounding,
  validateCitations,
} from "../src/services/ai/answer-verification.service.js";

const DOCUMENT_ID = "f292a509-2189-4166-8320-660ba9e46a6d";
const OLLAMA_BASE_URL = (
  process.env.OLLAMA_BASE_URL ||
  process.env.OLLAMA_URL ||
  "http://localhost:11434"
).replace(/\/+$/, "");
const QWEN35_MODEL = process.env.OLLAMA_QWEN35_MODEL || DEFAULT_QWEN35_MODEL;

// Baseline measurements from the standalone qwen2.5:3b evaluation run on the same hardware and queries.
const QWEN25_BASELINE: Record<
  string,
  {
    wallGenerationMs: number;
    promptTokens: number;
    completionTokens: number;
    groundedPass: boolean;
    notes: string;
  }
> = {
  Q1: {
    wallGenerationMs: 397672.46,
    promptTokens: 8521,
    completionTokens: 60,
    groundedPass: true,
    notes: "Accurate (£28,873m, [S1])",
  },
  Q2: {
    wallGenerationMs: 255411.56,
    promptTokens: 6874,
    completionTokens: 63,
    groundedPass: true,
    notes: "Accurate (£(181,784)m, [S2])",
  },
  Q3: {
    wallGenerationMs: 202093.72,
    promptTokens: 5604,
    completionTokens: 68,
    groundedPass: true,
    notes: "Accurate (£(163,470)m, [S1])",
  },
  Q4: {
    wallGenerationMs: 396200.36,
    promptTokens: 7305,
    completionTokens: 466,
    groundedPass: false,
    notes:
      "Failed (hallucinated Total liabilities £163,470m, dropped parentheses, omitted S2, 3 calc errors)",
  },
};

const QUESTIONS = [
  {
    id: "Q1",
    question:
      "What were the total assets of the Departmental Group as at 31 March 2025?",
    expectedFacts: ["£28,873m total assets"],
  },
  {
    id: "Q2",
    question:
      "What were the total current liabilities of the Departmental Group as at 31 March 2025?",
    expectedFacts: ["£(181,784)m total current liabilities"],
  },
  {
    id: "Q3",
    question:
      "What was the total taxpayers' equity of the Departmental Group as at 31 March 2025?",
    expectedFacts: ["£(163,470)m total taxpayers' equity"],
  },
  {
    id: "Q4",
    question:
      "What were the total assets, total liabilities and total taxpayers' equity of the Departmental Group as at 31 March 2025?",
    expectedFacts: [
      "£28,873m total assets",
      "£(181,784)m total current liabilities + £(10,559)m total non-current liabilities -> derived £(192,343)m total liabilities",
      "£(163,470)m total taxpayers' equity",
    ],
  },
] as const;

interface CpuSnapshot {
  idle: number;
  total: number;
}

function captureCpuSnapshot(): CpuSnapshot {
  const cpus = os.cpus();
  let idle = 0;
  let total = 0;
  for (const cpu of cpus) {
    idle += cpu.times.idle;
    total +=
      cpu.times.user +
      cpu.times.nice +
      cpu.times.sys +
      cpu.times.idle +
      cpu.times.irq;
  }
  return { idle, total };
}

function computeCpuUtilizationPct(
  before: CpuSnapshot,
  after: CpuSnapshot
): number | null {
  const totalDelta = after.total - before.total;
  const idleDelta = after.idle - before.idle;
  if (totalDelta <= 0) {
    return null;
  }
  return Math.round(((totalDelta - idleDelta) / totalDelta) * 10000) / 100;
}

function getRamSnapshotMb() {
  const totalMb = Math.round((os.totalmem() / (1024 * 1024)) * 10) / 10;
  const freeMb = Math.round((os.freemem() / (1024 * 1024)) * 10) / 10;
  const usedMb = Math.round((totalMb - freeMb) * 10) / 10;
  const processRssMb =
    Math.round((process.memoryUsage().rss / (1024 * 1024)) * 10) / 10;
  return { totalMb, freeMb, usedMb, processRssMb };
}

interface OllamaPsModel {
  name?: string;
  model?: string;
  size?: number;
  size_vram?: number;
  expires_at?: string;
}

async function fetchOllamaPs(): Promise<OllamaPsModel[]> {
  try {
    const res = await fetch(`${OLLAMA_BASE_URL}/api/ps`);
    if (!res.ok) return [];
    const data = (await res.json()) as { models?: OllamaPsModel[] };
    return Array.isArray(data.models) ? data.models : [];
  } catch {
    return [];
  }
}

function summarizePsModels(models: OllamaPsModel[]) {
  return models.map((m) => ({
    name: m.name ?? m.model ?? "unknown",
    sizeMb:
      typeof m.size === "number"
        ? Math.round((m.size / (1024 * 1024)) * 10) / 10
        : null,
    sizeVramMb:
      typeof m.size_vram === "number"
        ? Math.round((m.size_vram / (1024 * 1024)) * 10) / 10
        : null,
    expiresAt: m.expires_at ?? null,
  }));
}

async function main() {
  const scriptStart = performance.now();
  const initialPs = summarizePsModels(await fetchOllamaPs());
  const initialRam = getRamSnapshotMb();

  console.log("=== Standalone Qwen 3.5 4B Financial.pdf Benchmark ===");
  console.log("Document ID:", DOCUMENT_ID);
  console.log("Ollama URL:", OLLAMA_BASE_URL);
  console.log("Model:", QWEN35_MODEL);
  console.log("Think mode:", process.env.OLLAMA_QWEN35_THINK === "true");
  console.log("Initial RAM:", initialRam);
  console.log("Initial Ollama /api/ps:", initialPs);
  console.log("");

  const reports: Array<Record<string, unknown>> = [];
  const comparisons: Array<Record<string, unknown>> = [];

  for (const item of QUESTIONS) {
    console.log(`\n------------------------------------------------------------`);
    console.log(`${item.id}: ${item.question}`);

    const retrievalStart = performance.now();
    const hybridResults = await hybridSearch(item.question, 10, {
      documentId: DOCUMENT_ID,
    });
    const rerankedResults = fallbackRerankChunks(hybridResults);
    const context = buildContext(rerankedResults, 5);
    const retrievalDurationMs =
      Math.round((performance.now() - retrievalStart) * 100) / 100;

    const orderedTopChunks = rerankedResults
      .slice()
      .sort((a, b) => b.relevanceScore - a.relevanceScore)
      .slice(0, context.sources.length);

    const retrievedSourceDetails = context.sources.map((src, idx) => ({
      sourceId: src.sourceId,
      chunkId: orderedTopChunks[idx]?.id ?? null,
      pageNumber: src.pageNumber,
      contentType: src.contentType ?? null,
      headingContext: src.headingContext ?? null,
      relevanceScore: src.relevanceScore,
    }));

    const ramBefore = getRamSnapshotMb();
    const cpuBefore = captureCpuSnapshot();
    const genStart = performance.now();

    let result: Qwen35AnswerGenerationResult | null = null;
    let errorRecord: Record<string, unknown> | null = null;

    try {
      result = await generateAnswerWithQwen35({
        question: item.question,
        context,
        model: QWEN35_MODEL,
        baseUrl: OLLAMA_BASE_URL,
      });
    } catch (err) {
      if (err instanceof OllamaAnswerValidationError) {
        errorRecord = {
          type: err.name,
          message: err.message,
          validationErrors: err.validationErrors,
          rawContent: err.rawContent,
          telemetry: err.telemetry,
        };
      } else {
        errorRecord = {
          type: err instanceof Error ? err.name : "Error",
          message: err instanceof Error ? err.message : String(err),
        };
      }
    }

    const wallGenerationMs =
      Math.round((performance.now() - genStart) * 100) / 100;
    const cpuAfter = captureCpuSnapshot();
    const ramAfter = getRamSnapshotMb();
    const cpuPct = computeCpuUtilizationPct(cpuBefore, cpuAfter);
    const psAfter = summarizePsModels(await fetchOllamaPs());

    let deterministicVerification: Record<string, unknown> | null = null;
    let passedDeterministicChecks = false;

    if (result) {
      const citationValid = validateCitations(result, context);
      const calcOutcome = evaluateAndVerifyCalculations(
        result.calculations ?? [],
        context.contextText
      );
      const grounding = analyzeNumericalGrounding(
        result.answer,
        context.contextText,
        calcOutcome.verified
      );
      passedDeterministicChecks =
        citationValid &&
        calcOutcome.errors.length === 0 &&
        (result.calculationParseErrors?.length ?? 0) === 0 &&
        grounding.ungroundedFigures.length === 0;

      deterministicVerification = {
        passedDeterministicChecks,
        citationValid,
        calculationParseErrors: result.calculationParseErrors ?? [],
        verifiedCalculations: calcOutcome.verified.map((c) => ({
          label: c.label,
          operation: c.operation,
          formattedResult: c.formattedResult,
          sourceIds: c.sourceIds,
          operands: c.operands.map((o) => ({
            sourceId: o.sourceId,
            rowLabel: o.rowLabel,
            columnLabel: o.columnLabel,
            rawSourceValue: o.rawSourceValue,
          })),
        })),
        calculationVerificationErrors: calcOutcome.errors,
        numericalGrounding: grounding,
      };
    }

    const entry = {
      id: item.id,
      question: item.question,
      expectedFacts: item.expectedFacts,
      retrievalDurationMs,
      contextChars: context.contextText.length,
      retrievedSources: retrievedSourceDetails,
      retrievedSourceIds: context.sources.map((s) => s.sourceId),
      retrievedPageNumbers: Array.from(
        new Set(context.sources.map((s) => s.pageNumber))
      ),
      model: result?.model ?? QWEN35_MODEL,
      thinkEnabled: result?.thinkEnabled ?? null,
      thinkingChars: result?.thinkingChars ?? null,
      generatedAnswer: result?.answer ?? null,
      citations: result?.citations ?? [],
      insufficientEvidence: result?.insufficientEvidence ?? null,
      proposedCalculations: result?.calculations ?? [],
      parsingOrValidationErrors: errorRecord
        ? errorRecord
        : result?.validationErrors ?? [],
      deterministicVerification,
      telemetry: result?.telemetry ?? null,
      wallGenerationMs,
      cpuUtilizationPct: cpuPct,
      ramBefore,
      ramAfter,
      ollamaPsAfter: psAfter,
    };

    const baseline = QWEN25_BASELINE[item.id];
    comparisons.push({
      id: item.id,
      qwen25WallMs: baseline.wallGenerationMs,
      qwen35WallMs: wallGenerationMs,
      latencyRatio:
        Math.round((wallGenerationMs / baseline.wallGenerationMs) * 100) / 100,
      qwen25PromptTokens: baseline.promptTokens,
      qwen35PromptTokens: result?.telemetry.promptTokens ?? null,
      qwen25CompletionTokens: baseline.completionTokens,
      qwen35CompletionTokens: result?.telemetry.completionTokens ?? null,
      qwen25GroundedPass: baseline.groundedPass,
      qwen35DeterministicPass: passedDeterministicChecks,
      qwen25Notes: baseline.notes,
    });

    reports.push(entry);
    console.log(JSON.stringify(entry, null, 2));
  }

  const totalExecutionMs =
    Math.round((performance.now() - scriptStart) * 100) / 100;
  const finalPs = summarizePsModels(await fetchOllamaPs());

  console.log("\n=== Qwen 3.5 4B vs Qwen 2.5 3B Comparison Summary ===");
  console.log(
    JSON.stringify(
      {
        totalExecutionMs,
        qwen25TotalExecutionMs: 1256486.25,
        questionCount: QUESTIONS.length,
        succeeded: reports.filter((r) => r.generatedAnswer !== null).length,
        comparisons,
        finalRam: getRamSnapshotMb(),
        finalOllamaPs: finalPs,
      },
      null,
      2
    )
  );
}

main()
  .catch((err) => {
    console.error("Qwen 3.5 benchmark failed:", err);
    process.exit(1);
  })
  .finally(async () => {
    await prisma.$disconnect();
  });
