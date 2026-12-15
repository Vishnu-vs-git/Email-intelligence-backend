import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_QWEN35_MODEL,
  generateAnswerWithLocalQwen35,
  generateAnswerWithQwen35,
  verifyEvidenceWithQwen35,
} from "../../src/services/ai/ollama-qwen35-answer-generation.test-service.js";
import { OllamaAnswerValidationError } from "../../src/services/ai/ollama-answer-generation.test-service.js";
import {
  buildOllamaAnswerPrompt,
  parseAndValidateOllamaAnswerOutput,
} from "../../src/services/ai/ollama-answer-generation.test-service.js";
import { answerQuestion, resolveAnswerProvider } from "../../src/services/ai/question-answering.service.js";
import {
  resolveVerificationProvider,
  verifyAnswer,
} from "../../src/services/ai/answer-verification.service.js";
import geminiProxy from "../../src/config/gemini.js";
import { ApiError } from "../../src/utils/api-error.js";
import type { BuiltContext } from "../../src/services/ai/context-builder.service.js";

function makeSampleContext(): BuiltContext {
  const content = `Table: Consolidated Statement of Financial Position (p144)
Row 10 | Total assets | 2025 Department Departmental Group: 28,873
Row 25 | Total current liabilities | 2025 Department Departmental Group: (181,784)
Row 28 | Total non-current liabilities | 2025 Department Departmental Group: (10,559)
Row 33 | Total taxpayers' equity | 2025 Department Departmental Group: (163,470)`;

  return {
    contextText: `
<source id="S1">
Document: Financial.pdf
Page: 144
Content Type: FINANCIAL_TABLE
Relevance Score: 100

Content:
${content}
</source>
`,
    sources: [
      {
        sourceId: "S1",
        documentId: "f292a509-2189-4166-8320-660ba9e46a6d",
        documentName: "Financial.pdf",
        pageNumber: 144,
        relevanceScore: 100,
        contentType: "FINANCIAL_TABLE",
        headingContext: "Consolidated Statement of Financial Position",
        confidence: 92,
        snippet: content.slice(0, 120),
      },
    ],
    totalChunks: 1,
  };
}

function makeKpiContext(
  records: Array<{
    label: string;
    value: string;
    unit: string | null;
    period: string | null;
    page: number;
  }>
): BuiltContext {
  const sources = records.map((record, index) => ({
    sourceId: `S${index + 1}`,
    documentId: "isolated-test-document",
    documentName: "Financial.pdf",
    pageNumber: record.page,
    relevanceScore: 100 - index,
    contentType: "INFOGRAPHIC",
    confidence: 95,
    extractionMethod: "tesseract_psm3",
    sourceCoordinates: { bbox: [1, 2, 3, 4] },
    metadata: {
      document_id: "source-document-id",
      metric_label: record.label,
      value: record.value,
      unit: record.unit,
      reporting_period: record.period,
    },
    snippet: `${record.label}: ${record.value}`,
  }));
  const contextText = records.map((record, index) => `
<source id="S${index + 1}">
Document: Financial.pdf
Page: ${record.page}
Content Type: INFOGRAPHIC
Extraction Confidence: 95%
Extraction Method: tesseract_psm3
Source Coordinates: {"bbox":[1,2,3,4]}
Infographic KPI Metadata: ${JSON.stringify(sources[index].metadata)}

Content:
[Infographic KPI] Metric: ${record.label}; Value: ${record.value}; Unit: ${record.unit ?? "not printed"}${record.period ? `; Reporting period: ${record.period}` : ""}
</source>`).join("\n");
  return { contextText, sources, totalChunks: sources.length };
}

function parseKpiAnswer(
  answer: string,
  context: BuiltContext,
  question: string,
  citations = context.sources.map((source) => source.sourceId)
) {
  return parseAndValidateOllamaAnswerOutput(JSON.stringify({
    answer,
    citations,
    insufficientEvidence: false,
    calculations: [],
  }), context, question);
}

test("infographic prompt exposes structured KPI records and requires requested periods", () => {
  const context = makeKpiContext([
    { label: "GDP growth", value: "1.3%", unit: "percent", period: "2024-25", page: 7 },
  ]);
  const prompt = buildOllamaAnswerPrompt("What was GDP growth in 2024–25?", context);
  assert.match(prompt.system, /explicitly repeat that period/i);
  assert.match(prompt.system, /value-period pair/i);
  assert.match(prompt.user, /INFOGRAPHIC KPI EVIDENCE INDEX/);
  assert.match(prompt.user, /"reporting_period":"2024-25"/);
  assert.match(prompt.user, /"physical_page":7/);
});

test("infographic answer validation rejects an omitted requested period", () => {
  const context = makeKpiContext([
    { label: "GDP growth", value: "1.3%", unit: "percent", period: "2024-25", page: 7 },
  ]);
  const parsed = parseKpiAnswer(
    "GDP growth was 1.3% [S1].",
    context,
    "What was GDP growth in 2024–25?"
  );
  assert.ok(parsed.validationErrors.some((error) => /omitted.*2024-25/i.test(error)));
});

test("answer sources contain only valid source IDs cited inline", () => {
  const context = makeKpiContext([
    { label: "GDP growth", value: "1.3%", unit: "percent", period: "2024-25", page: 7 },
    { label: "GDP per capita growth", value: "0.4%", unit: "percent", period: "2024-25", page: 18 },
  ]);
  const parsed = parseAndValidateOllamaAnswerOutput(JSON.stringify({
    answer: "GDP growth was 1.3% in 2024-25 [S1].",
    citations: ["S1", "S2"],
    insufficientEvidence: false,
    calculations: [],
  }), context, "What was GDP growth in 2024-25?");
  assert.deepEqual(parsed.validationErrors, []);
  assert.deepEqual(parsed.citations, ["S1"]);
  assert.deepEqual(parsed.citedSources.map((source) => source.pageNumber), [7]);
});

test("infographic answer validation preserves comparison value-period pairs", () => {
  const context = makeKpiContext([
    { label: "GDP per capita growth", value: "-0.9%", unit: "percent", period: "2023-24", page: 18 },
    { label: "GDP per capita growth", value: "0.4%", unit: "percent", period: "2024-25", page: 18 },
  ]);
  const question = "Compare GDP per capita growth in 2023–24 and 2024–25.";
  const parsed = parseKpiAnswer(
    "GDP per capita growth was -0.9% in 2023-24 [S1] and 0.4% in 2024-25 [S2].",
    context,
    question
  );
  assert.deepEqual(parsed.validationErrors, []);

  const swapped = parseKpiAnswer(
    "GDP per capita growth was 0.4% in 2023-24 [S1] and -0.9% in 2024-25 [S2].",
    context,
    question
  );
  assert.ok(swapped.validationErrors.some((error) => /different period's value/i.test(error)));
});

test("infographic answer validation allows null periods but rejects invented periods", () => {
  const context = makeKpiContext([
    { label: "Total Managed Expenditure", value: "£65bn", unit: "GBP billion", period: null, page: 7 },
  ]);
  const question = "What was Total Managed Expenditure?";
  const accurate = parseKpiAnswer("Total Managed Expenditure was £65bn [S1].", context, question);
  assert.deepEqual(accurate.validationErrors, []);

  const invented = parseKpiAnswer(
    "Total Managed Expenditure was £65bn in 2024-25 [S1].",
    context,
    question
  );
  assert.ok(invented.validationErrors.some((error) => /no printed period/i.test(error)));
});

test("generateAnswerWithQwen35 targets qwen3.5:4b, disables think by default, and parses valid output", async () => {
  const context = makeSampleContext();
  let capturedBody: Record<string, unknown> | null = null;

  const mockFetch: typeof fetch = async (_url, init) => {
    capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
    return new Response(
      JSON.stringify({
        model: "qwen3.5:4b",
        done: true,
        done_reason: "stop",
        total_duration: 3_100_000_000,
        load_duration: 100_000_000,
        prompt_eval_duration: 1_500_000_000,
        eval_duration: 1_500_000_000,
        prompt_eval_count: 420,
        eval_count: 85,
        message: {
          role: "assistant",
          content: JSON.stringify({
            answer:
              "Total current liabilities of the Departmental Group as at 31 March 2025 were £(181,784)m [S1].",
            citations: ["S1"],
            insufficientEvidence: false,
            calculations: [],
          }),
        },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };

  const result = await generateAnswerWithQwen35({
    question: "What were the total current liabilities?",
    context,
    fetchFn: mockFetch,
  });

  assert.equal(DEFAULT_QWEN35_MODEL, "qwen3.5:4b");
  assert.equal(capturedBody?.["model"], "qwen3.5:4b");
  assert.equal(capturedBody?.["think"], false);
  assert.equal(capturedBody?.["stream"], false);
  assert.equal(result.model, "qwen3.5:4b");
  assert.equal(result.thinkEnabled, false);
  assert.equal(result.thinkingChars, 0);
  assert.deepEqual(result.citations, ["S1"]);
  assert.equal(result.telemetry.promptTokens, 420);
  assert.equal(result.telemetry.completionTokens, 85);
});

test("generateAnswerWithQwen35 flags when thinking exhausts num_predict and leaves content empty", async () => {
  const context = makeSampleContext();
  const mockFetch: typeof fetch = async () =>
    new Response(
      JSON.stringify({
        model: "qwen3.5:4b",
        done: true,
        done_reason: "length",
        message: {
          role: "assistant",
          thinking: "Analyzing financial rows carefully...",
          content: "",
        },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );

  await assert.rejects(
    () =>
      generateAnswerWithQwen35({
        question: "What were total assets?",
        context,
        think: true,
        fetchFn: mockFetch,
      }),
    (err: unknown) => {
      assert.ok(err instanceof OllamaAnswerValidationError);
      assert.match(err.message, /empty message\.content/i);
      return true;
    }
  );
});

test("generateAnswerWithQwen35 rejects invented source IDs", async () => {
  const context = makeSampleContext();
  const mockFetch: typeof fetch = async () =>
    new Response(
      JSON.stringify({
        model: "qwen3.5:4b",
        message: {
          role: "assistant",
          content: JSON.stringify({
            answer: "Total assets were £28,873m [S3].",
            citations: ["S3"],
            insufficientEvidence: false,
            calculations: [],
          }),
        },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );

  await assert.rejects(
    () =>
      generateAnswerWithQwen35({
        question: "What were total assets?",
        context,
        fetchFn: mockFetch,
      }),
    (err: unknown) => {
      assert.ok(err instanceof OllamaAnswerValidationError);
      assert.match(err.message, /unknown/i);
      return true;
    }
  );
});

test("generateAnswerWithQwen35 handles connection errors and timeouts cleanly", async () => {
  const context = makeSampleContext();

  await assert.rejects(
    () =>
      generateAnswerWithQwen35({
        question: "What were total assets?",
        context,
        fetchFn: async () => {
          throw new TypeError("fetch failed: ECONNREFUSED");
        },
      }),
    /Failed to connect to Ollama/
  );

  await assert.rejects(
    () =>
      generateAnswerWithQwen35({
        question: "What were total assets?",
        context,
        timeoutMs: 25,
        fetchFn: async (_url, init) =>
          new Promise((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => {
              const abortErr = new Error("Aborted");
              abortErr.name = "AbortError";
              reject(abortErr);
            });
          }),
      }),
    /timed out after 25ms/
  );
});

test("generateAnswerWithQwen35 short-circuits empty context without calling Ollama", async () => {
  let called = false;
  const result = await generateAnswerWithQwen35({
    question: "What were total assets?",
    context: { contextText: "", sources: [], totalChunks: 0 },
    fetchFn: async () => {
      called = true;
      throw new Error("Should not call Ollama");
    },
  });

  assert.equal(called, false);
  assert.equal(result.insufficientEvidence, true);
  assert.deepEqual(result.citations, []);
});

test("resolveAnswerProvider defaults to ollama and supports switching to gemini", () => {
  const prev = process.env.ANSWER_PROVIDER;
  try {
    delete process.env.ANSWER_PROVIDER;
    assert.equal(resolveAnswerProvider(), "ollama");
    process.env.ANSWER_PROVIDER = "gemini";
    assert.equal(resolveAnswerProvider(), "gemini");
    process.env.ANSWER_PROVIDER = "ollama";
    assert.equal(resolveAnswerProvider(), "ollama");
    assert.equal(resolveAnswerProvider("gemini"), "gemini");
    process.env.ANSWER_PROVIDER = "invalid_provider";
    assert.throws(() => resolveAnswerProvider(), /Unsupported ANSWER_PROVIDER/);
  } finally {
    if (prev === undefined) delete process.env.ANSWER_PROVIDER;
    else process.env.ANSWER_PROVIDER = prev;
  }
});

test("generateAnswerWithLocalQwen35 sets think=false, stream=false, never exposes thinking, and routes invalid citations through verifyAnswer", async () => {
  const context = makeSampleContext();
  let capturedBody: Record<string, unknown> | null = null;

  const mockFetchInvalidCite: typeof fetch = async (_url, init) => {
    capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
    return new Response(
      JSON.stringify({
        model: "qwen3.5:4b",
        message: {
          role: "assistant",
          thinking: "INTERNAL HIDDEN CHAIN OF THOUGHT",
          content: JSON.stringify({
            answer: "Total assets were £28,873m [S99].",
            citations: ["S99"],
            insufficientEvidence: false,
            calculations: [],
          }),
        },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };

  process.env.GEMINI_API_KEY ||= "mock-unit-key";
  const geminiModels = geminiProxy.models as unknown as {
    generateContent: (...args: unknown[]) => Promise<{ text: string }>;
  };
  const origGen = geminiModels.generateContent;
  geminiModels.generateContent = async () => {
    const err = new Error("quota exceeded") as Error & { status?: number };
    err.status = 429;
    throw err;
  };

  const prevAnsProv = process.env.ANSWER_PROVIDER;
  process.env.ANSWER_PROVIDER = "ollama";
  try {
    const qaRes = await answerQuestion("What were total assets?", {
      deps: {
        hybridSearch: async () => [
          {
            id: "c1",
            content: context.sources[0].snippet,
            contentType: "FINANCIAL_TABLE",
            headingContext: "Consolidated Statement of Financial Position",
            confidence: 92,
            pageNumber: 144,
            documentId: "f292a509-2189-4166-8320-660ba9e46a6d",
            documentName: "Financial.pdf",
            rrfScore: 0.05,
          },
        ],
        rerankChunks: async () => {
          throw new ApiError(429, "Gemini quota exceeded.");
        },
        generateOllamaAnswer: (q, ctx) =>
          generateAnswerWithLocalQwen35(q, ctx, { fetchFn: mockFetchInvalidCite }),
        verifyAnswer: (q, gen, ctx) => verifyAnswer(q, gen, ctx, { provider: "gemini" }),
      },
    });

    assert.equal(capturedBody?.["think"], false);
    assert.equal(capturedBody?.["stream"], false);
    assert.equal(qaRes.answerProvider, "ollama");
    assert.equal(qaRes.answer.includes("INTERNAL HIDDEN"), false);
    assert.equal(qaRes.isCitationValid, false);
    assert.equal(qaRes.isVerified, false);
    assert.equal(qaRes.sources.length, 1);
  } finally {
    geminiModels.generateContent = origGen;
    if (prevAnsProv === undefined) delete process.env.ANSWER_PROVIDER;
    else process.env.ANSWER_PROVIDER = prevAnsProv;
  }
});

test("answerQuestion handles Ollama connection errors, timeouts, missing models (404), and malformed JSON while keeping sources intact", async () => {
  const prevAnsProv = process.env.ANSWER_PROVIDER;
  process.env.ANSWER_PROVIDER = "ollama";

  const sampleChunk = {
    id: "c1",
    content: "Revenue budget £250,000, travel grant £64,500, reserve £0, bonus [MISSING].",
    contentType: "FINANCIAL_TABLE",
    headingContext: "Budget",
    confidence: 95,
    pageNumber: 1,
    documentId: "doc-budget",
    documentName: "budget.pdf",
    rrfScore: 0.05,
  };

  const failureFetchFns: Array<{ label: string; fetchFn: typeof fetch }> = [
    {
      label: "connection refused",
      fetchFn: async () => {
        throw new TypeError("fetch failed: ECONNREFUSED");
      },
    },
    {
      label: "timeout",
      fetchFn: async (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            const abortErr = new Error("Aborted");
            abortErr.name = "AbortError";
            reject(abortErr);
          });
        }),
    },
    {
      label: "missing model 404",
      fetchFn: async () =>
        new Response(JSON.stringify({ error: "model 'qwen3.5:4b' not found" }), { status: 404 }),
    },
    {
      label: "malformed JSON content",
      fetchFn: async () =>
        new Response(
          JSON.stringify({
            model: "qwen3.5:4b",
            message: { role: "assistant", content: "{bad-json" },
          }),
          { status: 200 }
        ),
    },
  ];

  try {
    for (const tc of failureFetchFns) {
      const res = await answerQuestion("What is the revenue budget?", {
        deps: {
          hybridSearch: async () => [sampleChunk],
          rerankChunks: async () => {
            throw new ApiError(429, "Gemini quota");
          },
          generateOllamaAnswer: (q, ctx) =>
            generateAnswerWithLocalQwen35(q, ctx, {
              timeoutMs: 25,
              fetchFn: tc.fetchFn,
            }),
        },
      });
      assert.equal(res.generationUnavailable, true, `Expected generationUnavailable on ${tc.label}`);
      assert.equal(res.answerProvider, "unavailable", `Expected unavailable provider on ${tc.label}`);
      assert.equal(res.isVerified, false, `Expected unverified on ${tc.label}`);
      assert.equal(res.isCitationValid, false, `Expected invalid citation flag on ${tc.label}`);
      assert.equal(res.sources.length, 1, `Expected context.sources preserved on ${tc.label}`);
    }
  } finally {
    if (prevAnsProv === undefined) delete process.env.ANSWER_PROVIDER;
    else process.env.ANSWER_PROVIDER = prevAnsProv;
  }
});

test("answerQuestion preserves currency, zero, and keeps Ollama answers unverified when Gemini semantic verifier is unavailable", async () => {
  process.env.GEMINI_API_KEY ||= "mock-unit-key";
  const geminiModels = geminiProxy.models as unknown as {
    generateContent: (...args: unknown[]) => Promise<{ text: string }>;
  };
  const origGen = geminiModels.generateContent;
  geminiModels.generateContent = async () => {
    const err = new Error("quota exceeded") as Error & { status?: number };
    err.status = 429;
    throw err;
  };

  const prevAnsProv = process.env.ANSWER_PROVIDER;
  process.env.ANSWER_PROVIDER = "ollama";

  try {
    const res = await answerQuestion("What are revenue budget, travel grant, and cash reserve?", {
      deps: {
        hybridSearch: async () => [
          {
            id: "c1",
            content: `[Financial Table | Page 2 | Departmental Budget (In £)]
Headers: Item | 2025 (£)
Column Mapping: Col1: 2025
Financial columns: 1
Rows 1..4:
- Revenue budget: 2025=£250,000
- Travel grant: 2025=£64,500
- Cash reserve: 2025=0
- Deferred adjustment: 2025=[MISSING]`,
            contentType: "FINANCIAL_TABLE",
            headingContext: "Departmental Budget",
            confidence: 96,
            pageNumber: 2,
            documentId: "doc-currency",
            documentName: "currency.pdf",
            rrfScore: 0.05,
          },
        ],
        rerankChunks: async () => {
          throw new ApiError(429, "Gemini quota");
        },
        generateOllamaAnswer: (q, ctx) =>
          generateAnswerWithLocalQwen35(q, ctx, {
            fetchFn: async () =>
              new Response(
                JSON.stringify({
                  model: "qwen3.5:4b",
                  message: {
                    role: "assistant",
                    content: JSON.stringify({
                      answer:
                        "For 2025, revenue budget was £250,000, travel grant was £64,500, and cash reserve was 0, while deferred adjustment was [MISSING] [S1].",
                      citations: ["S1"],
                      insufficientEvidence: false,
                      calculations: [
                        {
                          label: "Total revenue and grant",
                          operation: "add",
                          operands: [
                            { sourceId: "S1", rowLabel: "Revenue budget", columnLabel: "2025" },
                            { sourceId: "S1", rowLabel: "Travel grant", columnLabel: "2025" },
                          ],
                        },
                      ],
                    }),
                  },
                }),
                { status: 200 }
              ),
          }),
        verifyAnswer: (q, gen, ctx) => verifyAnswer(q, gen, ctx, { provider: "gemini" }),
      },
    });

    assert.equal(res.answerProvider, "ollama");
    assert.equal(res.isCitationValid, true);
    assert.equal(res.verifiedCalculations.length, 1);
    assert.equal(res.verifiedCalculations[0].formattedResult, "£314,500");
    assert.equal(res.numericalGrounding.ungroundedFigures.length, 0);
    assert.equal(res.isVerified, false);
    assert.ok(res.verificationErrors.some((e) => /verification unavailable/i.test(e)));
  } finally {
    geminiModels.generateContent = origGen;
    if (prevAnsProv === undefined) delete process.env.ANSWER_PROVIDER;
    else process.env.ANSWER_PROVIDER = prevAnsProv;
  }
});

test("resolveVerificationProvider defaults to ollama and supports switching to gemini", () => {
  const prev = process.env.VERIFICATION_PROVIDER;
  try {
    delete process.env.VERIFICATION_PROVIDER;
    assert.equal(resolveVerificationProvider(), "ollama");
    process.env.VERIFICATION_PROVIDER = "gemini";
    assert.equal(resolveVerificationProvider(), "gemini");
    process.env.VERIFICATION_PROVIDER = "ollama";
    assert.equal(resolveVerificationProvider(), "ollama");
    assert.equal(resolveVerificationProvider("gemini"), "gemini");
    process.env.VERIFICATION_PROVIDER = "invalid_ver";
    assert.throws(() => resolveVerificationProvider(), /Unsupported VERIFICATION_PROVIDER/);
  } finally {
    if (prev === undefined) delete process.env.VERIFICATION_PROVIDER;
    else process.env.VERIFICATION_PROVIDER = prev;
  }
});

test("verifyEvidenceWithQwen35 enforces think=false, stream=false and verifyAnswer stays fail-closed on timeouts/errors/malformed JSON", async () => {
  const ctx = makeSampleContext();
  let capturedBody: Record<string, unknown> | null = null;

  const okVerify = await verifyEvidenceWithQwen35({
    prompt: "Verify Total assets are £28,873m.",
    fetchFn: async (_url, init) => {
      capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(
        JSON.stringify({
          model: "qwen3.5:4b",
          message: {
            role: "assistant",
            content: JSON.stringify({
              isSupported: true,
              explanation: "Confirmed against S1.",
            }),
          },
        }),
        { status: 200 }
      );
    },
  });

  assert.equal(capturedBody?.["think"], false);
  assert.equal(capturedBody?.["stream"], false);
  assert.equal(okVerify.isSupported, true);

  // Full pass when Qwen 3.5 verifies supported + deterministic checks pass
  const verifiedPass = await verifyAnswer(
    "What were total assets?",
    { answer: "Total assets were £28,873m [S1].", sources: ctx.sources },
    ctx,
    { provider: "ollama", ollamaVerifyFn: async () => ({ isSupported: true, explanation: "Supported [S1]." }) }
  );
  assert.equal(verifiedPass.isVerified, true);
  assert.equal(verifiedPass.isCitationValid, true);

  // Deterministic citation rejection STILL fails isVerified even if verifier claims isSupported: true
  const rejectedCitation = await verifyAnswer(
    "What were total assets?",
    { answer: "Total assets were £28,873m [S99].", sources: ctx.sources },
    ctx,
    { provider: "ollama", ollamaVerifyFn: async () => ({ isSupported: true, explanation: "Supported." }) }
  );
  assert.equal(rejectedCitation.isCitationValid, false);
  assert.equal(rejectedCitation.isVerified, false);

  // Timeout, connection error, 404, and malformed JSON fail closed -> isSupported=false -> isVerified=false
  const failureFetchFns: Array<typeof fetch> = [
    async () => {
      throw new TypeError("fetch failed: ECONNREFUSED");
    },
    async (_url, init) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          const abortErr = new Error("Aborted");
          abortErr.name = "AbortError";
          reject(abortErr);
        });
      }),
    async () => new Response(JSON.stringify({ error: "model missing" }), { status: 404 }),
    async () =>
      new Response(
        JSON.stringify({ model: "qwen3.5:4b", message: { role: "assistant", content: "{bad" } }),
        { status: 200 }
      ),
  ];

  for (const fetchFn of failureFetchFns) {
    const failedVerify = await verifyAnswer(
      "What were total assets?",
      { answer: "Total assets were £28,873m [S1].", sources: ctx.sources },
      ctx,
      {
        provider: "ollama",
        ollamaVerifyFn: (p) => verifyEvidenceWithQwen35({ ...p, timeoutMs: 20, fetchFn }),
      }
    );
    assert.equal(failedVerify.isVerified, false);
    assert.ok(failedVerify.verificationErrors.some((e) => /verification unavailable/i.test(e)));
  }
});
