import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_QWEN35_MODEL,
  generateAnswerWithQwen35,
} from "../../src/services/ai/ollama-qwen35-answer-generation.test-service.js";
import { OllamaAnswerValidationError } from "../../src/services/ai/ollama-answer-generation.test-service.js";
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
