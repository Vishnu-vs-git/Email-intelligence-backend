import test from "node:test";
import assert from "node:assert/strict";
import {
  generateAnswerWithOllama,
  OllamaAnswerValidationError,
} from "../../src/services/ai/ollama-answer-generation.test-service.js";
import type { BuiltContext } from "../../src/services/ai/context-builder.service.js";

function makeSampleContext(): BuiltContext {
  const content1 = `Table: Consolidated Statement of Financial Position (p144)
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
Relevance Score: 95

Content:
${content1}
</source>
`,
    sources: [
      {
        sourceId: "S1",
        documentId: "f292a509-2189-4166-8320-660ba9e46a6d",
        documentName: "Financial.pdf",
        pageNumber: 144,
        relevanceScore: 95,
        contentType: "FINANCIAL_TABLE",
        headingContext: "Consolidated Statement of Financial Position",
        confidence: 92,
        snippet: content1.slice(0, 120),
      },
    ],
    totalChunks: 1,
  };
}

test("generateAnswerWithOllama parses valid structured JSON response and preserves citations and calculations", async () => {
  const context = makeSampleContext();
  let capturedBody: Record<string, unknown> | null = null;

  const mockFetch: typeof fetch = async (_url, init) => {
    capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
    return new Response(
      JSON.stringify({
        model: "qwen2.5:3b",
        done: true,
        done_reason: "stop",
        total_duration: 2_500_000_000,
        load_duration: 150_000_000,
        prompt_eval_duration: 1_000_000_000,
        eval_duration: 1_350_000_000,
        prompt_eval_count: 320,
        eval_count: 95,
        message: {
          role: "assistant",
          content: JSON.stringify({
            answer:
              "For the Departmental Group as at 31 March 2025, total current liabilities were £(181,784)m and total non-current liabilities were £(10,559)m [S1].",
            citations: ["S1"],
            insufficientEvidence: false,
            calculations: [
              {
                label: "Total liabilities",
                operation: "add",
                operands: [
                  {
                    sourceId: "S1",
                    rowLabel: "Total current liabilities",
                    columnLabel: "2025 Department Departmental Group",
                  },
                  {
                    sourceId: "S1",
                    rowLabel: "Total non-current liabilities",
                    columnLabel: "2025 Department Departmental Group",
                  },
                ],
              },
            ],
          }),
        },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };

  const result = await generateAnswerWithOllama({
    question: "What were total liabilities?",
    context,
    model: "qwen2.5:3b",
    fetchFn: mockFetch,
  });

  assert.equal(capturedBody?.["model"], "qwen2.5:3b");
  assert.equal(capturedBody?.["stream"], false);
  assert.equal(result.model, "qwen2.5:3b");
  assert.deepEqual(result.citations, ["S1"]);
  assert.equal(result.sources.length, 1);
  assert.equal(result.sources[0].sourceId, "S1");
  assert.equal(result.insufficientEvidence, false);
  assert.equal(result.calculations?.length, 1);
  assert.equal(result.telemetry.promptTokens, 320);
  assert.equal(result.telemetry.completionTokens, 95);
  assert.equal(result.telemetry.totalTokens, 415);
  assert.equal(result.telemetry.modelDurationMs, 2500);
});

test("generateAnswerWithOllama rejects invented source IDs", async () => {
  const context = makeSampleContext();
  const mockFetch: typeof fetch = async () =>
    new Response(
      JSON.stringify({
        model: "qwen2.5:3b",
        message: {
          role: "assistant",
          content: JSON.stringify({
            answer: "Total assets were £28,873m [S2].",
            citations: ["S2"],
            insufficientEvidence: false,
            calculations: [],
          }),
        },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );

  await assert.rejects(
    () =>
      generateAnswerWithOllama({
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

test("generateAnswerWithOllama rejects malformed JSON output", async () => {
  const context = makeSampleContext();
  const mockFetch: typeof fetch = async () =>
    new Response(
      JSON.stringify({
        model: "qwen2.5:3b",
        message: {
          role: "assistant",
          content: "{ invalid json",
        },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );

  await assert.rejects(
    () =>
      generateAnswerWithOllama({
        question: "What were total assets?",
        context,
        fetchFn: mockFetch,
      }),
    (err: unknown) => {
      assert.ok(err instanceof OllamaAnswerValidationError);
      assert.match(err.message, /malformed/i);
      return true;
    }
  );
});

test("generateAnswerWithOllama surfaces Ollama connection errors cleanly", async () => {
  const context = makeSampleContext();
  const mockFetch: typeof fetch = async () => {
    throw new TypeError("fetch failed: ECONNREFUSED 127.0.0.1:11434");
  };

  await assert.rejects(
    () =>
      generateAnswerWithOllama({
        question: "What were total assets?",
        context,
        fetchFn: mockFetch,
      }),
    /Failed to connect to Ollama/
  );
});

test("generateAnswerWithOllama surfaces timeout errors cleanly", async () => {
  const context = makeSampleContext();
  const mockFetch: typeof fetch = async (_url, init) =>
    new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => {
        const abortErr = new Error("Aborted");
        abortErr.name = "AbortError";
        reject(abortErr);
      });
    });

  await assert.rejects(
    () =>
      generateAnswerWithOllama({
        question: "What were total assets?",
        context,
        timeoutMs: 25,
        fetchFn: mockFetch,
      }),
    /timed out after 25ms/
  );
});

test("generateAnswerWithOllama handles empty context without calling Ollama", async () => {
  let called = false;
  const mockFetch: typeof fetch = async () => {
    called = true;
    throw new Error("Should not call Ollama");
  };

  const result = await generateAnswerWithOllama({
    question: "What were total assets?",
    context: { contextText: "", sources: [], totalChunks: 0 },
    fetchFn: mockFetch,
  });

  assert.equal(called, false);
  assert.equal(result.insufficientEvidence, true);
  assert.deepEqual(result.citations, []);
});
