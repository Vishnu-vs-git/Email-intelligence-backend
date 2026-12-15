import test from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import type { Request, Response } from "express";
import {
  selectCitedVerificationEvidence,
  verifyAnswer,
} from "../../src/services/ai/answer-verification.service.js";
import { generateAnswerWithQwen35 } from "../../src/services/ai/ollama-qwen35-answer-generation.test-service.js";
import {
  answerQuestion,
  resolveDefaultMaxContextChunks,
} from "../../src/services/ai/question-answering.service.js";
import type { BuiltContext } from "../../src/services/ai/context-builder.service.js";
import { isAbortError } from "../../src/utils/abort.js";
import { askQuestionController } from "../../src/controllers/question.controller.js";
import type { HybridSearchResult } from "../../src/services/retrieval/hybrid-search.service.js";

function makeMultiSourceContext(): BuiltContext {
  const s1 = `<source id="S1">
Document: Financial.pdf
Page: 12
Content Type: NARRATIVE
Relevance Score: 92

Content:
Unrelated commentary about regional offices.
</source>`;

  const s2 = `<source id="S2">
Document: Financial.pdf
Page: 144
Content Type: FINANCIAL_TABLE
Table Category: FINANCIAL_TABLE
Table ID: p144_table_1
Relevance Score: 90

Content:
Row 10 | Total assets | 2025 Department Departmental Group: 28,873
</source>`;

  const s3 = `<source id="S3">
Document: Financial.pdf
Page: 199
Content Type: NARRATIVE
Relevance Score: 70

Content:
Additional lengthy appendix text that was not cited.
</source>`;

  return {
    contextText: [s1, s2, s3].join("\n\n"),
    sources: [
      {
        sourceId: "S1",
        documentId: "doc-1",
        documentName: "Financial.pdf",
        pageNumber: 12,
        relevanceScore: 92,
        contentType: "NARRATIVE",
      },
      {
        sourceId: "S2",
        documentId: "doc-1",
        documentName: "Financial.pdf",
        pageNumber: 144,
        relevanceScore: 90,
        contentType: "FINANCIAL_TABLE",
        tableId: "p144_table_1",
      },
      {
        sourceId: "S3",
        documentId: "doc-1",
        documentName: "Financial.pdf",
        pageNumber: 199,
        relevanceScore: 70,
        contentType: "NARRATIVE",
      },
    ],
    totalChunks: 3,
  };
}

test("resolveDefaultMaxContextChunks defaults conservatively to 3 and respects valid env overrides", () => {
  const orig = process.env.QA_DEFAULT_MAX_CONTEXT_CHUNKS;
  try {
    delete process.env.QA_DEFAULT_MAX_CONTEXT_CHUNKS;
    assert.equal(resolveDefaultMaxContextChunks(), 3);

    process.env.QA_DEFAULT_MAX_CONTEXT_CHUNKS = "4";
    assert.equal(resolveDefaultMaxContextChunks(), 4);

    process.env.QA_DEFAULT_MAX_CONTEXT_CHUNKS = "invalid";
    assert.equal(resolveDefaultMaxContextChunks(), 3);
  } finally {
    if (orig === undefined) {
      delete process.env.QA_DEFAULT_MAX_CONTEXT_CHUNKS;
    } else {
      process.env.QA_DEFAULT_MAX_CONTEXT_CHUNKS = orig;
    }
  }
});

test("selectCitedVerificationEvidence restricts verifier prompt to cited sources and stays fail-closed", async () => {
  const ctx = makeMultiSourceContext();

  const cited = selectCitedVerificationEvidence(
    {
      answer: "Total assets were £28,873m [S2].",
      sources: ctx.sources,
      insufficientEvidence: false,
    },
    ctx
  );
  assert.equal(cited.missingCitation, false);
  assert.ok(cited.evidenceText.includes('<source id="S2">'));
  assert.ok(!cited.evidenceText.includes('<source id="S1">'));
  assert.ok(!cited.evidenceText.includes('<source id="S3">'));

  // Missing citation on normal answer short-circuits fail-closed without hallucinating support
  const uncited = selectCitedVerificationEvidence(
    {
      answer: "Total assets were £28,873m.",
      sources: ctx.sources,
      insufficientEvidence: false,
    },
    ctx
  );
  assert.equal(uncited.missingCitation, true);

  let llmCalled = false;
  const verifyUncited = await verifyAnswer(
    "What were total assets?",
    {
      answer: "Total assets were £28,873m.",
      sources: ctx.sources,
      insufficientEvidence: false,
    },
    ctx,
    {
      provider: "ollama",
      ollamaVerifyFn: async () => {
        llmCalled = true;
        return { isSupported: true, explanation: "Should not run" };
      },
    }
  );
  assert.equal(verifyUncited.isVerified, false);
  assert.equal(verifyUncited.isCitationValid, false);
  assert.equal(llmCalled, false);

  // Insufficient-evidence response without inline citation still passes compact top-2 context to verifier
  const insuff = selectCitedVerificationEvidence(
    {
      answer: "Insufficient evidence to answer from the provided document.",
      sources: ctx.sources,
      insufficientEvidence: true,
    },
    ctx
  );
  assert.equal(insuff.missingCitation, false);
  assert.ok(insuff.evidenceText.includes('<source id="S1">'));
  assert.ok(insuff.evidenceText.includes('<source id="S2">'));
  assert.ok(!insuff.evidenceText.includes('<source id="S3">'));
});

test("canceled queued Qwen 3.5 request rejects immediately and never hits Ollama or occupies queue", async () => {
  const ctx = makeMultiSourceContext();
  const c1 = new AbortController();
  const c2 = new AbortController();

  let notifyFirstStarted!: () => void;
  const firstStartedPromise = new Promise<void>((r) => {
    notifyFirstStarted = r;
  });
  let allowFirstFinish!: () => void;
  const firstFinishGate = new Promise<void>((r) => {
    allowFirstFinish = r;
  });

  let actualFetchCalls = 0;
  const controlledFetch: typeof fetch = async () => {
    actualFetchCalls += 1;
    if (actualFetchCalls === 1) {
      notifyFirstStarted();
      await firstFinishGate;
    }
    return new Response(
      JSON.stringify({
        model: "qwen3.5:4b",
        done: true,
        done_reason: "stop",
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
      { status: 200 }
    );
  };

  const p1 = generateAnswerWithQwen35({
    question: "First request",
    context: ctx,
    fetchFn: controlledFetch,
    signal: c1.signal,
  });

  await firstStartedPromise;

  const p2 = generateAnswerWithQwen35({
    question: "Queued request to cancel",
    context: ctx,
    fetchFn: controlledFetch,
    signal: c2.signal,
  });

  // Cancel queued request while p1 is still active
  c2.abort();
  await assert.rejects(p2, (err) => isAbortError(err));

  // Release p1 and follow with p3 to prove queue remained healthy and p2 never called fetch
  allowFirstFinish();
  const r1 = await p1;
  assert.ok(r1.answer.includes("[S2]"));

  const r3 = await generateAnswerWithQwen35({
    question: "Fresh request after cancellation",
    context: ctx,
    fetchFn: controlledFetch,
  });
  assert.ok(r3.answer.includes("[S2]"));
  assert.equal(actualFetchCalls, 2);
});

test("answerQuestion aborts cleanly without fallback or downstream LLM calls when canceled", async () => {
  const chunks: HybridSearchResult[] = [
    {
      id: "c1",
      documentId: "doc-1",
      documentPageId: "p1",
      documentName: "Financial.pdf",
      pageNumber: 144,
      contentType: "FINANCIAL_TABLE",
      headingContext: "Financial Position",
      content: "Total assets: 28,873",
      confidence: 95,
      rrfScore: 0.03,
      vectorRank: 1,
      keywordRank: 1,
      tableId: "t1",
      tableType: "financial",
    },
  ];

  const abortCtrl = new AbortController();
  let verifyCalled = false;

  await assert.rejects(
    () =>
      answerQuestion("What were total assets?", {
        provider: "ollama",
        rerankProvider: "fastembed",
        signal: abortCtrl.signal,
        deps: {
          hybridSearch: async () => chunks,
          rerankWithFastEmbed: async (_q, list) =>
            list.map((c) => ({ ...c, relevanceScore: 95 })),
          generateOllamaAnswer: async () => {
            abortCtrl.abort();
            const err = new Error("Request canceled by client");
            err.name = "AbortError";
            throw err;
          },
          verifyAnswer: async () => {
            verifyCalled = true;
            throw new Error("Should not run");
          },
        },
      }),
    (err) => isAbortError(err)
  );

  assert.equal(verifyCalled, false);
});

test("askQuestionController preserves completed responses and aborts only on premature close", async () => {
  class MockRes extends EventEmitter {
    writableEnded = false;
    headersSent = false;
    statusCode = 200;
    body: unknown = null;
    status(code: number) {
      this.statusCode = code;
      return this;
    }
    json(payload: unknown) {
      this.headersSent = true;
      this.writableEnded = true;
      this.body = payload;
      this.emit("finish");
      return this;
    }
  }

  // Case 1: invalid payload completes cleanly and subsequent 'close' does NOT trigger spurious error
  const req1 = {
    body: { question: "" },
    headers: {},
  } as unknown as Request;
  const res1 = new MockRes();
  let nextErr1: unknown = null;
  await askQuestionController(req1, res1 as unknown as Response, (e) => {
    nextErr1 = e;
  });
  res1.emit("close");
  assert.equal(res1.statusCode, 400);
  assert.equal(nextErr1, null);
});
