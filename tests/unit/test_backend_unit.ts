import assert from "node:assert/strict";
import http from "node:http";
import path from "node:path";
import test from "node:test";

import { validateEmlFile } from "../../src/utils/eml-validator.js";
import { resolveSafePath } from "../../src/config/storage.js";
import geminiProxy from "../../src/config/gemini.js";
import { buildContext } from "../../src/services/ai/context-builder.service.js";
import { generateAnswer } from "../../src/services/ai/answer-generation.service.js";
import { rerankChunks } from "../../src/services/retrieval/reranking.service.js";
import {
  findUngroundedFinancialNumbers,
  validateCitations,
  verifyAnswer,
} from "../../src/services/ai/answer-verification.service.js";
import { fallbackRerankChunks } from "../../src/services/retrieval/fallback-reranking.service.js";
import { askQuestionSchema } from "../../src/validators/question.validator.js";
import app from "../../src/app.js";
import { strictThenFallback } from "../../src/services/retrieval/keyword-search.service.js";

test("keyword search uses strict results without invoking fallback", async () => {
  let fallbackCalled = false;
  const results = await strictThenFallback(
    async () => ["strict-match"],
    async () => { fallbackCalled = true; return ["fallback-match"]; }
  );
  assert.deepEqual(results, ["strict-match"]);
  assert.equal(fallbackCalled, false);
});

test("keyword search invokes controlled fallback only when strict search is empty", async () => {
  let fallbackCalls = 0;
  const results = await strictThenFallback(
    async () => [],
    async () => { fallbackCalls += 1; return ["or-match"]; }
  );
  assert.deepEqual(results, ["or-match"]);
  assert.equal(fallbackCalls, 1);
});

test("EML validator accepts valid RFC822 .eml header content", () => {
  assert.doesNotThrow(() =>
    validateEmlFile({
      originalname: "report.eml",
      mimetype: "message/rfc822",
      buffer: Buffer.from("From: alice@example.com\r\nSubject: Accounts\r\n\r\nHello"),
    })
  );
});

test("EML validator rejects non-.eml extension and bad MIME type", () => {
  assert.throws(
    () =>
      validateEmlFile({
        originalname: "payload.exe",
        mimetype: "message/rfc822",
        buffer: Buffer.from("From: a@b.com"),
      }),
    /Only \.eml files are allowed/
  );
  assert.throws(
    () =>
      validateEmlFile({
        originalname: "report.eml",
        mimetype: "text/plain",
        buffer: Buffer.from("From: a@b.com"),
      }),
    /Invalid EML file MIME type/
  );
  assert.throws(
    () =>
      validateEmlFile({
        originalname: "report.eml",
        mimetype: "message/rfc822",
        buffer: Buffer.from("not an email"),
      }),
    /email headers/
  );
});

test("resolveSafePath blocks path traversal attempts", () => {
  const root = path.resolve("D:\\AI-Document-pipeline\\backend\\storage\\approved\\documents");
  const valid = resolveSafePath(root, path.join(root, "doc.pdf"));
  assert.equal(valid, path.join(root, "doc.pdf"));
  assert.throws(
    () => resolveSafePath(root, "..\\quarantine\\bad.eml"),
    /Security violation/
  );
});

test("buildContext preserves source provenance and snippets", () => {
  const chunks = fallbackRerankChunks([
    {
      id: "c1",
      content: "Total assets at 31 March 2025 were £28,873m.",
      contentType: "FINANCIAL_TABLE",
      headingContext: "Consolidated Statement of Financial Position",
      confidence: 96,
      pageNumber: 144,
      documentId: "11111111-1111-1111-1111-111111111111",
      documentName: "hmt.pdf",
      rrfScore: 0.031,
    },
  ]);

  const built = buildContext(chunks, 5);
  assert.equal(built.totalChunks, 1);
  assert.equal(built.sources[0].sourceId, "S1");
  assert.equal(built.sources[0].pageNumber, 144);
  assert.equal(built.sources[0].contentType, "FINANCIAL_TABLE");
  assert.match(built.contextText, /<source id="S1">/);
  assert.match(built.contextText, /Page: 144/);
});

test("generateAnswer handles empty context safely without calling Gemini", async () => {
  const emptyCtx = buildContext([], 5);
  const res = await generateAnswer("What is net expenditure?", emptyCtx);
  assert.equal(res.sources.length, 0);
  assert.match(res.answer, /couldn't find relevant information/i);
});

test("validateCitations and findUngroundedFinancialNumbers catch fabrications", () => {
  const ctx = buildContext(
    fallbackRerankChunks([
      {
        id: "c1",
        content: "Total assets were £28,873m and net liabilities were £163,470m.",
        contentType: "FINANCIAL_TABLE",
        pageNumber: 144,
        documentId: "11111111-1111-1111-1111-111111111111",
        documentName: "hmt.pdf",
        rrfScore: 0.032,
      },
    ]),
    5
  );

  assert.equal(
    validateCitations(
      { answer: "Total assets are 28,873 [S1].", sources: ctx.sources },
      ctx
    ),
    true
  );
  assert.equal(
    validateCitations(
      {
        answer: "Total assets are 28,873 [S9].",
        sources: [{ ...ctx.sources[0], sourceId: "S9" }],
      },
      ctx
    ),
    false
  );

  assert.deepEqual(
    findUngroundedFinancialNumbers("Total assets are £28,873m.", ctx.contextText),
    []
  );
  assert.deepEqual(
    findUngroundedFinancialNumbers("Invented number £99,999m.", ctx.contextText),
    ["£99,999"]
  );
});

test("question validator and Express routes validate bad input cleanly", async () => {
  const parsed = askQuestionSchema.safeParse({
    question: "What was total expenditure?",
    contentType: "FINANCIAL_TABLE",
  });
  assert.equal(parsed.success, true);

  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;

  try {
    const healthResp = await fetch(`http://127.0.0.1:${port}/api/health`);
    assert.equal(healthResp.status, 200);
    const healthJson = (await healthResp.json()) as { success: boolean };
    assert.equal(healthJson.success, true);

    const badAskResp = await fetch(`http://127.0.0.1:${port}/api/questions/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "" }),
    });
    assert.equal(badAskResp.status, 400);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test("mocked Gemini reranking, answer generation, and verification pipeline", async () => {
  process.env.GEMINI_API_KEY ||= "mock-unit-test-key";
  const geminiModels = geminiProxy.models as unknown as {
    generateContent: (...args: unknown[]) => Promise<{ text: string }>;
  };
  const originalGenerateContent = geminiModels.generateContent;

  geminiModels.generateContent = async (params: unknown) => {
    const req = params as { contents?: string; config?: { responseMimeType?: string } };
    const text = req.contents ?? "";
    if (text.includes("document retrieval relevance evaluator")) {
      return { text: JSON.stringify({ results: [{ index: 0, score: 94 }] }) };
    }
    if (text.includes("evidence verification assistant")) {
      return {
        text: JSON.stringify({
          isSupported: true,
          explanation: "Supported by retrieved source S1.",
        }),
      };
    }
    return { text: "Total assets at 31 March 2025 were £28,873m (hmt.pdf, page 144) [S1]." };
  };

  try {
    const reranked = await rerankChunks("What were total assets?", [
      {
        id: "c1",
        content: "Total assets at 31 March 2025: 28,873 (£m).",
        contentType: "FINANCIAL_TABLE",
        pageNumber: 144,
        documentId: "11111111-1111-1111-1111-111111111111",
        documentName: "hmt.pdf",
        rrfScore: 0.032,
      },
    ]);
    assert.equal(reranked[0].relevanceScore, 94);

    const ctx = buildContext(reranked, 5);
    const gen = await generateAnswer("What were total assets?", ctx);
    const verified = await verifyAnswer("What were total assets?", gen, ctx, {
      provider: "gemini",
    });
    assert.equal(verified.isVerified, true);
    assert.equal(verified.isCitationValid, true);
    assert.deepEqual(verified.verificationErrors, []);
  } finally {
    geminiModels.generateContent = originalGenerateContent;
  }
});
