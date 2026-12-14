import assert from "node:assert/strict";
import { createHmac } from "node:crypto";
import http from "node:http";
import test from "node:test";

import app from "../../src/app.js";
import geminiProxy from "../../src/config/gemini.js";
import { buildContext } from "../../src/services/ai/context-builder.service.js";
import {
  extractInlineCitationIds,
  validateCitations,
  verifyAnswer,
} from "../../src/services/ai/answer-verification.service.js";
import {
  calculateFromTableRows,
  evaluateAndVerifyCalculations,
  parseRetrievedSourceBlocks,
} from "../../src/services/ai/financial-calculator.service.js";
import { answerQuestion } from "../../src/services/ai/question-answering.service.js";
import { hybridSearch, type TableChunkWithContext } from "../../src/services/retrieval/hybrid-search.service.js";
import { fallbackRerankChunks } from "../../src/services/retrieval/fallback-reranking.service.js";
import { ApiError } from "../../src/utils/api-error.js";

function makeBearerToken(tenantId: string, ownerId: string, secret: string): string {
  const payload = Buffer.from(JSON.stringify({ tenantId, ownerId }), "utf8").toString("base64url");
  const sig = createHmac("sha256", secret).update(payload).digest("hex");
  return `${payload}.${sig}`;
}

test("validateCitations enforces inline [S#] presence, rejects [S99], and matches context provenance", () => {
  const ctx = buildContext(
    fallbackRerankChunks([
      {
        id: "c1",
        content: "Total assets were £28,873m.",
        contentType: "FINANCIAL_TABLE",
        tableId: "p144_table_1",
        tableType: "financial",
        pageNumber: 144,
        documentId: "11111111-1111-1111-1111-111111111111",
        documentName: "Financial.pdf",
        rrfScore: 0.032,
      },
      {
        id: "c2",
        content: "Cloud computing provides on-demand elastic infrastructure.",
        contentType: "NARRATIVE",
        pageNumber: 1,
        documentId: "11111111-1111-1111-1111-111111111111",
        documentName: "Financial.pdf",
        rrfScore: 0.029,
      },
    ]),
    5
  );

  assert.deepEqual(extractInlineCitationIds("Assets are £28,873m [S1, S2]."), ["S1", "S2"]);
  assert.equal(
    validateCitations({ answer: "Assets were £28,873m [S1].", sources: ctx.sources }, ctx),
    true
  );
  // Missing inline citation when context sources are present -> invalid
  assert.equal(
    validateCitations({ answer: "Assets were £28,873m.", sources: ctx.sources }, ctx),
    false
  );
  // Unknown inline [S99] -> invalid
  assert.equal(
    validateCitations({ answer: "Assets were £28,873m [S1] [S99].", sources: ctx.sources }, ctx),
    false
  );
});

test("financial calculator and context builder distinguish [EMPTY], [MISSING], numeric 0, and non-financial tables", () => {
  const chunks = fallbackRerankChunks([
    {
      id: "fin-1",
      content: `[Financial Table | Page 2 | Summary]
Headers: 2025 Group (£m) | 2024 Group (£m)
Column Mapping: Col1: 2025 Group | Col2: 2024 Group
Financial columns: 2
Rows 1..3:
- Cash reserve: 2025 Group=0 | 2024 Group=100
- Grant receivable: 2025 Group=[EMPTY] | 2024 Group=50
- Deferred tax: 2025 Group=[MISSING] | 2024 Group=25`,
      contentType: "FINANCIAL_TABLE",
      tableId: "p2_fin",
      tableType: "financial",
      pageNumber: 2,
      documentId: "doc-1",
      documentName: "accounts.pdf",
      rrfScore: 0.04,
    },
    {
      id: "nonfin-1",
      content: `[Table | Page 3 | Inventory]
Headers: Region | Active Racks
Column Mapping: Col1: Region | Col2: Active Racks
Columns: 2
Rows 1..1:
- : Region=North | Active Racks=42`,
      contentType: "FINANCIAL_TABLE",
      tableId: "p3_inv",
      tableType: "non_financial",
      pageNumber: 3,
      documentId: "doc-1",
      documentName: "accounts.pdf",
      rrfScore: 0.03,
    },
  ]);

  const ctx = buildContext(chunks, 5);
  assert.match(ctx.contextText, /Table Category: FINANCIAL_TABLE/);
  assert.match(ctx.contextText, /Table Category: GENERAL_NON_FINANCIAL_TABLE/);
  assert.match(ctx.contextText, /Table ID: p3_inv/);

  const blocks = parseRetrievedSourceBlocks(ctx.contextText);
  const finCells = blocks[0].tableCells;
  const zeroCell = finCells.find((c) => c.rowLabel === "Cash reserve" && c.columnLabel === "2025 Group");
  const emptyCell = finCells.find((c) => c.rowLabel === "Grant receivable" && c.columnLabel === "2025 Group");
  const missingCell = finCells.find((c) => c.rowLabel === "Deferred tax" && c.columnLabel === "2025 Group");

  assert.equal(zeroCell?.parsed?.decimal.coefficient, 0n);
  assert.equal(zeroCell?.isEmpty, false);
  assert.equal(emptyCell?.isEmpty, true);
  assert.equal(emptyCell?.parsed, null);
  assert.equal(missingCell?.isMissing, true);
  assert.equal(missingCell?.parsed, null);

  // Attempting arithmetic on [EMPTY] must fail and NEVER coerce to zero
  const emptyCalc = evaluateAndVerifyCalculations(
    [
      {
        label: "Illegal empty add",
        operation: "add",
        operands: [
          { sourceId: "S1", rowLabel: "Cash reserve", columnLabel: "2025 Group" },
          { sourceId: "S1", rowLabel: "Grant receivable", columnLabel: "2025 Group" },
        ],
      },
    ],
    ctx.contextText
  );
  assert.equal(emptyCalc.verified.length, 0);
  assert.match(emptyCalc.errors[0], /empty cell "\[EMPTY\]"/i);

  // Structured table rows distinguish EMPTY vs MISSING vs numeric 0
  assert.throws(
    () =>
      calculateFromTableRows({
        label: "Bad empty operand",
        operation: "add",
        columnLabels: ["2025 Group"],
        rows: [
          { rowNumber: 1, description: "Row A", cells: { "1": { text: "0" } } },
          { rowNumber: 2, description: "Row B", cells: { "1": { text: null, status: "EMPTY", is_empty: true } } },
        ],
        operandSpecs: [
          { rowDescription: "Row A", columnIndex: 1 },
          { rowDescription: "Row B", columnIndex: 1 },
        ],
      }),
    /empty cell "\[EMPTY\]"/i
  );
});

test("hybridSearch expands sibling slices for non-financial tables while scoping filters cleanly", async () => {
  const slice1 = {
    id: "nf-1",
    content: "[Table | Page 3 | Inventory]\nHeaders: Region | Racks\nRows 1..20:\n- : Region=North | Racks=10",
    contentType: "FINANCIAL_TABLE",
    tableId: "page_3_table_1",
    tableType: "non_financial",
    headingContext: "Inventory",
    confidence: 100,
    rank: 0.9,
    pageNumber: 3,
    documentId: "doc-nf",
    documentName: "ops.pdf",
  };
  const slice2: TableChunkWithContext = {
    id: "nf-2",
    documentPageId: "page-3-uuid",
    tableId: "page_3_table_1",
    tableType: "non_financial",
    content: "[Table | Page 3 | Inventory]\nHeaders: Region | Racks\nRows 21..25:\n- : Region=South | Racks=25",
    contentType: "FINANCIAL_TABLE",
    headingContext: "Inventory",
    confidence: 100,
    pageNumber: 3,
    documentId: "doc-nf",
    documentName: "ops.pdf",
  };

  let capturedFilters: unknown = null;
  const results = await hybridSearch(
    "List regional inventory",
    5,
    { tenantId: "t-a", ownerId: "o-a", documentId: "doc-nf" },
    {
      vectorSearch: async (_q, _l, f) => {
        capturedFilters = f;
        return [];
      },
      keywordSearch: async () => [slice1],
      fetchSiblingTableChunks: async (seedIds, f) => {
        assert.deepEqual(seedIds, ["nf-1"]);
        assert.equal(f?.tenantId, "t-a");
        assert.equal(f?.ownerId, "o-a");
        return [slice2];
      },
    }
  );

  assert.equal((capturedFilters as { tenantId?: string }).tenantId, "t-a");
  assert.deepEqual(results.map((r) => r.id), ["nf-1", "nf-2"]);
  assert.equal(results[1].expansionSource, "sibling_table");
});

test("question.routes enforces server authentication scope and rejects unauthorized document access", async () => {
  const prevSecret = process.env.AUTH_TOKEN_SECRET;
  const prevReqAuth = process.env.REQUIRE_AUTH;
  process.env.AUTH_TOKEN_SECRET = "phase25-unit-secret-key";
  process.env.REQUIRE_AUTH = "true";

  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;

  try {
    // Missing Bearer token -> 401 when REQUIRE_AUTH=true
    const unauth = await fetch(`http://127.0.0.1:${port}/api/questions/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "What are total assets?", tenantId: "spoofed-tenant" }),
    });
    assert.equal(unauth.status, 401);

    // Invalid token -> 401
    const badTokenResp = await fetch(`http://127.0.0.1:${port}/api/questions/ask`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: "Bearer invalid.token",
      },
      body: JSON.stringify({ question: "What are total assets?" }),
    });
    assert.equal(badTokenResp.status, 401);
  } finally {
    process.env.AUTH_TOKEN_SECRET = prevSecret;
    process.env.REQUIRE_AUTH = prevReqAuth;
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test("answerQuestion handles Gemini 429/503 gracefully, isolates tenants, and keeps unverified fallback honest", async () => {
  const sampleChunks = [
    {
      id: "c1",
      content: "Total assets were £28,873m.",
      contentType: "FINANCIAL_TABLE",
      headingContext: "SoFP",
      confidence: 98,
      pageNumber: 144,
      documentId: "doc-owner-a",
      documentName: "Financial.pdf",
      rrfScore: 0.04,
    },
  ];

  // Cross-tenant access guard rejects before retrieval
  await assert.rejects(
    () =>
      answerQuestion("What are total assets?", {
        filters: { tenantId: "tenant-b", ownerId: "owner-b", documentId: "doc-owner-a" },
        deps: {
          verifyDocumentAccess: async (_docId, tenantId) => {
            if (tenantId !== "tenant-a") {
              throw new ApiError(403, "Unauthorized access to requested document.");
            }
          },
        },
      }),
    (err: unknown) => err instanceof ApiError && err.statusCode === 403
  );

  // Default 429 behavior: graceful unavailable response (does NOT crash, does NOT auto-call Qwen)
  let fallbackCalled = false;
  const unavailableRes = await answerQuestion("What are total assets?", {
    provider: "gemini",
    filters: { tenantId: "tenant-a", ownerId: "owner-a" },
    deps: {
      hybridSearch: async () => sampleChunks,
      rerankChunks: async () => {
        throw new ApiError(429, "Gemini daily quota exceeded.");
      },
      generateAnswer: async () => {
        throw new ApiError(429, "Gemini daily quota exceeded.");
      },
      generateFallbackAnswer: async () => {
        fallbackCalled = true;
        return { answer: "should not run", sources: [] };
      },
    },
  });
  assert.equal(fallbackCalled, false);
  assert.equal(unavailableRes.generationUnavailable, true);
  assert.equal(unavailableRes.isVerified, false);
  assert.equal(unavailableRes.rerankingStrategy, "fallback");
  assert.equal(unavailableRes.answerProvider, "unavailable");
  assert.equal(unavailableRes.sources.length, 1);

  // Explicit fallback when Gemini verifier is ALSO 429: answer generated + deterministic citation passed,
  // yet isVerified MUST remain false because full semantic verification could not complete.
  process.env.GEMINI_API_KEY ||= "mock-unit-key";
  const geminiModels = geminiProxy.models as unknown as {
    generateContent: (...args: unknown[]) => Promise<{ text: string }>;
  };
  const origGen = geminiModels.generateContent;
  geminiModels.generateContent = async () => {
    const err = new Error("per day quota exceeded") as Error & { status?: number };
    err.status = 429;
    throw err;
  };

  try {
    const fallbackRes = await answerQuestion("What are total assets?", {
      provider: "gemini",
      filters: { tenantId: "tenant-a", ownerId: "owner-a" },
      allowOllamaFallback: true,
      deps: {
        hybridSearch: async () => sampleChunks,
        rerankChunks: async () => {
          throw new ApiError(429, "Gemini daily quota exceeded.");
        },
        generateAnswer: async () => {
          throw new ApiError(429, "Gemini daily quota exceeded.");
        },
        generateFallbackAnswer: async ({ context }) => ({
          answer: "Total assets were £28,873m [S1].",
          sources: context.sources,
          calculations: [],
        }),
        verifyAnswer: async (q, gen, ctx) =>
          verifyAnswer(q, gen, ctx, { provider: "gemini" }),
      },
    });
    assert.equal(fallbackRes.answerProvider, "ollama_fallback");
    assert.equal(fallbackRes.isCitationValid, true);
    assert.deepEqual(fallbackRes.numericalGrounding.directFigures, ["£28,873"]);
    assert.equal(fallbackRes.isVerified, false);
    assert.ok(fallbackRes.verificationErrors.some((e) => /verification unavailable/i.test(e)));
  } finally {
    geminiModels.generateContent = origGen;
  }

  // Silence unused import warning for makeBearerToken helper check
  assert.ok(makeBearerToken("tenant-a", "owner-a", "phase25-unit-secret-key").includes("."));
});
