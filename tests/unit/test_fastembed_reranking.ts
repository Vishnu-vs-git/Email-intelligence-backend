import test from "node:test";
import assert from "node:assert/strict";
import {
  rerankWithFastEmbed,
} from "../../src/services/retrieval/fastembed-reranking.service.js";
import {
  selectContextChunksWithSiblingTables,
  type RerankedResult,
} from "../../src/services/retrieval/reranking.service.js";
import {
  answerQuestion,
  resolveRerankProvider,
} from "../../src/services/ai/question-answering.service.js";
import type { HybridSearchResult } from "../../src/services/retrieval/hybrid-search.service.js";
import { ApiError } from "../../src/utils/api-error.js";

function makeChunk(
  overrides: Partial<HybridSearchResult> & { id: string }
): HybridSearchResult {
  const { id, ...rest } = overrides;
  return {
    id,
    documentId: "doc-fin-001",
    documentPageId: "page-144",
    documentName: "Financial.pdf",
    pageNumber: 144,
    contentType: "NARRATIVE",
    headingContext: "Overview",
    content: `Default narrative content for ${id}`,
    confidence: 95,
    rrfScore: 0.02,
    vectorRank: 1,
    keywordRank: 1,
    tableId: null,
    tableType: null,
    matchedMetrics: undefined,
    expansionSource: undefined,
    ...rest,
  };
}

test("resolveRerankProvider resolves fastembed default, aliases, and validates unknowns", () => {
  const original = process.env.RERANK_PROVIDER;
  try {
    delete process.env.RERANK_PROVIDER;
    assert.equal(resolveRerankProvider(undefined), "fastembed");
    assert.equal(resolveRerankProvider("fastembed"), "fastembed");
    assert.equal(resolveRerankProvider("local"), "fastembed");
    assert.equal(resolveRerankProvider("GEMINI"), "gemini");
    assert.equal(resolveRerankProvider("fallback"), "fallback");

    process.env.RERANK_PROVIDER = "local";
    assert.equal(resolveRerankProvider(), "fastembed");

    assert.throws(
      () => resolveRerankProvider("cohere"),
      (err) => err instanceof ApiError && err.statusCode === 500
    );
  } finally {
    if (original === undefined) {
      delete process.env.RERANK_PROVIDER;
    } else {
      process.env.RERANK_PROVIDER = original;
    }
  }
});

test("rerankWithFastEmbed handles narrative, financial, and long table chunks while preserving metadata", async () => {
  const longTableRows = Array.from(
    { length: 55 },
    (_, i) => `Row ${i + 1} | Line item ${i + 1} | 2025: ${1000 + i} | 2024: ${900 + i}`
  ).join("\n");

  const chunks: HybridSearchResult[] = [
    makeChunk({
      id: "narrative-1",
      pageNumber: 12,
      contentType: "NARRATIVE",
      headingContext: "Management Commentary",
      content: "General commentary on departmental performance.",
      rrfScore: 0.03,
    }),
    makeChunk({
      id: "table-long-1",
      pageNumber: 144,
      contentType: "FINANCIAL_TABLE",
      headingContext: "Consolidated Statement of Financial Position",
      content: `Table: Financial Position (55 rows)\n${longTableRows}`,
      tableId: "tbl-p144-1",
      tableType: "financial",
      matchedMetrics: ["total assets", "total liabilities"],
      expansionSource: "metric_keyword",
      confidence: 91,
      rrfScore: 0.025,
    }),
    makeChunk({
      id: "table-short-2",
      pageNumber: 144,
      contentType: "FINANCIAL_TABLE",
      headingContext: "Consolidated Statement of Financial Position",
      content: "Row 33 | Total taxpayers' equity | 2025: (163,470)",
      tableId: "tbl-p144-1",
      tableType: "financial",
      expansionSource: "sibling_table",
      confidence: 89,
      rrfScore: 0.02,
    }),
  ];

  let capturedUrl = "";
  let capturedBody: { query?: string; documents?: Array<{ id: string; content: string }>; topK?: number } = {};

  const mockFetch: typeof fetch = async (url, init) => {
    capturedUrl = String(url);
    capturedBody = JSON.parse(String(init?.body)) as typeof capturedBody;
    return new Response(
      JSON.stringify({
        success: true,
        model: "jinaai/jina-reranker-v1-turbo-en",
        duration_ms: 42.1,
        results: [
          { id: "table-short-2", content: chunks[2].content, score: 94.1234, raw_score: 2.773, rank: 1 },
          { id: "table-long-1", content: chunks[1].content, score: 88.5, raw_score: 2.041, rank: 2 },
          { id: "narrative-1", content: chunks[0].content, score: 12.25, raw_score: -1.969, rank: 3 },
        ],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };

  const results = await rerankWithFastEmbed(
    "What were total taxpayers' equity and total assets?",
    chunks,
    { baseUrl: "http://127.0.0.1:8001/", timeoutMs: 5000, fetchFn: mockFetch }
  );

  assert.equal(capturedUrl, "http://127.0.0.1:8001/rerank");
  assert.equal(capturedBody.documents?.length, 3);
  assert.equal(capturedBody.topK, 3);
  assert.deepEqual(
    results.map((r) => r.id),
    ["table-short-2", "table-long-1", "narrative-1"]
  );
  assert.deepEqual(
    results.map((r) => r.relevanceScore),
    [94.1234, 88.5, 12.25]
  );

  // Metadata and provenance preservation checks
  assert.equal(results[0].documentId, "doc-fin-001");
  assert.equal(results[0].documentName, "Financial.pdf");
  assert.equal(results[0].pageNumber, 144);
  assert.equal(results[0].tableId, "tbl-p144-1");
  assert.equal(results[0].tableType, "financial");
  assert.equal(results[0].expansionSource, "sibling_table");
  assert.equal(results[0].confidence, 89);

  assert.deepEqual(results[1].matchedMetrics, ["total assets", "total liabilities"]);
  assert.equal(results[1].expansionSource, "metric_keyword");
});

test("rerankWithFastEmbed rejects tampered, duplicate, incomplete, and HTTP-error responses", async () => {
  const chunks = [makeChunk({ id: "c1" }), makeChunk({ id: "c2" })];

  // Duplicate chunk id
  await assert.rejects(
    () =>
      rerankWithFastEmbed("test", chunks, {
        baseUrl: "http://127.0.0.1:8001",
        fetchFn: async () =>
          new Response(
            JSON.stringify({
              success: true,
              results: [
                { id: "c1", score: 80 },
                { id: "c1", score: 70 },
              ],
            }),
            { status: 200 }
          ),
      }),
    (err) => err instanceof ApiError && err.statusCode === 503 && /duplicate/i.test(err.message)
  );

  // Unknown chunk id
  await assert.rejects(
    () =>
      rerankWithFastEmbed("test", chunks, {
        baseUrl: "http://127.0.0.1:8001",
        fetchFn: async () =>
          new Response(
            JSON.stringify({
              success: true,
              results: [
                { id: "c1", score: 80 },
                { id: "unknown-id", score: 70 },
              ],
            }),
            { status: 200 }
          ),
      }),
    (err) => err instanceof ApiError && err.statusCode === 503 && /unknown/i.test(err.message)
  );

  // Non-finite score (null/NaN serialized as null)
  await assert.rejects(
    () =>
      rerankWithFastEmbed("test", chunks, {
        baseUrl: "http://127.0.0.1:8001",
        fetchFn: async () =>
          new Response(
            JSON.stringify({
              success: true,
              results: [
                { id: "c1", score: null },
                { id: "c2", score: 70 },
              ],
            }),
            { status: 200 }
          ),
      }),
    (err) => err instanceof ApiError && err.statusCode === 503 && /invalid score/i.test(err.message)
  );

  // Timeout (AbortError)
  await assert.rejects(
    () =>
      rerankWithFastEmbed("test", chunks, {
        baseUrl: "http://127.0.0.1:8001",
        timeoutMs: 25,
        fetchFn: async (_url, init) =>
          new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => {
              const abortErr = new Error("Aborted");
              abortErr.name = "AbortError";
              reject(abortErr);
            });
          }),
      }),
    (err) => err instanceof ApiError && err.statusCode === 503 && /timed out/i.test(err.message)
  );
});

test("selectContextChunksWithSiblingTables keeps companion financial table slices across top-5 cutoff", () => {
  const reranked: RerankedResult[] = [
    {
      ...makeChunk({
        id: "p144-assets",
        pageNumber: 144,
        contentType: "FINANCIAL_TABLE",
        tableId: "stmt-fp",
        tableType: "financial",
        rrfScore: 0.025,
      }),
      relevanceScore: 95,
    },
    { ...makeChunk({ id: "nar-1", pageNumber: 10, rrfScore: 0.02 }), relevanceScore: 80 },
    { ...makeChunk({ id: "nar-2", pageNumber: 11, rrfScore: 0.019 }), relevanceScore: 75 },
    { ...makeChunk({ id: "nar-3", pageNumber: 12, rrfScore: 0.018 }), relevanceScore: 70 },
    { ...makeChunk({ id: "nar-4", pageNumber: 13, rrfScore: 0.017 }), relevanceScore: 65 },
    {
      ...makeChunk({
        id: "nar-5",
        pageNumber: 14,
        rrfScore: 0.016,
      }),
      relevanceScore: 60,
    },
    {
      ...makeChunk({
        id: "p144-liabilities",
        pageNumber: 144,
        contentType: "FINANCIAL_TABLE",
        tableId: "stmt-fp",
        tableType: "financial",
        expansionSource: "sibling_table",
        rrfScore: 0.015,
      }),
      relevanceScore: 42,
    },
  ];

  const { selectedChunks, effectiveMaxChunks } =
    selectContextChunksWithSiblingTables(reranked, 5);

  assert.equal(effectiveMaxChunks, 6);
  assert.ok(selectedChunks.some((c) => c.id === "p144-assets"));
  assert.ok(
    selectedChunks.some((c) => c.id === "p144-liabilities"),
    "Lower-ranked sibling slice of the same table must not be discarded at top-5 cutoff"
  );
  assert.ok(
    !selectedChunks.some((c) => c.id === "nar-5"),
    "Unrelated lower-ranked narrative chunk should remain excluded"
  );
});

test("answerQuestion uses fastembed primary, preserves sibling slices, falls back on outage, and supports gemini override", async () => {
  const baseChunks: HybridSearchResult[] = [
    makeChunk({
      id: "t1",
      pageNumber: 144,
      contentType: "FINANCIAL_TABLE",
      tableId: "tbl-1",
      tableType: "financial",
      content: "Total assets: 28,873",
      rrfScore: 0.03,
    }),
    makeChunk({ id: "n1", pageNumber: 2, rrfScore: 0.028 }),
    makeChunk({ id: "n2", pageNumber: 3, rrfScore: 0.026 }),
    makeChunk({ id: "n3", pageNumber: 4, rrfScore: 0.024 }),
    makeChunk({ id: "n4", pageNumber: 5, rrfScore: 0.022 }),
    makeChunk({
      id: "t2-sibling",
      pageNumber: 144,
      contentType: "FINANCIAL_TABLE",
      tableId: "tbl-1",
      tableType: "financial",
      expansionSource: "sibling_table",
      content: "Total taxpayers' equity: (163,470)",
      rrfScore: 0.01,
    }),
  ];

  // 1. Primary fastembed path uses default 3-chunk budget + retains sibling slice (4 sources)
  const fastembedResult = await answerQuestion("Assets and equity?", {
    provider: "ollama",
    rerankProvider: "fastembed",
    deps: {
      hybridSearch: async () => baseChunks,
      rerankWithFastEmbed: async (_q, chunks) =>
        chunks.map((c, idx) => ({
          ...c,
          relevanceScore: idx === 5 ? 35 : 90 - idx * 5,
        })),
      generateOllamaAnswer: async () => ({
        answer: "Total assets were £28,873m [S1] and taxpayers' equity was £(163,470)m [S4].",
        insufficientEvidence: false,
      }),
      verifyAnswer: async (_q, gen, ctx) => ({
        answer: gen.answer,
        sources: ctx.sources,
        isVerified: true,
        isCitationValid: true,
        verificationErrors: [],
        verifiedCalculations: [],
        numericalGrounding: {
          directFigures: [],
          derivedFigures: [],
          ungroundedFigures: [],
        },
      }),
    },
  });

  assert.equal(fastembedResult.rerankingStrategy, "fastembed");
  assert.equal(fastembedResult.sources.length, 4);
  assert.equal(fastembedResult.sources[3].tableId, "tbl-1");
  assert.equal(fastembedResult.sources[3].pageNumber, 144);
  assert.equal(fastembedResult.sources[3].documentId, "doc-fin-001");

  // 2. Automatic fallback when FastEmbed sidecar is unavailable
  const fallbackResult = await answerQuestion("Assets and equity?", {
    provider: "ollama",
    rerankProvider: "fastembed",
    deps: {
      hybridSearch: async () => baseChunks,
      rerankWithFastEmbed: async () => {
        throw new ApiError(503, "connect ECONNREFUSED 127.0.0.1:8001");
      },
      generateOllamaAnswer: async () => ({
        answer: "Total assets were £28,873m [S1].",
        insufficientEvidence: false,
      }),
      verifyAnswer: async (_q, gen, ctx) => ({
        answer: gen.answer,
        sources: ctx.sources,
        isVerified: true,
        isCitationValid: true,
        verificationErrors: [],
        verifiedCalculations: [],
        numericalGrounding: {
          directFigures: [],
          derivedFigures: [],
          ungroundedFigures: [],
        },
      }),
    },
  });

  assert.equal(fallbackResult.rerankingStrategy, "fallback");
  assert.equal(fallbackResult.isVerified, true);

  // 3. Optional explicit Gemini provider works, and falls back cleanly on 429
  const geminiResult = await answerQuestion("Assets?", {
    provider: "ollama",
    rerankProvider: "gemini",
    deps: {
      hybridSearch: async () => baseChunks.slice(0, 2),
      rerankChunks: async (_q, chunks) =>
        chunks.map((c, idx) => ({ ...c, relevanceScore: 95 - idx * 10 })),
      generateOllamaAnswer: async () => ({
        answer: "Total assets were £28,873m [S1].",
        insufficientEvidence: false,
      }),
      verifyAnswer: async (_q, gen, ctx) => ({
        answer: gen.answer,
        sources: ctx.sources,
        isVerified: true,
        isCitationValid: true,
        verificationErrors: [],
        verifiedCalculations: [],
        numericalGrounding: {
          directFigures: [],
          derivedFigures: [],
          ungroundedFigures: [],
        },
      }),
    },
  });

  assert.equal(geminiResult.rerankingStrategy, "gemini");

  // 4. Optional Gemini 429 falls back cleanly to fallbackRerankChunks
  const geminiQuotaResult = await answerQuestion("Assets?", {
    provider: "ollama",
    rerankProvider: "gemini",
    deps: {
      hybridSearch: async () => baseChunks.slice(0, 2),
      rerankChunks: async () => {
        throw new ApiError(429, "Gemini quota exceeded");
      },
      generateOllamaAnswer: async () => ({
        answer: "Total assets were £28,873m [S1].",
        insufficientEvidence: false,
      }),
      verifyAnswer: async (_q, gen, ctx) => ({
        answer: gen.answer,
        sources: ctx.sources,
        isVerified: true,
        isCitationValid: true,
        verificationErrors: [],
        verifiedCalculations: [],
        numericalGrounding: {
          directFigures: [],
          derivedFigures: [],
          ungroundedFigures: [],
        },
      }),
    },
  });

  assert.equal(geminiQuotaResult.rerankingStrategy, "fallback");
});
