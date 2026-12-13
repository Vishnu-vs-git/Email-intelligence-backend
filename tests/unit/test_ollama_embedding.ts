import assert from "node:assert/strict";
import test from "node:test";

import { getGeminiClient } from "../../src/config/gemini.js";
import {
  applyNomicPrefix,
  generateOllamaEmbedding,
  generateOllamaEmbeddingsBatch,
  OllamaHttpError,
} from "../../src/services/embedding/ollama-embedding.service.js";
import {
  generateEmbedding,
  generateEmbeddingsBatch,
  getActiveEmbeddingProvider,
} from "../../src/services/embedding/embedding.service.js";

function makeVector(seed = 0.01, dims = 768): number[] {
  return Array.from({ length: dims }, (_, i) => Number(((i + 1) * seed).toFixed(6)));
}

test("applyNomicPrefix applies document and query prefixes without duplicates", () => {
  assert.equal(
    applyNomicPrefix("Consolidated statement of financial position", "RETRIEVAL_DOCUMENT"),
    "search_document: Consolidated statement of financial position"
  );
  assert.equal(
    applyNomicPrefix("What were total assets?", "RETRIEVAL_QUERY"),
    "search_query: What were total assets?"
  );

  // Already prefixed inputs must not receive duplicate prefixes
  assert.equal(
    applyNomicPrefix("search_document:   Already prefixed doc", "RETRIEVAL_DOCUMENT"),
    "search_document: Already prefixed doc"
  );
  assert.equal(
    applyNomicPrefix("search_query:   Already prefixed query", "RETRIEVAL_QUERY"),
    "search_query: Already prefixed query"
  );

  // Empty text is rejected
  assert.throws(() => applyNomicPrefix("   ", "RETRIEVAL_DOCUMENT"), /empty/i);
  assert.throws(() => applyNomicPrefix("search_document:   ", "RETRIEVAL_DOCUMENT"), /empty/i);
});

test("generateOllamaEmbedding and generateOllamaEmbeddingsBatch send /api/embed with truncate: false and batch splitting", async () => {
  const capturedBodies: Array<{ model: string; input: string[]; truncate: boolean }> = [];

  const mockFetch: typeof fetch = async (_url, init) => {
    const body = JSON.parse(String(init?.body)) as {
      model: string;
      input: string[];
      truncate: boolean;
    };
    capturedBodies.push(body);
    return new Response(
      JSON.stringify({
        model: body.model,
        embeddings: body.input.map((_, idx) => makeVector(0.001 * (idx + 1))),
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };

  const single = await generateOllamaEmbedding("Total net assets", "RETRIEVAL_QUERY", {
    fetchFn: mockFetch,
  });
  assert.equal(single.length, 768);
  assert.equal(capturedBodies[0].truncate, false);
  assert.deepEqual(capturedBodies[0].input, ["search_query: Total net assets"]);

  // 7 items with batchSize=5 -> 2 sequential HTTP calls (5 + 2)
  const batchOut = await generateOllamaEmbeddingsBatch(
    ["c1", "c2", "c3", "c4", "c5", "search_document: c6", "c7"],
    "RETRIEVAL_DOCUMENT",
    {
      batchSize: 5,
      fetchFn: mockFetch,
    }
  );

  assert.equal(batchOut.length, 7);
  assert.equal(capturedBodies.length, 3);
  assert.equal(capturedBodies[1].input.length, 5);
  assert.equal(capturedBodies[2].input.length, 2);
  assert.equal(capturedBodies[1].truncate, false);
  assert.equal(capturedBodies[2].input[0], "search_document: c6");
});

test("validates vector count, 768 dimensions, finite numbers, and malformed payloads", async () => {
  const countMismatchFetch: typeof fetch = async () =>
    new Response(
      JSON.stringify({ embeddings: [makeVector()] }),
      { status: 200 }
    );

  await assert.rejects(
    () =>
      generateOllamaEmbeddingsBatch(["a", "b"], "RETRIEVAL_DOCUMENT", {
        maxRetries: 0,
        fetchFn: countMismatchFetch,
      }),
    /Expected 2 embedding vector\(s\), received 1/
  );

  const wrongDimFetch: typeof fetch = async () =>
    new Response(
      JSON.stringify({ embeddings: [makeVector(0.01, 512)] }),
      { status: 200 }
    );

  await assert.rejects(
    () =>
      generateOllamaEmbedding("a", "RETRIEVAL_DOCUMENT", {
        maxRetries: 0,
        fetchFn: wrongDimFetch,
      }),
    /Expected 768 dimensions at index 0, received 512/
  );

  const nonFiniteFetch: typeof fetch = async () => {
    const vec: unknown[] = makeVector();
    vec[10] = null;
    return new Response(JSON.stringify({ embeddings: [vec] }), { status: 200 });
  };

  await assert.rejects(
    () =>
      generateOllamaEmbedding("a", "RETRIEVAL_DOCUMENT", {
        maxRetries: 0,
        fetchFn: nonFiniteFetch,
      }),
    /non-finite value/
  );

  const malformedJsonFetch: typeof fetch = async () =>
    new Response("not-json", { status: 200 });

  await assert.rejects(
    () =>
      generateOllamaEmbedding("a", "RETRIEVAL_DOCUMENT", {
        maxRetries: 0,
        fetchFn: malformedJsonFetch,
      }),
    /malformed JSON/i
  );

  await assert.rejects(
    () => generateOllamaEmbeddingsBatch([], "RETRIEVAL_DOCUMENT", { fetchFn: countMismatchFetch }),
    /batch cannot be empty/i
  );
});

test("timeout handling aborts slow Ollama requests cleanly", async () => {
  let calls = 0;
  const slowFetch: typeof fetch = async (_url, init) => {
    calls += 1;
    return new Promise<Response>((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => {
        const err = new Error("Aborted");
        err.name = "AbortError";
        reject(err);
      });
    });
  };

  await assert.rejects(
    () =>
      generateOllamaEmbedding("timeout test", "RETRIEVAL_DOCUMENT", {
        timeoutMs: 25,
        maxRetries: 1,
        retryDelayMs: 5,
        fetchFn: slowFetch,
      }),
    /timed out after 25ms/
  );
  assert.equal(calls, 2);
});

test("retries transient HTTP 5xx and network failures, does not retry HTTP 400", async () => {
  let transientCalls = 0;
  const flakyFetch: typeof fetch = async (_url, init) => {
    transientCalls += 1;
    if (transientCalls === 1) {
      throw new TypeError("fetch failed (ECONNRESET)");
    }
    if (transientCalls === 2) {
      return new Response("upstream error", { status: 503 });
    }
    const body = JSON.parse(String(init?.body)) as { input: string[] };
    return new Response(
      JSON.stringify({ embeddings: body.input.map(() => makeVector()) }),
      { status: 200 }
    );
  };

  const recovered = await generateOllamaEmbedding("retry test", "RETRIEVAL_DOCUMENT", {
    maxRetries: 2,
    retryDelayMs: 5,
    fetchFn: flakyFetch,
  });
  assert.equal(recovered.length, 768);
  assert.equal(transientCalls, 3);

  let badRequestCalls = 0;
  const http400Fetch: typeof fetch = async () => {
    badRequestCalls += 1;
    return new Response(JSON.stringify({ error: "input length exceeds context length" }), {
      status: 400,
    });
  };

  await assert.rejects(
    () =>
      generateOllamaEmbedding("oversized chunk", "RETRIEVAL_DOCUMENT", {
        maxRetries: 3,
        retryDelayMs: 5,
        fetchFn: http400Fetch,
      }),
    (err: unknown) => err instanceof OllamaHttpError && err.status === 400
  );
  assert.equal(badRequestCalls, 1);
});

test("embedding facade preserves Gemini compatibility and dispatches cleanly", async () => {
  const prevProvider = process.env.EMBEDDING_PROVIDER;
  const prevGeminiKey = process.env.GEMINI_API_KEY;
  delete process.env.EMBEDDING_PROVIDER;

  try {
    assert.equal(getActiveEmbeddingProvider(), "gemini");

    process.env.EMBEDDING_PROVIDER = "invalid-provider";
    assert.throws(() => getActiveEmbeddingProvider(), /Unsupported EMBEDDING_PROVIDER/);

    // Verify Gemini default compatibility using mocked client method
    process.env.EMBEDDING_PROVIDER = "gemini";
    process.env.GEMINI_API_KEY ||= "mock-unit-test-key";
    const models = getGeminiClient().models as unknown as {
      embedContent: (args: unknown) => Promise<{ embeddings: Array<{ values: number[] }> }>;
    };
    const origEmbedContent = models.embedContent;
    let geminiCalls = 0;
    models.embedContent = async () => {
      geminiCalls += 1;
      return { embeddings: [{ values: makeVector(0.02, 768) }] };
    };

    try {
      const single = await generateEmbedding("Gemini doc", "RETRIEVAL_DOCUMENT");
      assert.equal(single.length, 768);
      const batch = await generateEmbeddingsBatch(["g1", "g2"], "RETRIEVAL_DOCUMENT");
      assert.equal(batch.length, 2);
      assert.equal(geminiCalls, 3);
    } finally {
      models.embedContent = origEmbedContent;
    }

    // Verify dispatch to Ollama when EMBEDDING_PROVIDER=ollama
    process.env.EMBEDDING_PROVIDER = "ollama";
    let ollamaPayload: string[] = [];
    const vec = await generateEmbedding("Search balance sheet", "RETRIEVAL_QUERY", {
      fetchFn: async (_url, init) => {
        ollamaPayload = (JSON.parse(String(init?.body)) as { input: string[] }).input;
        return new Response(JSON.stringify({ embeddings: [makeVector()] }), {
          status: 200,
        });
      },
    });
    assert.equal(vec.length, 768);
    assert.deepEqual(ollamaPayload, ["search_query: Search balance sheet"]);
  } finally {
    if (prevProvider === undefined) {
      delete process.env.EMBEDDING_PROVIDER;
    } else {
      process.env.EMBEDDING_PROVIDER = prevProvider;
    }
    if (prevGeminiKey === undefined) {
      delete process.env.GEMINI_API_KEY;
    } else {
      process.env.GEMINI_API_KEY = prevGeminiKey;
    }
  }
});
