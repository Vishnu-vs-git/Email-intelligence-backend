import assert from "node:assert/strict";
import test from "node:test";

import {
  rerankWithOllama,
  type OllamaRerankDocumentInput,
} from "../../src/services/ai/ollama-reranking.service.js";

const DOCS: OllamaRerankDocumentInput[] = [
  { id: "D1", content: "Total assets were £28,873 million." },
  { id: "D2", content: "Current assets were £9,621 million." },
  { id: "D3", content: "Department employed 500 people." },
];

test("rerankWithOllama preserves IDs/content, sorts descending, and enforces topK", async () => {
  const out = await rerankWithOllama({
    query: "Total assets",
    documents: DOCS,
    topK: 2,
    fetchFn: async () =>
      new Response(
        JSON.stringify({
          total_duration: 1_250_000_000,
          load_duration: 250_000_000,
          message: {
            content: JSON.stringify({
              results: [
                { id: "D3", score: 5, rank: 3 },
                { id: "D1", score: 96, rank: 1 },
                { id: "D2", score: 72, rank: 2 },
              ],
            }),
          },
        }),
        { status: 200 }
      ),
  });

  assert.equal(out.success, true);
  assert.equal(out.results.length, 2);
  assert.deepEqual(
    out.results.map((r) => ({ id: r.id, score: r.score, rank: r.rank })),
    [
      { id: "D1", score: 96, rank: 1 },
      { id: "D2", score: 72, rank: 2 },
    ]
  );
  assert.equal(out.results[0].content, "Total assets were £28,873 million.");
});

test("rerankWithOllama rejects duplicate, unknown, missing IDs, non-integer scores, malformed JSON, and timeouts", async () => {
  const makeResp = (results: unknown) => async () =>
    new Response(
      JSON.stringify({ message: { content: JSON.stringify({ results }) } }),
      { status: 200 }
    );

  // Duplicate ID
  await assert.rejects(
    () =>
      rerankWithOllama({
        query: "Total assets",
        documents: DOCS,
        fetchFn: makeResp([
          { id: "D1", score: 90, rank: 1 },
          { id: "D1", score: 80, rank: 2 },
          { id: "D2", score: 70, rank: 3 },
        ]),
      }),
    /Duplicate document id/
  );

  // Unknown ID
  await assert.rejects(
    () =>
      rerankWithOllama({
        query: "Total assets",
        documents: DOCS,
        fetchFn: makeResp([
          { id: "D1", score: 90, rank: 1 },
          { id: "D2", score: 80, rank: 2 },
          { id: "D99", score: 70, rank: 3 },
        ]),
      }),
    /Unknown document id/
  );

  // Float or out-of-range score
  await assert.rejects(
    () =>
      rerankWithOllama({
        query: "Total assets",
        documents: DOCS,
        fetchFn: makeResp([
          { id: "D1", score: 95.5, rank: 1 },
          { id: "D2", score: 70, rank: 2 },
          { id: "D3", score: 10, rank: 3 },
        ]),
      }),
    /expected integer 0\.\.100/
  );

  // Malformed JSON
  await assert.rejects(
    () =>
      rerankWithOllama({
        query: "Total assets",
        documents: DOCS,
        fetchFn: async () =>
          new Response(JSON.stringify({ message: { content: "{bad json" } }), {
            status: 200,
          }),
      }),
    /malformed reranking JSON/
  );

  // Timeout abort
  await assert.rejects(
    () =>
      rerankWithOllama({
        query: "Total assets",
        documents: DOCS,
        timeoutMs: 25,
        fetchFn: async (_url, init) =>
          new Promise<Response>((_res, reject) => {
            init?.signal?.addEventListener("abort", () => {
              const err = new Error("Aborted");
              err.name = "AbortError";
              reject(err);
            });
          }),
      }),
    /timed out after 25ms/
  );
});
