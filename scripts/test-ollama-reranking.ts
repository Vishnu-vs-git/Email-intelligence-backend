import "dotenv/config";
import assert from "node:assert/strict";
import os from "node:os";
import { performance } from "node:perf_hooks";
import {
  rerankWithOllama,
  type OllamaRerankDocumentInput,
} from "../src/services/ai/ollama-reranking.service.js";

const BASE_URL = (
  process.env.OLLAMA_BASE_URL ||
  process.env.OLLAMA_URL ||
  "http://localhost:11434"
).replace(/\/+$/, "");

const MODEL = process.env.OLLAMA_RERANK_MODEL || "qwen2.5:3b";

const QUESTION =
  "What were the total assets of the Departmental Group as at 31 March 2025?";

// Synthetic test examples (not actual Financial.pdf evidence).
const SYNTHETIC_DOCUMENTS: OllamaRerankDocumentInput[] = [
  {
    id: "D1",
    content: "Total assets were £28,873 million as at 31 March 2025.",
  },
  {
    id: "D2",
    content: "Current assets were £9,621 million as at 31 March 2025.",
  },
  {
    id: "D3",
    content: "Total current liabilities were £181,784 million.",
  },
  {
    id: "D4",
    content: "The department employed 500 people.",
  },
  {
    id: "D5",
    content:
      "Financial statements were prepared for the year ending 31 March 2025.",
  },
];

async function fetchOllamaPs() {
  try {
    const res = await fetch(`${BASE_URL}/api/ps`);
    if (!res.ok) return [];
    const json = (await res.json()) as { models?: unknown[] };
    return json.models ?? [];
  } catch {
    return [];
  }
}

async function main() {
  const freeRamBeforeGb = Math.round((os.freemem() / 1024 / 1024 / 1024) * 100) / 100;
  const totalRamGb = Math.round((os.totalmem() / 1024 / 1024 / 1024) * 100) / 100;

  const t0 = performance.now();
  const output = await rerankWithOllama({
    query: QUESTION,
    documents: SYNTHETIC_DOCUMENTS,
    topK: 5,
    baseUrl: BASE_URL,
    model: MODEL,
  });
  const totalScriptMs = Math.round((performance.now() - t0) * 100) / 100;

  const freeRamAfterGb = Math.round((os.freemem() / 1024 / 1024 / 1024) * 100) / 100;
  const ollamaPs = await fetchOllamaPs();

  console.log("Question:", QUESTION);
  console.log("Model:", output.model);
  console.log("Model total_duration (ms):", output.modelDurationMs);
  console.log("Model load_duration (ms):", output.loadDurationMs);
  console.log("Service call duration (ms):", output.totalDurationMs);
  console.log("Total script execution time (ms):", totalScriptMs);
  console.log("\nRanked results:");
  for (const r of output.results) {
    console.log(
      `  Rank ${r.rank} | Score: ${r.score} | ID: ${r.id} | Content: ${r.content}`
    );
  }

  // Assertions
  const expectedMap = new Map(SYNTHETIC_DOCUMENTS.map((d) => [d.id, d.content]));
  const returnedIds = output.results.map((r) => r.id);

  assert.equal(output.results.length, 5, "Expected all 5 synthetic documents back");
  assert.equal(new Set(returnedIds).size, 5, "Duplicate IDs detected in results");
  assert.deepEqual(
    new Set(returnedIds),
    new Set(expectedMap.keys()),
    "All five original IDs must be preserved"
  );

  for (let i = 0; i < output.results.length; i++) {
    const item = output.results[i];
    assert.equal(item.content, expectedMap.get(item.id), `Content modified for ${item.id}`);
    assert.ok(
      Number.isInteger(item.score) && item.score >= 0 && item.score <= 100,
      `Invalid score for ${item.id}: ${item.score}`
    );
    assert.equal(item.rank, i + 1, `Expected canonical rank ${i + 1}`);
    if (i > 0) {
      assert.ok(
        output.results[i - 1].score >= item.score,
        "Results must be sorted in descending score order"
      );
    }
  }

  const rankOf = (id: string) =>
    output.results.find((r) => r.id === id)?.rank ?? Number.MAX_SAFE_INTEGER;
  assert.ok(
    rankOf("D1") < rankOf("D4") && rankOf("D1") < rankOf("D5"),
    `Expected Total assets (D1) ranked above unrelated content (D4, D5); got D1=${rankOf("D1")}, D4=${rankOf("D4")}, D5=${rankOf("D5")}`
  );

  console.log("\nMemory & Runtime Snapshot:", JSON.stringify({
    totalRamGb,
    freeRamBeforeGb,
    freeRamAfterGb,
    ollamaPs,
  }, null, 2));
  console.log("\nAll standalone Ollama reranking assertions PASSED.");
}

main().catch((err) => {
  console.error("Ollama reranking test failed:", err);
  process.exit(1);
});
