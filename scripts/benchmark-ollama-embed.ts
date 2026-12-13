import "dotenv/config";
import os from "node:os";
import { performance } from "node:perf_hooks";
import prisma from "../src/config/database.js";

const OLLAMA_URL = process.env.OLLAMA_URL || "http://localhost:11434";
const OLLAMA_MODEL = process.env.OLLAMA_EMBED_MODEL || "nomic-embed-text";
const EXPECTED_DIMENSIONS = 768;
const TARGET_DOCUMENT_ID = "f292a509-2189-4166-8320-660ba9e46a6d";
const BATCH_SIZES = [5, 10, 20] as const;

interface ChunkRow {
  id: string;
  chunkIndex: number;
  contentType: string;
  content: string;
  tokenCount: number | null;
  pageNumber: number;
}

interface OllamaEmbedResponse {
  model: string;
  embeddings: number[][];
  total_duration?: number;
  load_duration?: number;
  prompt_eval_count?: number;
}

interface OllamaPsResponse {
  models?: Array<{
    name: string;
    model: string;
    size: number;
    size_vram: number;
    context_length?: number;
  }>;
}

interface BatchRunResult {
  batchSize: number;
  totalBatches: number;
  chunksRequested: number;
  chunksSucceeded: number;
  failedRequests: number;
  failedChunks: number;
  totalTimeMs: number;
  avgTimePerChunkMs: number;
  chunksPerSecond: number;
  avgBatchTimeMs: number;
  ollamaLoadTimeMs: number;
  ollamaTotalDurationMs: number;
  promptEvalCount: number;
  observedDimensions: number[];
  invalidVectors: number;
  errors: string[];
  rssMbAfter: number;
  heapUsedMbAfter: number;
  ollamaPsAfter: OllamaPsResponse["models"];
}

function sampleEvenly<T>(items: T[], count: number): T[] {
  if (count <= 0 || items.length === 0) return [];
  if (items.length <= count) return [...items];
  const result: T[] = [];
  for (let i = 0; i < count; i++) {
    const idx = Math.floor((i * items.length) / count);
    result.push(items[idx]);
  }
  return result;
}

function selectRepresentativeChunks(allChunks: ChunkRow[], targetTotal = 100): ChunkRow[] {
  const byType = new Map<string, ChunkRow[]>();
  for (const chunk of allChunks) {
    const list = byType.get(chunk.contentType) ?? [];
    list.push(chunk);
    byType.set(chunk.contentType, list);
  }

  // Stratified quotas preserving majority NARRATIVE while covering tables, images, and charts.
  const desiredQuotas: Array<[string, number]> = [
    ["NARRATIVE", 75],
    ["FINANCIAL_TABLE", 12],
    ["IMAGE", 8],
    ["CHART", 5],
  ];

  const selected: ChunkRow[] = [];
  const selectedIds = new Set<string>();

  for (const [type, quota] of desiredQuotas) {
    const pool = byType.get(type) ?? [];
    const picked = sampleEvenly(pool, quota);
    for (const chunk of picked) {
      if (!selectedIds.has(chunk.id)) {
        selected.push(chunk);
        selectedIds.add(chunk.id);
      }
    }
  }

  // Top up deterministically from any remaining chunks if a category had fewer rows than quota.
  if (selected.length < targetTotal) {
    const remaining = allChunks.filter((c) => !selectedIds.has(c.id));
    const fill = sampleEvenly(remaining, targetTotal - selected.length);
    for (const chunk of fill) {
      selected.push(chunk);
      selectedIds.add(chunk.id);
    }
  }

  return selected.sort((a, b) =>
    a.pageNumber !== b.pageNumber ? a.pageNumber - b.pageNumber : a.chunkIndex - b.chunkIndex
  );
}

async function fetchOllamaPs(): Promise<OllamaPsResponse["models"]> {
  try {
    const res = await fetch(`${OLLAMA_URL}/api/ps`);
    if (!res.ok) return [];
    const data = (await res.json()) as OllamaPsResponse;
    return data.models ?? [];
  } catch {
    return [];
  }
}

async function callOllamaEmbed(inputs: string[]): Promise<OllamaEmbedResponse> {
  const res = await fetch(`${OLLAMA_URL}/api/embed`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: OLLAMA_MODEL,
      input: inputs,
    }),
  });

  if (!res.ok) {
    const bodyText = await res.text().catch(() => "");
    throw new Error(`HTTP ${res.status} ${res.statusText}: ${bodyText}`);
  }

  return (await res.json()) as OllamaEmbedResponse;
}

function summarizeLengths(chunks: ChunkRow[]) {
  const charLengths = chunks.map((c) => c.content.length).sort((a, b) => a - b);
  const sum = charLengths.reduce((acc, n) => acc + n, 0);
  const p95Index = Math.min(charLengths.length - 1, Math.floor(charLengths.length * 0.95));
  const over6000Chars = charLengths.filter((n) => n > 6000).length;
  const over8000Chars = charLengths.filter((n) => n > 8000).length;
  return {
    count: chunks.length,
    minChars: charLengths[0] ?? 0,
    avgChars: charLengths.length ? Math.round(sum / charLengths.length) : 0,
    p95Chars: charLengths[p95Index] ?? 0,
    maxChars: charLengths[charLengths.length - 1] ?? 0,
    over6000Chars,
    over8000Chars,
  };
}

async function benchmarkBatchSize(
  preparedInputs: string[],
  batchSize: number
): Promise<BatchRunResult> {
  const totalBatches = Math.ceil(preparedInputs.length / batchSize);
  let chunksSucceeded = 0;
  let failedRequests = 0;
  let failedChunks = 0;
  let ollamaLoadNs = 0;
  let ollamaTotalNs = 0;
  let promptEvalCount = 0;
  let invalidVectors = 0;
  const dims = new Set<number>();
  const errors: string[] = [];

  const startMs = performance.now();

  for (let i = 0; i < preparedInputs.length; i += batchSize) {
    const batch = preparedInputs.slice(i, i + batchSize);
    try {
      const data = await callOllamaEmbed(batch);
      ollamaLoadNs += data.load_duration ?? 0;
      ollamaTotalNs += data.total_duration ?? 0;
      promptEvalCount += data.prompt_eval_count ?? 0;

      if (!Array.isArray(data.embeddings) || data.embeddings.length !== batch.length) {
        failedRequests += 1;
        failedChunks += batch.length;
        errors.push(
          `Batch ${Math.floor(i / batchSize) + 1}: expected ${batch.length} embeddings, got ${
            Array.isArray(data.embeddings) ? data.embeddings.length : 0
          }`
        );
        continue;
      }

      for (const vec of data.embeddings) {
        dims.add(vec.length);
        const valid =
          vec.length === EXPECTED_DIMENSIONS &&
          vec.every((v) => typeof v === "number" && Number.isFinite(v));
        if (!valid) {
          invalidVectors += 1;
          failedChunks += 1;
        } else {
          chunksSucceeded += 1;
        }
      }
    } catch (error) {
      failedRequests += 1;
      failedChunks += batch.length;
      errors.push(
        `Batch ${Math.floor(i / batchSize) + 1}: ${
          error instanceof Error ? error.message : String(error)
        }`
      );
    }
  }

  const totalTimeMs = performance.now() - startMs;
  const mem = process.memoryUsage();
  const ollamaPsAfter = await fetchOllamaPs();

  return {
    batchSize,
    totalBatches,
    chunksRequested: preparedInputs.length,
    chunksSucceeded,
    failedRequests,
    failedChunks,
    totalTimeMs,
    avgTimePerChunkMs: preparedInputs.length > 0 ? totalTimeMs / preparedInputs.length : 0,
    chunksPerSecond: totalTimeMs > 0 ? (chunksSucceeded / totalTimeMs) * 1000 : 0,
    avgBatchTimeMs: totalBatches > 0 ? totalTimeMs / totalBatches : 0,
    ollamaLoadTimeMs: ollamaLoadNs / 1e6,
    ollamaTotalDurationMs: ollamaTotalNs / 1e6,
    promptEvalCount,
    observedDimensions: Array.from(dims),
    invalidVectors,
    errors,
    rssMbAfter: Math.round((mem.rss / 1024 / 1024) * 100) / 100,
    heapUsedMbAfter: Math.round((mem.heapUsed / 1024 / 1024) * 100) / 100,
    ollamaPsAfter,
  };
}

async function main() {
  // 1. Read-only lookup of Financial.pdf chunks in PostgreSQL
  const doc =
    (await prisma.document.findUnique({
      where: { id: TARGET_DOCUMENT_ID },
      select: { id: true, originalName: true, pageCount: true, status: true },
    })) ??
    (await prisma.document.findFirst({
      where: { originalName: "Financial.pdf" },
      select: { id: true, originalName: true, pageCount: true, status: true },
    }));

  if (!doc) {
    throw new Error("Financial.pdf document not found in PostgreSQL.");
  }

  const rawChunks = await prisma.documentChunk.findMany({
    where: { documentPage: { documentId: doc.id } },
    select: {
      id: true,
      chunkIndex: true,
      contentType: true,
      content: true,
      tokenCount: true,
      documentPage: { select: { pageNumber: true } },
    },
    orderBy: [{ documentPage: { pageNumber: "asc" } }, { chunkIndex: "asc" }],
  });

  const allChunks: ChunkRow[] = rawChunks.map((c) => ({
    id: c.id,
    chunkIndex: c.chunkIndex,
    contentType: c.contentType,
    content: c.content,
    tokenCount: c.tokenCount,
    pageNumber: c.documentPage.pageNumber,
  }));

  const selectedChunks = selectRepresentativeChunks(allChunks, 100);
  const preparedInputs = selectedChunks.map((c) => `search_document: ${c.content}`);

  const typeDistributionAll: Record<string, number> = {};
  for (const c of allChunks) {
    typeDistributionAll[c.contentType] = (typeDistributionAll[c.contentType] ?? 0) + 1;
  }

  const typeDistributionSample: Record<string, number> = {};
  for (const c of selectedChunks) {
    typeDistributionSample[c.contentType] = (typeDistributionSample[c.contentType] ?? 0) + 1;
  }

  const cpus = os.cpus();
  const sysInfoBefore = {
    platform: os.platform(),
    arch: os.arch(),
    cpuModel: cpus[0]?.model ?? "unknown",
    cpuCores: cpus.length,
    totalRamGb: Math.round((os.totalmem() / 1024 / 1024 / 1024) * 100) / 100,
    freeRamGbBefore: Math.round((os.freemem() / 1024 / 1024 / 1024) * 100) / 100,
    ollamaUrl: OLLAMA_URL,
    ollamaModel: OLLAMA_MODEL,
  };

  // 2. Check Ollama tags and model metadata
  const tagsRes = await fetch(`${OLLAMA_URL}/api/tags`);
  if (!tagsRes.ok) {
    throw new Error(`Failed to reach Ollama at ${OLLAMA_URL}/api/tags: HTTP ${tagsRes.status}`);
  }
  const tagsJson = (await tagsRes.json()) as {
    models?: Array<{
      name: string;
      size: number;
      details?: Record<string, unknown>;
    }>;
  };
  const modelMeta = tagsJson.models?.find(
    (m) => m.name === OLLAMA_MODEL || m.name === `${OLLAMA_MODEL}:latest`
  );

  // 3. Warm-up single request (isolates cold model load time before sequential batch benchmark)
  const warmupStart = performance.now();
  const warmupData = await callOllamaEmbed([preparedInputs[0]]);
  const warmupMs = performance.now() - warmupStart;
  const warmupResult = {
    wallTimeMs: Math.round(warmupMs * 100) / 100,
    ollamaLoadDurationMs: Math.round(((warmupData.load_duration ?? 0) / 1e6) * 100) / 100,
    ollamaTotalDurationMs: Math.round(((warmupData.total_duration ?? 0) / 1e6) * 100) / 100,
    dimensions: warmupData.embeddings?.[0]?.length ?? 0,
    ollamaPsAfterWarmup: await fetchOllamaPs(),
  };

  // 4. Sequential batch benchmark across batch sizes 5, 10, 20
  const batchResults: BatchRunResult[] = [];
  for (const batchSize of BATCH_SIZES) {
    const result = await benchmarkBatchSize(preparedInputs, batchSize);
    batchResults.push(result);
  }

  const freeRamGbAfter = Math.round((os.freemem() / 1024 / 1024 / 1024) * 100) / 100;

  const output = {
    document: doc,
    system: {
      ...sysInfoBefore,
      freeRamGbAfter,
      modelMetadata: modelMeta ?? null,
    },
    dataset: {
      totalChunksInDb: allChunks.length,
      allTypeDistribution: typeDistributionAll,
      allLengthStats: summarizeLengths(allChunks),
      sampleCount: selectedChunks.length,
      sampleTypeDistribution: typeDistributionSample,
      sampleLengthStats: summarizeLengths(selectedChunks),
      prefixUsed: "search_document: ",
    },
    warmup: warmupResult,
    benchmarks: batchResults.map((r) => ({
      ...r,
      totalTimeMs: Math.round(r.totalTimeMs * 100) / 100,
      avgTimePerChunkMs: Math.round(r.avgTimePerChunkMs * 100) / 100,
      chunksPerSecond: Math.round(r.chunksPerSecond * 100) / 100,
      avgBatchTimeMs: Math.round(r.avgBatchTimeMs * 100) / 100,
      ollamaLoadTimeMs: Math.round(r.ollamaLoadTimeMs * 100) / 100,
      ollamaTotalDurationMs: Math.round(r.ollamaTotalDurationMs * 100) / 100,
      estimatedFull1059TimeSec:
        r.chunksPerSecond > 0
          ? Math.round((allChunks.length / r.chunksPerSecond) * 100) / 100
          : null,
    })),
  };

  console.log(JSON.stringify(output, null, 2));
}

main()
  .catch((err) => {
    console.error("Benchmark failed:", err);
    process.exitCode = 1;
  })
  .finally(async () => {
    await prisma.$disconnect();
  });
