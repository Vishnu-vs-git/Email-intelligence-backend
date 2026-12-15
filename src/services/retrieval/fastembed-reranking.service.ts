import { env } from "../../config/env.js";
import { ApiError } from "../../utils/api-error.js";
import {
  createAbortError,
  isAbortError,
  throwIfAborted,
} from "../../utils/abort.js";
import type { HybridSearchResult } from "./hybrid-search.service.js";
import type { RerankedResult } from "./reranking.service.js";

export interface FastEmbedRerankOptions {
  baseUrl?: string;
  timeoutMs?: number;
  fetchFn?: typeof fetch;
  signal?: AbortSignal;
}

interface SidecarRerankItem {
  id?: unknown;
  content?: unknown;
  score?: unknown;
  raw_score?: unknown;
  rank?: unknown;
}

interface SidecarRerankResponse {
  success?: unknown;
  model?: unknown;
  results?: unknown;
  duration_ms?: unknown;
}

export async function rerankWithFastEmbed(
  query: string,
  chunks: HybridSearchResult[],
  options: FastEmbedRerankOptions = {}
): Promise<RerankedResult[]> {
  if (!query.trim()) {
    throw new Error("Search query cannot be empty");
  }

  if (chunks.length === 0) {
    return [];
  }

  const baseUrl = (
    options.baseUrl ??
    process.env.LOCAL_RERANKER_URL ??
    env.localRerankerUrl
  )
    .trim()
    .replace(/\/+$/, "");

  const timeoutMs = Number(
    options.timeoutMs ??
      process.env.LOCAL_RERANKER_TIMEOUT_MS ??
      env.localRerankerTimeoutMs
  );
  const fetchFn = options.fetchFn ?? fetch;

  if (!baseUrl) {
    throw new ApiError(503, "LOCAL_RERANKER_URL is not configured.");
  }
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new ApiError(503, `Invalid LOCAL_RERANKER_TIMEOUT_MS: ${timeoutMs}`);
  }

  throwIfAborted(options.signal, "FastEmbed reranking canceled by client");

  const controller = new AbortController();
  let timedOut = false;
  const onParentAbort = () => {
    controller.abort(createAbortError("FastEmbed reranking canceled by client"));
  };
  if (options.signal) {
    options.signal.addEventListener("abort", onParentAbort, { once: true });
  }
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  let responseText = "";
  let status = 0;

  try {
    const resp = await fetchFn(`${baseUrl}/rerank`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        documents: chunks.map((chunk) => ({
          id: chunk.id,
          content: chunk.content,
        })),
        topK: chunks.length,
      }),
      signal: controller.signal,
    });
    status = resp.status;
    responseText = await resp.text();
  } catch (err) {
    if (options.signal?.aborted) {
      throw createAbortError("FastEmbed reranking canceled by client");
    }
    if (timedOut || isAbortError(err)) {
      throw new ApiError(
        503,
        `FastEmbed reranker timed out after ${timeoutMs}ms`
      );
    }
    const msg = err instanceof Error ? err.message : String(err);
    throw new ApiError(
      503,
      `Failed to connect to FastEmbed reranker at ${baseUrl}: ${msg}`
    );
  } finally {
    clearTimeout(timer);
    if (options.signal) {
      options.signal.removeEventListener("abort", onParentAbort);
    }
  }

  if (status < 200 || status >= 300) {
    throw new ApiError(
      503,
      `FastEmbed reranker returned HTTP ${status}: ${responseText.slice(0, 240)}`
    );
  }

  let parsed: SidecarRerankResponse;
  try {
    parsed = JSON.parse(responseText) as SidecarRerankResponse;
  } catch {
    throw new ApiError(503, "FastEmbed reranker returned invalid JSON.");
  }

  if (
    !parsed ||
    parsed.success !== true ||
    !Array.isArray(parsed.results) ||
    parsed.results.length !== chunks.length
  ) {
    throw new ApiError(503, "Invalid FastEmbed reranker response structure.");
  }

  const chunkById = new Map(chunks.map((c) => [c.id, c]));
  const seenIds = new Set<string>();
  const reranked: RerankedResult[] = [];

  for (const rawItem of parsed.results as SidecarRerankItem[]) {
    if (typeof rawItem?.id !== "string" || !rawItem.id.trim()) {
      throw new ApiError(503, "FastEmbed reranker returned missing chunk id.");
    }
    const id = rawItem.id;
    const originalChunk = chunkById.get(id);
    if (!originalChunk) {
      throw new ApiError(
        503,
        `FastEmbed reranker returned unknown chunk id: ${id}`
      );
    }
    if (seenIds.has(id)) {
      throw new ApiError(
        503,
        `FastEmbed reranker returned duplicate chunk id: ${id}`
      );
    }
    if (typeof rawItem.score !== "number" || !Number.isFinite(rawItem.score)) {
      throw new ApiError(
        503,
        `FastEmbed reranker returned invalid score for chunk id: ${id}`
      );
    }

    seenIds.add(id);
    // Spread original HybridSearchResult to preserve documentId, chunkId, pageNumber, table metadata, and provenance.
    reranked.push({
      ...originalChunk,
      relevanceScore: rawItem.score,
    });
  }

  reranked.sort((a, b) => {
    if (b.relevanceScore !== a.relevanceScore) {
      return b.relevanceScore - a.relevanceScore;
    }
    return b.rrfScore - a.rrfScore;
  });

  return reranked;
}
