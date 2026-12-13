import { env } from "../../config/env.js";

export type EmbeddingTaskType = "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY";

export interface OllamaEmbeddingOptions {
  baseUrl?: string;
  model?: string;
  expectedDimensions?: number;
  batchSize?: number;
  timeoutMs?: number;
  maxRetries?: number;
  retryDelayMs?: number;
  fetchFn?: typeof fetch;
}

interface OllamaEmbedApiResponse {
  model?: unknown;
  embeddings?: unknown;
  total_duration?: unknown;
  load_duration?: unknown;
  prompt_eval_count?: unknown;
}

export class OllamaHttpError extends Error {
  readonly status: number;
  readonly retryable: boolean;

  constructor(status: number, message: string) {
    super(message);
    this.name = "OllamaHttpError";
    this.status = status;
    this.retryable = status >= 500 || status === 429;
  }
}

export function isOllamaContextLengthError(error: unknown): boolean {
  if (error instanceof OllamaHttpError && error.status === 400) {
    return /context\s*length|too\s+long|exceeds.*context|max.*tokens/i.test(
      error.message
    );
  }
  if (error instanceof Error) {
    return /input length exceeds the context length/i.test(error.message);
  }
  return false;
}

export function applyNomicPrefix(
  text: string,
  taskType: EmbeddingTaskType
): string {
  const trimmed = text.trim();
  if (!trimmed) {
    throw new Error("Text cannot be empty");
  }

  const targetPrefix =
    taskType === "RETRIEVAL_QUERY" ? "search_query:" : "search_document:";

  if (
    trimmed.startsWith("search_document:") ||
    trimmed.startsWith("search_query:")
  ) {
    // Preserve matching prefix without duplicating; strip mismatched prefix if present.
    if (trimmed.startsWith(targetPrefix)) {
      const rest = trimmed.slice(targetPrefix.length).trimStart();
      if (!rest) {
        throw new Error("Text cannot be empty");
      }
      return `${targetPrefix} ${rest}`;
    }
    const existingColon = trimmed.indexOf(":");
    const rest = trimmed.slice(existingColon + 1).trimStart();
    if (!rest) {
      throw new Error("Text cannot be empty");
    }
    return `${targetPrefix} ${rest}`;
  }

  return `${targetPrefix} ${trimmed}`;
}

function validateEmbeddingVectors(
  embeddings: unknown,
  expectedCount: number,
  expectedDimensions: number
): number[][] {
  if (!Array.isArray(embeddings)) {
    throw new Error("Ollama response is missing an embeddings array");
  }

  if (embeddings.length !== expectedCount) {
    throw new Error(
      `Expected ${expectedCount} embedding vector(s), received ${embeddings.length}`
    );
  }

  return embeddings.map((vector, idx) => {
    if (!Array.isArray(vector)) {
      throw new Error(`Embedding vector at index ${idx} is not an array`);
    }
    if (vector.length !== expectedDimensions) {
      throw new Error(
        `Expected ${expectedDimensions} dimensions at index ${idx}, received ${vector.length}`
      );
    }
    for (let j = 0; j < vector.length; j++) {
      const val = vector[j];
      if (typeof val !== "number" || !Number.isFinite(val)) {
        throw new Error(
          `Embedding vector at index ${idx} contains non-finite value at position ${j}`
        );
      }
    }
    return vector as number[];
  });
}

function isRetryableOllamaError(error: unknown): boolean {
  if (error instanceof OllamaHttpError) {
    return error.retryable;
  }
  if (error instanceof Error) {
    if (error.name === "AbortError" || error.name === "TimeoutError") {
      return true;
    }
    const causeMsg =
      "cause" in error && error.cause instanceof Error ? error.cause.message : "";
    const fullMsg = `${error.message} ${causeMsg}`;
    if (
      /fetch failed|ECONNRESET|ECONNREFUSED|ETIMEDOUT|EAI_AGAIN|ENOTFOUND|UND_ERR|socket hang up|timed out|aborted/i.test(
        fullMsg
      )
    ) {
      return true;
    }
  }
  return false;
}

async function requestOllamaEmbedWithRetry(
  inputs: string[],
  config: {
    baseUrl: string;
    model: string;
    expectedDimensions: number;
    timeoutMs: number;
    maxRetries: number;
    retryDelayMs: number;
    fetchFn: typeof fetch;
  }
): Promise<number[][]> {
  const endpoint = `${config.baseUrl.replace(/\/+$/, "")}/api/embed`;
  const totalAttempts = Math.max(1, config.maxRetries + 1);

  for (let attempt = 1; attempt <= totalAttempts; attempt++) {
    const controller = new AbortController();
    const timeoutHandle = setTimeout(() => controller.abort(), config.timeoutMs);

    try {
      const response = await config.fetchFn(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: config.model,
          input: inputs,
          truncate: false,
        }),
        signal: controller.signal,
      });

      if (!response.ok) {
        const bodyText = await response.text().catch(() => "");
        const summary = bodyText.slice(0, 300).trim();
        throw new OllamaHttpError(
          response.status,
          `Ollama /api/embed failed with HTTP ${response.status}${
            summary ? `: ${summary}` : ""
          }`
        );
      }

      let payload: OllamaEmbedApiResponse;
      try {
        payload = (await response.json()) as OllamaEmbedApiResponse;
      } catch (parseErr) {
        throw new Error(
          `Ollama /api/embed returned malformed JSON: ${
            parseErr instanceof Error ? parseErr.message : String(parseErr)
          }`
        );
      }

      if (!payload || typeof payload !== "object") {
        throw new Error("Ollama /api/embed returned an empty payload");
      }

      return validateEmbeddingVectors(
        payload.embeddings,
        inputs.length,
        config.expectedDimensions
      );
    } catch (error) {
      const normalizedError =
        error instanceof Error && error.name === "AbortError"
          ? new Error(
              `Ollama /api/embed request timed out after ${config.timeoutMs}ms`
            )
          : error;

      const retryable = isRetryableOllamaError(error);
      if (!retryable || attempt === totalAttempts) {
        console.error(
          `Ollama embedding error (attempt ${attempt}/${totalAttempts}, model=${config.model}, batch=${inputs.length}):`,
          normalizedError instanceof Error
            ? normalizedError.message
            : String(normalizedError)
        );
        throw normalizedError;
      }

      const waitMs = config.retryDelayMs * Math.pow(2, attempt - 1);
      console.warn(
        `Ollama embedding retry ${attempt}/${totalAttempts - 1} in ${waitMs}ms:`,
        normalizedError instanceof Error
          ? normalizedError.message
          : String(normalizedError)
      );
      await new Promise((resolve) => setTimeout(resolve, waitMs));
    } finally {
      clearTimeout(timeoutHandle);
    }
  }

  throw new Error("Ollama embedding failed after retries");
}

function resolveOllamaConfig(options: OllamaEmbeddingOptions = {}) {
  const baseUrl = (
    options.baseUrl ??
    process.env.OLLAMA_URL ??
    env.ollamaUrl
  ).trim();
  const model = (
    options.model ??
    process.env.OLLAMA_EMBEDDING_MODEL ??
    env.ollamaEmbeddingModel
  ).trim();
  const expectedDimensions = Number(
    options.expectedDimensions ??
      process.env.OLLAMA_EMBEDDING_DIMENSIONS ??
      env.ollamaEmbeddingDimensions
  );
  const batchSize = Number(
    options.batchSize ??
      process.env.OLLAMA_EMBEDDING_BATCH_SIZE ??
      env.ollamaEmbeddingBatchSize
  );
  const timeoutMs = Number(
    options.timeoutMs ??
      process.env.OLLAMA_EMBEDDING_TIMEOUT_MS ??
      env.ollamaEmbeddingTimeoutMs
  );
  const maxRetries = options.maxRetries ?? 2;
  const retryDelayMs = options.retryDelayMs ?? 1000;
  const fetchFn = options.fetchFn ?? fetch;

  if (!baseUrl) {
    throw new Error("OLLAMA_URL cannot be empty");
  }
  if (!model) {
    throw new Error("OLLAMA_EMBEDDING_MODEL cannot be empty");
  }
  if (!Number.isInteger(expectedDimensions) || expectedDimensions <= 0) {
    throw new Error(
      `Invalid OLLAMA_EMBEDDING_DIMENSIONS: ${expectedDimensions}`
    );
  }
  if (!Number.isInteger(batchSize) || batchSize <= 0) {
    throw new Error(`Invalid OLLAMA_EMBEDDING_BATCH_SIZE: ${batchSize}`);
  }
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new Error(`Invalid OLLAMA_EMBEDDING_TIMEOUT_MS: ${timeoutMs}`);
  }

  return {
    baseUrl,
    model,
    expectedDimensions,
    batchSize,
    timeoutMs,
    maxRetries,
    retryDelayMs,
    fetchFn,
  };
}

export async function generateOllamaEmbeddingsBatch(
  texts: string[],
  taskType: EmbeddingTaskType,
  options: OllamaEmbeddingOptions = {}
): Promise<number[][]> {
  if (!Array.isArray(texts) || texts.length === 0) {
    throw new Error("Texts batch cannot be empty");
  }

  const config = resolveOllamaConfig(options);
  const prefixedInputs = texts.map((text) => applyNomicPrefix(text, taskType));

  const allEmbeddings: number[][] = [];
  for (let i = 0; i < prefixedInputs.length; i += config.batchSize) {
    const batch = prefixedInputs.slice(i, i + config.batchSize);
    const batchVectors = await requestOllamaEmbedWithRetry(batch, config);
    allEmbeddings.push(...batchVectors);
  }

  return allEmbeddings;
}

export async function generateOllamaEmbedding(
  text: string,
  taskType: EmbeddingTaskType,
  options: OllamaEmbeddingOptions = {}
): Promise<number[]> {
  const [embedding] = await generateOllamaEmbeddingsBatch(
    [text],
    taskType,
    options
  );
  return embedding;
}
