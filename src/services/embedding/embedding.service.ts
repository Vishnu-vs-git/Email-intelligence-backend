import { env } from "../../config/env.js";
import { getGeminiClient } from "../../config/gemini.js";
import {
  generateOllamaEmbedding,
  generateOllamaEmbeddingsBatch,
  type EmbeddingTaskType,
  type OllamaEmbeddingOptions,
} from "./ollama-embedding.service.js";

export type { EmbeddingTaskType, OllamaEmbeddingOptions };
export type EmbeddingProvider = "gemini" | "ollama";

export interface EmbeddingGenerationOptions extends OllamaEmbeddingOptions {
  provider?: EmbeddingProvider;
}

const EMBEDDING_MODEL =
  process.env.GEMINI_EMBEDDING_MODEL || "gemini-embedding-001";

const EMBEDDING_DIMENSIONS = Number(
  process.env.GEMINI_EMBEDDING_DIMENSIONS || 768
);

export function getActiveEmbeddingProvider(
  override?: string
): EmbeddingProvider {
  const raw = (
    override ??
    process.env.EMBEDDING_PROVIDER ??
    env.embeddingProvider ??
    "gemini"
  )
    .trim()
    .toLowerCase();

  if (raw === "gemini" || raw === "ollama") {
    return raw;
  }

  throw new Error(
    `Unsupported EMBEDDING_PROVIDER "${raw}". Expected "gemini" or "ollama".`
  );
}

export async function generateGeminiEmbedding(
  text: string,
  taskType: EmbeddingTaskType
): Promise<number[]> {
  if (!text.trim()) {
    throw new Error("Text cannot be empty");
  }

  const ai = getGeminiClient();
  const maxAttempts = 4;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const response = await ai.models.embedContent({
        model: EMBEDDING_MODEL,
        contents: text,
        config: {
          taskType,
          outputDimensionality: EMBEDDING_DIMENSIONS,
        },
      });

      const embedding = response.embeddings?.[0]?.values;

      if (!embedding || embedding.length !== EMBEDDING_DIMENSIONS) {
        throw new Error("Gemini returned an invalid embedding");
      }

      return embedding;
    } catch (error) {
      const status =
        typeof error === "object" && error !== null && "status" in error
          ? Number((error as { status: unknown }).status)
          : undefined;
      const msg = error instanceof Error ? error.message : String(error);
      const isRetryable =
        [429, 500, 503, 504].includes(status ?? 0) ||
        /fetch failed|ECONNRESET|ETIMEDOUT|RESOURCE_EXHAUSTED/i.test(msg);

      if (!isRetryable || attempt === maxAttempts) {
        throw error;
      }

      // Respect Gemini Free Tier RetryInfo hint when present, otherwise backoff cleanly.
      const retrySecMatch = msg.match(/Please retry in ([\d.]+)s/i);
      const waitMs = retrySecMatch
        ? Math.ceil(Number(retrySecMatch[1]) * 1000) + 1500
        : status === 429
          ? 20_000 * attempt
          : 2_000 * attempt;

      console.warn(
        `Gemini embedding retry ${attempt}/${maxAttempts} (${status ?? msg}); waiting ${waitMs}ms...`
      );
      await new Promise((resolve) => setTimeout(resolve, waitMs));
    }
  }

  throw new Error("Gemini embedding failed after retries");
}

export async function generateEmbedding(
  text: string,
  taskType: EmbeddingTaskType,
  options?: EmbeddingGenerationOptions
): Promise<number[]> {
  const provider = getActiveEmbeddingProvider(options?.provider);

  if (provider === "ollama") {
    return generateOllamaEmbedding(text, taskType, options);
  }

  return generateGeminiEmbedding(text, taskType);
}

export async function generateEmbeddingsBatch(
  texts: string[],
  taskType: EmbeddingTaskType,
  options?: EmbeddingGenerationOptions
): Promise<number[][]> {
  if (!Array.isArray(texts) || texts.length === 0) {
    throw new Error("Texts batch cannot be empty");
  }

  const provider = getActiveEmbeddingProvider(options?.provider);

  if (provider === "ollama") {
    return generateOllamaEmbeddingsBatch(texts, taskType, options);
  }

  const results: number[][] = [];
  for (const text of texts) {
    results.push(await generateGeminiEmbedding(text, taskType));
  }
  return results;
}
