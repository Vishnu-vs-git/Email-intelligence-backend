
import { GoogleGenAI } from "@google/genai";
import { ApiError } from "../utils/api-error.js";

let cachedClient: GoogleGenAI | null = null;

export function getGeminiClient(): GoogleGenAI {
  if (cachedClient) {
    return cachedClient;
  }
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error("GEMINI_API_KEY is missing in environment variables");
  }
  cachedClient = new GoogleGenAI({ apiKey });
  return cachedClient;
}

export const DEFAULT_GENERATION_MODEL =
  process.env.GEMINI_GENERATION_MODEL || "gemini-3.8-flash";

const MAX_RETRY_ATTEMPTS = 3;
const RETRYABLE_STATUS_CODES = [429, 500, 503, 504];

export async function generateContentWithRetry(params: {
  model?: string;
  contents: string;
  responseMimeType?: string;
  timeoutMs?: number;
  label?: string;
}) {
  const ai = getGeminiClient();
  const model = params.model || DEFAULT_GENERATION_MODEL;
  const timeoutMs = params.timeoutMs ?? 60_000;
  const label = params.label || "Gemini request";

  for (let attempt = 1; attempt <= MAX_RETRY_ATTEMPTS; attempt++) {
    try {
      return await ai.models.generateContent({
        model,
        contents: params.contents,
        config: {
          ...(params.responseMimeType
            ? { responseMimeType: params.responseMimeType }
            : {}),
          httpOptions: { timeout: timeoutMs },
        },
      });
    } catch (error) {
      const status =
        typeof error === "object" && error !== null && "status" in error
          ? Number((error as { status: unknown }).status)
          : undefined;

      const causeMessage =
        error instanceof Error &&
        "cause" in error &&
        error.cause instanceof Error
          ? error.cause.message
          : "";
      const errorMessage = `${
        error instanceof Error ? error.message : String(error)
      } ${causeMessage}`;

      const isDailyQuotaExceeded =
        status === 429 &&
        /per day|daily quota|requests per day/i.test(errorMessage);

      if (isDailyQuotaExceeded) {
        throw new ApiError(
          429,
          "Gemini daily quota exceeded. Please try again after the quota resets."
        );
      }

      const isTransientNetworkError =
        /fetch failed|ECONNRESET|ETIMEDOUT|EAI_AGAIN|DEADLINE_EXCEEDED|aborted/i.test(
          errorMessage
        );

      const isRetryable =
        RETRYABLE_STATUS_CODES.includes(status ?? 0) || isTransientNetworkError;

      if (!isRetryable) {
        throw error;
      }

      if (attempt === MAX_RETRY_ATTEMPTS) {
        throw new ApiError(
          status === 429 ? 429 : 503,
          status === 429
            ? "Gemini rate limit exceeded. Please try again later."
            : "AI service is temporarily unavailable. Please try again later."
        );
      }

      const delay = 1000 * Math.pow(2, attempt - 1);
      console.warn(
        `${label} error (${status ?? errorMessage}). Attempt ${attempt}/${MAX_RETRY_ATTEMPTS}. Retrying in ${delay}ms...`
      );
      await new Promise((resolve) => setTimeout(resolve, delay));
    }
  }

  throw new Error(`${label} failed after retries`);
}

export default {
  get models() {
    return getGeminiClient().models;
  },
};
