/**
 * Standalone experimental answer-generation service for `qwen3.5:4b` via local Ollama.
 *
 * Reuses prompt construction, structured JSON validation, and error types from
 * `ollama-answer-generation.test-service.ts` without duplicating domain logic.
 * Does NOT replace Gemini in the production RAG pipeline.
 */

import http from "node:http";
import https from "node:https";
import type { GeneratedAnswer } from "./answer-generation.service.js";
import type { BuiltContext } from "./context-builder.service.js";
import {
  createAbortError,
  isAbortError,
  throwIfAborted,
} from "../../utils/abort.js";
import {
  buildOllamaAnswerPrompt,
  OllamaAnswerValidationError,
  parseAndValidateOllamaAnswerOutput,
  type OllamaAnswerGenerationResult,
  type OllamaGenerationTelemetry,
} from "./ollama-answer-generation.test-service.js";

export interface GenerateAnswerWithQwen35Params {
  question: string;
  context: BuiltContext;
  model?: string;
  baseUrl?: string;
  timeoutMs?: number;
  numCtx?: number;
  numPredict?: number;
  think?: boolean;
  keepAlive?: string;
  throwOnValidationErrors?: boolean;
  fetchFn?: typeof fetch;
  signal?: AbortSignal;
}

export interface Qwen35AnswerGenerationResult
  extends OllamaAnswerGenerationResult {
  thinkEnabled: boolean;
  thinkingChars: number;
}

interface RawOllamaQwen35ChatResponse {
  model?: unknown;
  message?: {
    role?: unknown;
    content?: unknown;
    thinking?: unknown;
  };
  done?: unknown;
  done_reason?: unknown;
  total_duration?: unknown;
  load_duration?: unknown;
  prompt_eval_duration?: unknown;
  eval_duration?: unknown;
  prompt_eval_count?: unknown;
  eval_count?: unknown;
}

export const DEFAULT_QWEN35_MODEL = "qwen3.5:4b";
const DEFAULT_BASE_URL = "http://localhost:11434";
const DEFAULT_TIMEOUT_MS = 600_000;
const DEFAULT_NUM_CTX = 10240;
const DEFAULT_NUM_PREDICT = 512;
const DEFAULT_KEEP_ALIVE = "10m";

const ANSWER_JSON_SCHEMA = {
  type: "object",
  properties: {
    answer: { type: "string" },
    citations: {
      type: "array",
      items: { type: "string" },
    },
    insufficientEvidence: { type: "boolean" },
    calculations: {
      type: "array",
      items: {
        type: "object",
        properties: {
          label: { type: "string" },
          operation: {
            type: "string",
            enum: [
              "add",
              "subtract",
              "multiply",
              "percentage",
              "percentage_change",
            ],
          },
          operands: {
            type: "array",
            minItems: 2,
            items: {
              type: "object",
              properties: {
                sourceId: { type: "string" },
                rowLabel: { type: "string" },
                columnLabel: { type: "string" },
              },
              required: ["sourceId", "rowLabel", "columnLabel"],
            },
          },
        },
        required: ["label", "operation", "operands"],
      },
    },
  },
  required: ["answer", "citations", "insufficientEvidence", "calculations"],
} as const;

const VERIFICATION_JSON_SCHEMA = {
  type: "object",
  properties: {
    isSupported: { type: "boolean" },
    explanation: { type: "string" },
  },
  required: ["isSupported", "explanation"],
} as const;

export interface VerifyEvidenceWithQwen35Params {
  prompt: string;
  model?: string;
  baseUrl?: string;
  timeoutMs?: number;
  numCtx?: number;
  numPredict?: number;
  think?: boolean;
  keepAlive?: string;
  fetchFn?: typeof fetch;
  signal?: AbortSignal;
}

export interface Qwen35VerificationEvaluation {
  isSupported: boolean;
  explanation: string;
}

// Serialize local Ollama generation calls so CPU/RAM are not contended by concurrent inference.
let activeQwen35Queue: Promise<void> = Promise.resolve();

function runSerially<T>(
  task: () => Promise<T>,
  signal?: AbortSignal
): Promise<T> {
  if (signal?.aborted) {
    return Promise.reject(
      createAbortError("Ollama request canceled before entering queue")
    );
  }

  return new Promise<T>((resolve, reject) => {
    let settled = false;
    let started = false;

    const cleanup = () => {
      if (signal) {
        signal.removeEventListener("abort", onQueuedAbort);
      }
    };

    const onQueuedAbort = () => {
      if (!settled && !started) {
        settled = true;
        cleanup();
        reject(createAbortError("Ollama request canceled while waiting in queue"));
      }
    };

    if (signal) {
      signal.addEventListener("abort", onQueuedAbort, { once: true });
    }

    const scheduled = activeQwen35Queue.then(async () => {
      if (settled || signal?.aborted) {
        cleanup();
        if (!settled) {
          settled = true;
          reject(createAbortError("Ollama request canceled before starting"));
        }
        return;
      }

      started = true;
      try {
        const value = await task();
        cleanup();
        if (!settled) {
          settled = true;
          resolve(value);
        }
      } catch (err) {
        cleanup();
        if (!settled) {
          settled = true;
          reject(err);
        }
      }
    });

    activeQwen35Queue = scheduled.then(
      () => undefined,
      () => undefined
    );
  });
}

function nsToMs(ns: unknown): number | null {
  if (typeof ns !== "number" || !Number.isFinite(ns) || ns < 0) {
    return null;
  }
  return Math.round((ns / 1e6) * 100) / 100;
}

function toCount(val: unknown): number | null {
  if (typeof val !== "number" || !Number.isInteger(val) || val < 0) {
    return null;
  }
  return val;
}

function resolveSettings(params: GenerateAnswerWithQwen35Params) {
  const baseUrl = (
    params.baseUrl ??
    process.env.OLLAMA_BASE_URL ??
    process.env.OLLAMA_URL ??
    DEFAULT_BASE_URL
  )
    .trim()
    .replace(/\/+$/, "");

  const model = (
    params.model ??
    process.env.OLLAMA_QWEN35_MODEL ??
    DEFAULT_QWEN35_MODEL
  ).trim();

  const timeoutMs = Number(
    params.timeoutMs ??
      process.env.OLLAMA_QWEN35_TIMEOUT_MS ??
      DEFAULT_TIMEOUT_MS
  );

  const numCtx = Number(
    params.numCtx ?? process.env.OLLAMA_QWEN35_NUM_CTX ?? DEFAULT_NUM_CTX
  );

  const numPredict = Number(
    params.numPredict ??
      process.env.OLLAMA_QWEN35_NUM_PREDICT ??
      DEFAULT_NUM_PREDICT
  );

  const think =
    params.think ?? process.env.OLLAMA_QWEN35_THINK === "true";

  const keepAlive = (params.keepAlive ?? DEFAULT_KEEP_ALIVE).trim();
  const fetchFn = params.fetchFn;

  if (!baseUrl) {
    throw new Error("OLLAMA_BASE_URL cannot be empty");
  }
  if (!model) {
    throw new Error("Qwen 3.5 model name cannot be empty");
  }
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new Error(`Invalid timeoutMs: ${timeoutMs}`);
  }
  if (!Number.isInteger(numCtx) || numCtx < 1024) {
    throw new Error(`Invalid numCtx: ${numCtx}`);
  }
  if (!Number.isInteger(numPredict) || numPredict < 1) {
    throw new Error(`Invalid numPredict: ${numPredict}`);
  }

  return {
    baseUrl,
    model,
    timeoutMs,
    numCtx,
    numPredict,
    think,
    keepAlive,
    fetchFn,
  };
}

function postJsonNodeHttp(
  urlStr: string,
  bodyStr: string,
  timeoutMs: number,
  signal?: AbortSignal
): Promise<{ status: number; bodyText: string }> {
  if (signal?.aborted) {
    return Promise.reject(createAbortError("Ollama request canceled by client"));
  }

  return new Promise((resolve, reject) => {
    const parsedUrl = new URL(urlStr);
    const transport = parsedUrl.protocol === "https:" ? https : http;
    let settled = false;

    const cleanup = () => {
      if (signal) {
        signal.removeEventListener("abort", onAbort);
      }
    };

    const req = transport.request(
      parsedUrl,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(bodyStr, "utf8"),
        },
        timeout: timeoutMs,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => {
          cleanup();
          if (!settled) {
            settled = true;
            resolve({
              status: res.statusCode ?? 0,
              bodyText: Buffer.concat(chunks).toString("utf8"),
            });
          }
        });
      }
    );

    const onAbort = () => {
      const abortErr = createAbortError("Ollama request canceled by client");
      req.destroy(abortErr);
    };

    if (signal) {
      signal.addEventListener("abort", onAbort, { once: true });
    }

    req.on("timeout", () => {
      const timeoutErr = createAbortError(
        `Ollama request timed out after ${timeoutMs}ms`
      );
      req.destroy(timeoutErr);
    });

    req.on("error", (err) => {
      cleanup();
      if (!settled) {
        settled = true;
        reject(err);
      }
    });

    req.write(bodyStr);
    req.end();
  });
}

async function requestOllamaQwen35Chat(params: {
  config: ReturnType<typeof resolveSettings>;
  system: string;
  user: string;
  format: Record<string, unknown>;
  contextLabel?: string;
  signal?: AbortSignal;
}): Promise<{ rawContent: string; thinkingText: string; telemetry: OllamaGenerationTelemetry }> {
  const { config, signal } = params;
  return runSerially(async () => {
    throwIfAborted(signal, "Ollama request canceled by client");
    const startMs = Date.now();
    const requestBody = JSON.stringify({
      model: config.model,
      stream: false,
      think: config.think,
      keep_alive: config.keepAlive,
      format: params.format,
      options: {
        temperature: 0,
        num_ctx: config.numCtx,
        num_predict: config.numPredict,
      },
      messages: [
        { role: "system", content: params.system },
        { role: "user", content: params.user },
      ],
    });

    const controller = new AbortController();
    let timedOut = false;
    const onClientAbort = () => {
      controller.abort(createAbortError("Ollama request canceled by client"));
    };
    if (signal) {
      signal.addEventListener("abort", onClientAbort, { once: true });
    }
    const timeoutHandle = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, config.timeoutMs);

    try {
      let status: number;
      let responseText: string;

      try {
        if (config.fetchFn) {
          const response = await config.fetchFn(`${config.baseUrl}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: requestBody,
            signal: controller.signal,
          });
          status = response.status;
          responseText = await response.text();
        } else {
          // Use node:http so long CPU inferences (>300s) do not hit undici fetch's 300s headersTimeout.
          const res = await postJsonNodeHttp(
            `${config.baseUrl}/api/chat`,
            requestBody,
            config.timeoutMs,
            controller.signal
          );
          status = res.status;
          responseText = res.bodyText;
        }
      } catch (fetchError) {
        if (signal?.aborted) {
          throw createAbortError("Ollama request canceled by client");
        }
        if (timedOut || isAbortError(fetchError)) {
          throw new Error(
            `Ollama Qwen 3.5 request timed out after ${config.timeoutMs}ms`
          );
        }
        const msg =
          fetchError instanceof Error ? fetchError.message : String(fetchError);
        throw new Error(
          `Failed to connect to Ollama at ${config.baseUrl}: ${msg}`
        );
      }

      if (status < 200 || status >= 300) {
        throw new Error(
          `Ollama /api/chat failed with HTTP ${status}: ${responseText.slice(0, 300)}`
        );
      }

      let payload: RawOllamaQwen35ChatResponse;
      try {
        payload = JSON.parse(responseText) as RawOllamaQwen35ChatResponse;
      } catch (parseErr) {
        throw new Error(
          `Failed to parse Ollama HTTP JSON response: ${
            parseErr instanceof Error ? parseErr.message : String(parseErr)
          }`
        );
      }

      const rawContent =
        typeof payload?.message?.content === "string"
          ? payload.message.content
          : "";
      const thinkingText =
        typeof payload?.message?.thinking === "string"
          ? payload.message.thinking
          : "";

      const promptTokens = toCount(payload.prompt_eval_count);
      const completionTokens = toCount(payload.eval_count);
      const totalTokens =
        promptTokens !== null && completionTokens !== null
          ? promptTokens + completionTokens
          : null;

      const telemetry: OllamaGenerationTelemetry = {
        model:
          typeof payload.model === "string" && payload.model.trim()
            ? payload.model
            : config.model,
        modelDurationMs: nsToMs(payload.total_duration),
        loadDurationMs: nsToMs(payload.load_duration),
        promptEvalDurationMs: nsToMs(payload.prompt_eval_duration),
        evalDurationMs: nsToMs(payload.eval_duration),
        totalDurationMs: Date.now() - startMs,
        promptTokens,
        completionTokens,
        totalTokens,
        doneReason:
          typeof payload.done_reason === "string" ? payload.done_reason : null,
      };

      if (!rawContent.trim() && thinkingText.trim()) {
        const msg = `Qwen 3.5 produced thinking text (${thinkingText.length} chars) with empty message.content (doneReason=${telemetry.doneReason})`;
        throw new OllamaAnswerValidationError(msg, {
          rawContent,
          validationErrors: [msg],
          telemetry,
        });
      }

      return { rawContent, thinkingText, telemetry };
    } finally {
      clearTimeout(timeoutHandle);
      if (signal) {
        signal.removeEventListener("abort", onClientAbort);
      }
    }
  }, signal);
}

export async function generateAnswerWithQwen35(
  params: GenerateAnswerWithQwen35Params
): Promise<Qwen35AnswerGenerationResult> {
  if (!params.question || !params.question.trim()) {
    throw new Error("Question cannot be empty");
  }
  if (!params.context || !Array.isArray(params.context.sources)) {
    throw new Error("Valid BuiltContext is required");
  }

  const config = resolveSettings(params);

  if (
    !params.context.contextText.trim() ||
    params.context.sources.length === 0
  ) {
    return {
      answer:
        "Insufficient evidence: no relevant document chunks were provided to answer this question.",
      sources: [],
      calculations: [],
      calculationParseErrors: [],
      model: config.model,
      citations: [],
      insufficientEvidence: true,
      validationErrors: [],
      thinkEnabled: config.think,
      thinkingChars: 0,
      telemetry: {
        model: config.model,
        modelDurationMs: null,
        loadDurationMs: null,
        promptEvalDurationMs: null,
        evalDurationMs: null,
        totalDurationMs: 0,
        promptTokens: null,
        completionTokens: null,
        totalTokens: null,
        doneReason: "empty_context",
      },
    };
  }

  const { system, user } = buildOllamaAnswerPrompt(
    params.question,
    params.context
  );
  const { rawContent, thinkingText, telemetry } =
    await requestOllamaQwen35Chat({
      config,
      system,
      user,
      format: ANSWER_JSON_SCHEMA as unknown as Record<string, unknown>,
      signal: params.signal,
    });

  let parsedResult: ReturnType<typeof parseAndValidateOllamaAnswerOutput>;
  try {
    parsedResult = parseAndValidateOllamaAnswerOutput(
      rawContent,
      params.context,
      params.question
    );
  } catch (err) {
    const errMsg = err instanceof Error ? err.message : String(err);
    throw new OllamaAnswerValidationError(errMsg, {
      rawContent,
      validationErrors: [errMsg],
      telemetry,
    });
  }

  if (
    parsedResult.validationErrors.length > 0 &&
    params.throwOnValidationErrors !== false
  ) {
    throw new OllamaAnswerValidationError(
      `Qwen 3.5 answer validation failed: ${parsedResult.validationErrors.join("; ")}`,
      {
        rawContent,
        validationErrors: parsedResult.validationErrors,
        telemetry,
      }
    );
  }

  return {
    answer: parsedResult.answer,
    sources: parsedResult.citedSources,
    calculations: parsedResult.calculations,
    calculationParseErrors: parsedResult.calculationParseErrors,
    model: telemetry.model,
    citations: parsedResult.citations,
    insufficientEvidence: parsedResult.insufficientEvidence,
    validationErrors: parsedResult.validationErrors,
    thinkEnabled: config.think,
    thinkingChars: thinkingText.length,
    telemetry,
  };
}

/**
 * Independent local semantic verification call via Qwen 3.5 (think=false, stream=false)
 * reusing the serialized Ollama HTTP transport.
 */
export async function verifyEvidenceWithQwen35(
  params: VerifyEvidenceWithQwen35Params
): Promise<Qwen35VerificationEvaluation> {
  if (!params.prompt || !params.prompt.trim()) {
    throw new Error("Verification prompt cannot be empty");
  }

  const resolvedTimeout =
    params.timeoutMs ??
    (process.env.OLLAMA_VERIFICATION_TIMEOUT_MS
      ? Number(process.env.OLLAMA_VERIFICATION_TIMEOUT_MS)
      : undefined);

  const config = resolveSettings({
    question: "verify",
    context: { contextText: "", sources: [], totalChunks: 0 },
    model: params.model,
    baseUrl: params.baseUrl,
    timeoutMs: resolvedTimeout,
    numCtx: params.numCtx,
    numPredict: params.numPredict,
    think: params.think ?? false,
    keepAlive: params.keepAlive,
    fetchFn: params.fetchFn,
  });

  const { rawContent, telemetry } = await requestOllamaQwen35Chat({
    config,
    system:
      "You are an independent, fail-closed document evidence verification judge. " +
      "Respond strictly with JSON containing boolean 'isSupported' and a concise one-sentence 'explanation' (under 25 words). " +
      "Set isSupported to true ONLY when every claim, financial number, currency symbol, unit, sign/parenthesis, zero/[EMPTY]/[MISSING] status, and source citation in the answer is fully supported by the supplied evidence or deterministic calculations. " +
      "Whenever anything is unsupported, contradicted, fabricated, mis-cited, or uncertain, set isSupported to false.",
    user: params.prompt,
    format: VERIFICATION_JSON_SCHEMA as unknown as Record<string, unknown>,
    signal: params.signal,
  });

  const cleaned = rawContent
    .trim()
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/, "")
    .trim();

  if (!cleaned) {
    throw new Error("Ollama returned an empty verification response");
  }

  let parsed: { isSupported?: unknown; explanation?: unknown };
  try {
    parsed = JSON.parse(cleaned) as {
      isSupported?: unknown;
      explanation?: unknown;
    };
  } catch {
    throw new Error(
      `Ollama returned invalid verification JSON (doneReason=${telemetry.doneReason ?? "unknown"})`
    );
  }

  if (
    !parsed ||
    typeof parsed !== "object" ||
    Array.isArray(parsed) ||
    typeof parsed.isSupported !== "boolean" ||
    typeof parsed.explanation !== "string" ||
    !parsed.explanation.trim()
  ) {
    throw new Error("Invalid Ollama evidence verification response structure");
  }

  return {
    isSupported: parsed.isSupported,
    explanation: parsed.explanation.trim(),
  };
}

/**
 * Production RAG adapter reusing generateAnswerWithQwen35() with think=false, stream=false,
 * preserving full retrieved context.sources and allowing downstream verifyAnswer()
 * to reject invalid/missing citations deterministically rather than throwing HTTP 500.
 */
export async function generateAnswerWithLocalQwen35(
  query: string,
  context: BuiltContext,
  options: Omit<
    GenerateAnswerWithQwen35Params,
    "question" | "context" | "throwOnValidationErrors"
  > = {}
): Promise<GeneratedAnswer> {
  const result = await generateAnswerWithQwen35({
    ...options,
    question: query,
    context,
    think: options.think ?? false,
    throwOnValidationErrors: false,
  });

  return {
    answer: result.answer,
    sources: context.sources,
    calculations: result.calculations,
    calculationParseErrors: result.calculationParseErrors,
    insufficientEvidence: result.insufficientEvidence,
  };
}
