/**
 * Standalone experimental answer-generation service for `qwen3.5:4b` via local Ollama.
 *
 * Reuses prompt construction, structured JSON validation, and error types from
 * `ollama-answer-generation.test-service.ts` without duplicating domain logic.
 * Does NOT replace Gemini in the production RAG pipeline.
 */

import http from "node:http";
import https from "node:https";
import type { BuiltContext } from "./context-builder.service.js";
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
  fetchFn?: typeof fetch;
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

// Serialize local Ollama generation calls so CPU/RAM are not contended by concurrent inference.
let activeQwen35Queue: Promise<void> = Promise.resolve();

function runSerially<T>(task: () => Promise<T>): Promise<T> {
  const result = activeQwen35Queue.then(task, task);
  activeQwen35Queue = result.then(
    () => undefined,
    () => undefined
  );
  return result;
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
  timeoutMs: number
): Promise<{ status: number; bodyText: string }> {
  return new Promise((resolve, reject) => {
    const parsedUrl = new URL(urlStr);
    const transport = parsedUrl.protocol === "https:" ? https : http;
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
          resolve({
            status: res.statusCode ?? 0,
            bodyText: Buffer.concat(chunks).toString("utf8"),
          });
        });
      }
    );

    req.on("timeout", () => {
      const abortErr = new Error("Aborted");
      abortErr.name = "AbortError";
      req.destroy(abortErr);
    });

    req.on("error", (err) => {
      reject(err);
    });

    req.write(bodyStr);
    req.end();
  });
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

  return runSerially(async () => {
    const startMs = Date.now();
    const { system, user } = buildOllamaAnswerPrompt(
      params.question,
      params.context
    );
    const requestBody = JSON.stringify({
      model: config.model,
      stream: false,
      think: config.think,
      keep_alive: config.keepAlive,
      format: ANSWER_JSON_SCHEMA,
      options: {
        temperature: 0,
        num_ctx: config.numCtx,
        num_predict: config.numPredict,
      },
      messages: [
        { role: "system", content: system },
        { role: "user", content: user },
      ],
    });

    const controller = new AbortController();
    const timeoutHandle = setTimeout(() => controller.abort(), config.timeoutMs);

    try {
      let status: number;
      let responseText: string;

      try {
        if (config.fetchFn) {
          const response = await config.fetchFn(
            `${config.baseUrl}/api/chat`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: requestBody,
              signal: controller.signal,
            }
          );
          status = response.status;
          responseText = await response.text();
        } else {
          // Use node:http so long CPU inferences (>300s) do not hit undici fetch's 300s headersTimeout.
          const res = await postJsonNodeHttp(
            `${config.baseUrl}/api/chat`,
            requestBody,
            config.timeoutMs
          );
          status = res.status;
          responseText = res.bodyText;
        }
      } catch (fetchError) {
        if (fetchError instanceof Error && fetchError.name === "AbortError") {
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

      let parsedResult: ReturnType<typeof parseAndValidateOllamaAnswerOutput>;
      try {
        parsedResult = parseAndValidateOllamaAnswerOutput(
          rawContent,
          params.context
        );
      } catch (err) {
        const errMsg = err instanceof Error ? err.message : String(err);
        throw new OllamaAnswerValidationError(errMsg, {
          rawContent,
          validationErrors: [errMsg],
          telemetry,
        });
      }

      if (parsedResult.validationErrors.length > 0) {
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
    } finally {
      clearTimeout(timeoutHandle);
    }
  });
}
