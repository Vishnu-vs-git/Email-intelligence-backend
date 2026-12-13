import "dotenv/config";
import { performance } from "node:perf_hooks";
import {
  DEFAULT_GENERATION_MODEL,
  getGeminiClient,
} from "../src/config/gemini.js";

const PROMPT = "Explain what a database is in two sentences.";

async function main() {
  const model = DEFAULT_GENERATION_MODEL;
  const ai = getGeminiClient();

  const startedAt = new Date();
  const t0 = performance.now();

  console.log("Model name:", model);
  console.log("Request start time:", startedAt.toISOString());

  try {
    const response = await ai.models.generateContent({
      model,
      contents: PROMPT,
    });

    const durationMs = Math.round((performance.now() - t0) * 100) / 100;
    const completedAt = new Date();

    console.log("Request completion time:", completedAt.toISOString());
    console.log("Total duration (ms):", durationMs);
    console.log("Status: OK");
    console.log("Generated response:", (response.text ?? "").trim());
  } catch (error) {
    const durationMs = Math.round((performance.now() - t0) * 100) / 100;
    const completedAt = new Date();

    const status =
      typeof error === "object" && error !== null && "status" in error
        ? Number((error as { status: unknown }).status)
        : undefined;
    const rawMessage = error instanceof Error ? error.message : String(error);
    const causeMsg =
      error instanceof Error &&
      "cause" in error &&
      error.cause instanceof Error
        ? error.cause.message
        : undefined;

    console.error("Request completion time:", completedAt.toISOString());
    console.error("Total duration (ms):", durationMs);
    console.error("Status: ERROR");
    console.error("HTTP status:", status ?? "unknown");
    console.error("Original error message:", rawMessage);
    if (causeMsg) {
      console.error("Error cause:", causeMsg);
    }
    process.exitCode = 1;
  }
}

main();
