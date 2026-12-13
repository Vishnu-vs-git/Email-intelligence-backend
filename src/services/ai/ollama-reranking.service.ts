/**
 * Standalone experimental reranking service using local Ollama (`qwen2.5:3b`).
 *
 * NOTE: LLM-generated relevance scores (0-100) are heuristic rankings,
 * not calibrated probabilities or guaranteed relevance measurements.
 */

export interface OllamaRerankDocumentInput {
  id: string;
  content: string;
}

export interface OllamaRerankParams {
  query: string;
  documents: OllamaRerankDocumentInput[];
  topK?: number;
  baseUrl?: string;
  model?: string;
  timeoutMs?: number;
  maxCandidates?: number;
  fetchFn?: typeof fetch;
}

export interface OllamaRerankedDocument {
  id: string;
  content: string;
  score: number;
  rank: number;
}

export interface OllamaRerankResult {
  success: true;
  model: string;
  results: OllamaRerankedDocument[];
  modelDurationMs: number | null;
  loadDurationMs: number | null;
  totalDurationMs: number;
}

interface RawModelRankItem {
  id?: unknown;
  score?: unknown;
  rank?: unknown;
}

interface RawOllamaChatResponse {
  message?: {
    content?: unknown;
  };
  total_duration?: unknown;
  load_duration?: unknown;
  eval_duration?: unknown;
  prompt_eval_duration?: unknown;
}

const DEFAULT_MAX_CANDIDATES = 15;
const DEFAULT_TIMEOUT_MS = 90_000;

// Serialize local Ollama reranking calls so CPU/RAM are not contended by concurrent batches.
let activeRerankQueue: Promise<void> = Promise.resolve();

function runSerially<T>(task: () => Promise<T>): Promise<T> {
  const result = activeRerankQueue.then(task, task);
  activeRerankQueue = result.then(
    () => undefined,
    () => undefined
  );
  return result;
}

function resolveSettings(params: OllamaRerankParams) {
  const baseUrl = (
    params.baseUrl ??
    process.env.OLLAMA_BASE_URL ??
    process.env.OLLAMA_URL ??
    "http://localhost:11434"
  )
    .trim()
    .replace(/\/+$/, "");
  const model = (
    params.model ??
    process.env.OLLAMA_RERANK_MODEL ??
    "qwen2.5:3b"
  ).trim();
  const timeoutMs = Number(
    params.timeoutMs ?? process.env.OLLAMA_RERANK_TIMEOUT_MS ?? DEFAULT_TIMEOUT_MS
  );
  const maxCandidates = params.maxCandidates ?? DEFAULT_MAX_CANDIDATES;
  const fetchFn = params.fetchFn ?? fetch;

  if (!baseUrl) {
    throw new Error("OLLAMA_BASE_URL cannot be empty");
  }
  if (!model) {
    throw new Error("OLLAMA_RERANK_MODEL cannot be empty");
  }
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new Error(`Invalid timeoutMs: ${timeoutMs}`);
  }
  if (!Number.isInteger(maxCandidates) || maxCandidates < 1) {
    throw new Error(`Invalid maxCandidates: ${maxCandidates}`);
  }

  return { baseUrl, model, timeoutMs, maxCandidates, fetchFn };
}

function validateInputs(
  query: string,
  documents: OllamaRerankDocumentInput[],
  topK: number | undefined,
  maxCandidates: number
): Map<string, OllamaRerankDocumentInput> {
  if (!query || !query.trim()) {
    throw new Error("Reranking query cannot be empty");
  }
  if (!Array.isArray(documents) || documents.length === 0) {
    throw new Error("Documents array cannot be empty");
  }
  if (documents.length > maxCandidates) {
    throw new Error(
      `Candidate document count (${documents.length}) exceeds maxCandidates (${maxCandidates})`
    );
  }
  if (topK !== undefined && (!Number.isInteger(topK) || topK < 1)) {
    throw new Error("topK must be a positive integer when provided");
  }

  const docMap = new Map<string, OllamaRerankDocumentInput>();
  for (let i = 0; i < documents.length; i++) {
    const doc = documents[i];
    if (!doc || typeof doc.id !== "string" || !doc.id.trim()) {
      throw new Error(`Document at index ${i} must have a non-empty string id`);
    }
    if (typeof doc.content !== "string" || !doc.content.trim()) {
      throw new Error(`Document "${doc.id}" must have non-empty content`);
    }
    if (docMap.has(doc.id)) {
      throw new Error(`Duplicate input document id: "${doc.id}"`);
    }
    docMap.set(doc.id, { id: doc.id, content: doc.content });
  }

  return docMap;
}

export function buildOllamaRerankingPrompt(
  query: string,
  documents: OllamaRerankDocumentInput[]
): { system: string; user: string } {
  const system = [
    "You are an expert financial document retrieval reranker.",
    "Evaluate each candidate document's exact relevance to the user question.",
    "Rules:",
    "1. Prioritize matching entities, reporting dates/periods, and exact financial metrics.",
    "2. Distinguish financial concepts strictly: 'Total assets' is NOT the same as 'Current assets' or 'Non-current assets'; 'Total liabilities' is NOT the same as 'Current liabilities'.",
    "3. Preserve accounting terminology and context.",
    "4. Do NOT assign a high score merely because a chunk shares generic keywords or dates (such as only '31 March 2025' or 'financial statements') without answering the requested metric.",
    "5. Treat unrelated chunks (such as employee headcount when assets are asked) as irrelevant (0-15).",
    "6. Score every candidate document with an integer from 0 to 100 (90-100 directly states the requested metric/entity/period; 60-85 partially related component or metric; 20-55 tangentially related context/date; 0-19 unrelated).",
    "7. Include every input document id exactly once. Do not alter or invent ids.",
    "8. Output ONLY valid JSON matching the requested schema.",
  ].join("\n");

  const payload = documents.map((d) => ({ id: d.id, content: d.content }));

  const allIds = documents.map((d) => d.id).join(", ");
  const exampleSecondId = documents[documents.length - 1]?.id ?? documents[0].id;

  const user = `Question:
${query}

Candidate documents (${documents.length} total; IDs: ${allIds}):
${JSON.stringify(payload, null, 2)}

IMPORTANT: Return ONLY valid JSON with a "results" array containing ALL ${documents.length} documents (${allIds}), each scored 0 to 100. Do NOT omit low-scoring or irrelevant documents; score irrelevant ones near 0 and include every single ID exactly once.

Example shape (include ALL ${documents.length} IDs):
{
  "results": [
    { "id": "${documents[0].id}", "score": 95, "rank": 1 },
    { "id": "${exampleSecondId}", "score": 5, "rank": ${documents.length} }
  ]
}`;

  return { system, user };
}

export function parseAndValidateOllamaRerankOutput(
  rawContent: string,
  docMap: Map<string, OllamaRerankDocumentInput>,
  topK?: number
): OllamaRerankedDocument[] {
  const cleaned = rawContent
    .trim()
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/, "")
    .trim();

  if (!cleaned) {
    throw new Error("Ollama returned an empty reranking response");
  }

  let parsed: { results?: unknown };
  try {
    parsed = JSON.parse(cleaned) as { results?: unknown };
  } catch (err) {
    throw new Error(
      `Ollama returned malformed reranking JSON: ${
        err instanceof Error ? err.message : String(err)
      }`
    );
  }

  if (!parsed || !Array.isArray(parsed.results)) {
    throw new Error("Ollama reranking JSON is missing a results array");
  }

  if (parsed.results.length !== docMap.size) {
    throw new Error(
      `Reranking result count mismatch: expected ${docMap.size}, received ${parsed.results.length}`
    );
  }

  const seenIds = new Set<string>();
  const validated: Array<{
    doc: OllamaRerankDocumentInput;
    score: number;
    modelRank: number;
  }> = [];

  for (let i = 0; i < parsed.results.length; i++) {
    const item = parsed.results[i] as RawModelRankItem | null;
    if (!item || typeof item !== "object") {
      throw new Error(`Invalid reranking entry at index ${i}`);
    }

    if (typeof item.id !== "string" || !item.id.trim()) {
      throw new Error(`Missing or invalid id in reranking entry at index ${i}`);
    }

    const originalDoc = docMap.get(item.id);
    if (!originalDoc) {
      throw new Error(`Unknown document id returned by Ollama: "${item.id}"`);
    }

    if (seenIds.has(item.id)) {
      throw new Error(`Duplicate document id returned by Ollama: "${item.id}"`);
    }

    if (
      typeof item.score !== "number" ||
      !Number.isInteger(item.score) ||
      item.score < 0 ||
      item.score > 100
    ) {
      throw new Error(
        `Invalid score for "${item.id}": expected integer 0..100, received ${String(
          item.score
        )}`
      );
    }

    const modelRank =
      typeof item.rank === "number" && Number.isInteger(item.rank)
        ? item.rank
        : i + 1;

    seenIds.add(item.id);
    validated.push({
      doc: originalDoc,
      score: item.score,
      modelRank,
    });
  }

  for (const expectedId of docMap.keys()) {
    if (!seenIds.has(expectedId)) {
      throw new Error(`Missing document id in Ollama response: "${expectedId}"`);
    }
  }

  validated.sort((a, b) =>
    b.score !== a.score ? b.score - a.score : a.modelRank - b.modelRank
  );

  const limited = topK !== undefined ? validated.slice(0, topK) : validated;

  return limited.map((entry, idx) => ({
    id: entry.doc.id,
    content: entry.doc.content,
    score: entry.score,
    rank: idx + 1,
  }));
}

function buildRerankJsonSchema(expectedCount: number) {
  return {
    type: "object",
    properties: {
      results: {
        type: "array",
        minItems: expectedCount,
        maxItems: expectedCount,
        items: {
          type: "object",
          properties: {
            id: { type: "string" },
            score: { type: "integer" },
            rank: { type: "integer" },
          },
          required: ["id", "score", "rank"],
        },
      },
    },
    required: ["results"],
  } as const;
}

export async function rerankWithOllama(
  params: OllamaRerankParams
): Promise<OllamaRerankResult> {
  const config = resolveSettings(params);
  const docMap = validateInputs(
    params.query,
    params.documents,
    params.topK,
    config.maxCandidates
  );

  return runSerially(async () => {
    const startMs = Date.now();
    const { system, user } = buildOllamaRerankingPrompt(
      params.query,
      params.documents
    );
    const controller = new AbortController();
    const timeoutHandle = setTimeout(() => controller.abort(), config.timeoutMs);

    try {
      const response = await config.fetchFn(`${config.baseUrl}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: config.model,
          stream: false,
          format: buildRerankJsonSchema(params.documents.length),
          options: { temperature: 0 },
          messages: [
            { role: "system", content: system },
            { role: "user", content: user },
          ],
        }),
        signal: controller.signal,
      });

      if (!response.ok) {
        const bodyText = await response.text().catch(() => "");
        throw new Error(
          `Ollama /api/chat failed with HTTP ${response.status}: ${bodyText.slice(0, 300)}`
        );
      }

      let payload: RawOllamaChatResponse;
      try {
        payload = (await response.json()) as RawOllamaChatResponse;
      } catch (parseErr) {
        throw new Error(
          `Failed to parse Ollama HTTP JSON response: ${
            parseErr instanceof Error ? parseErr.message : String(parseErr)
          }`
        );
      }

      const content =
        typeof payload?.message?.content === "string"
          ? payload.message.content
          : "";

      const results = parseAndValidateOllamaRerankOutput(
        content,
        docMap,
        params.topK
      );

      const totalDurationNs =
        typeof payload.total_duration === "number" ? payload.total_duration : null;
      const loadDurationNs =
        typeof payload.load_duration === "number" ? payload.load_duration : null;

      return {
        success: true,
        model: config.model,
        results,
        modelDurationMs:
          totalDurationNs !== null
            ? Math.round((totalDurationNs / 1e6) * 100) / 100
            : null,
        loadDurationMs:
          loadDurationNs !== null
            ? Math.round((loadDurationNs / 1e6) * 100) / 100
            : null,
        totalDurationMs: Date.now() - startMs,
      };
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") {
        throw new Error(
          `Ollama reranking request timed out after ${config.timeoutMs}ms`
        );
      }
      throw error;
    } finally {
      clearTimeout(timeoutHandle);
    }
  });
}
