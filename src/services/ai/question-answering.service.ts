import { env } from "../../config/env.js";
import prisma from "../../config/database.js";
import {
  hybridSearch,
  type HybridSearchDependencies,
  type HybridSearchResult,
} from "../retrieval/hybrid-search.service.js";
import type { RetrievalFilters } from "../retrieval/vector-search.service.js";
import {
  rerankChunks,
  selectContextChunksWithSiblingTables,
} from "../retrieval/reranking.service.js";
import { rerankWithFastEmbed } from "../retrieval/fastembed-reranking.service.js";
import { fallbackRerankChunks } from "../retrieval/fallback-reranking.service.js";
import { buildContext, type ContextSource } from "./context-builder.service.js";
import { generateAnswer, type GeneratedAnswer } from "./answer-generation.service.js";
import { generateAnswerWithOllama } from "./ollama-answer-generation.test-service.js";
import { generateAnswerWithLocalQwen35 } from "./ollama-qwen35-answer-generation.test-service.js";
import {
  verifyAnswer,
  type AnswerVerificationResult,
  type NumericalGroundingBreakdown,
  type VerificationProvider,
} from "./answer-verification.service.js";
import type { VerifiedCalculation } from "./financial-calculator.service.js";
import { ApiError } from "../../utils/api-error.js";
import { isAbortError, throwIfAborted } from "../../utils/abort.js";

export interface QuestionAnsweringDependencies {
  verifyDocumentAccess?: (
    documentId: string,
    tenantId?: string,
    ownerId?: string
  ) => Promise<void>;
  hybridSearch?: (
    query: string,
    limit: number,
    filters?: RetrievalFilters,
    deps?: HybridSearchDependencies
  ) => Promise<HybridSearchResult[]>;
  rerankChunks?: typeof rerankChunks;
  rerankWithFastEmbed?: typeof rerankWithFastEmbed;
  generateAnswer?: (query: string, context: ReturnType<typeof buildContext>) => Promise<GeneratedAnswer>;
  generateOllamaAnswer?: (
    query: string,
    context: ReturnType<typeof buildContext>,
    options?: { signal?: AbortSignal }
  ) => Promise<GeneratedAnswer>;
  generateFallbackAnswer?: (params: {
    question: string;
    context: ReturnType<typeof buildContext>;
  }) => Promise<GeneratedAnswer>;
  verifyAnswer?: (
    query: string,
    generatedAnswer: GeneratedAnswer,
    context: ReturnType<typeof buildContext>,
    options?: { signal?: AbortSignal }
  ) => Promise<AnswerVerificationResult>;
}

export function resolveDefaultMaxContextChunks(): number {
  const parsed = Number(
    process.env.QA_DEFAULT_MAX_CONTEXT_CHUNKS ?? env.qaDefaultMaxContextChunks ?? 3
  );
  if (Number.isInteger(parsed) && parsed >= 1 && parsed <= 20) {
    return parsed;
  }
  return 3;
}

export type AnswerProvider = "ollama" | "gemini";
export type RerankProvider = "fastembed" | "gemini" | "fallback";

export function resolveRerankProvider(override?: string): RerankProvider {
  const raw = (override ?? process.env.RERANK_PROVIDER ?? env.rerankProvider ?? "fastembed")
    .trim()
    .toLowerCase();

  if (raw === "local" || raw === "fastembed") {
    return "fastembed";
  }
  if (raw === "gemini") {
    return "gemini";
  }
  if (raw === "fallback") {
    return "fallback";
  }

  throw new ApiError(500, `Unsupported reranking provider: ${raw}`);
}

export interface QuestionAnsweringOptions {
  filters?: RetrievalFilters;
  maxContextChunks?: number;
  provider?: AnswerProvider;
  rerankProvider?: RerankProvider;
  verificationProvider?: VerificationProvider;
  allowOllamaFallback?: boolean;
  signal?: AbortSignal;
  deps?: QuestionAnsweringDependencies;
}

export interface QuestionAnsweringResult {
  question: string;
  answer: string;
  isVerified: boolean;
  isCitationValid: boolean;
  insufficientEvidence: boolean;
  generationUnavailable?: boolean;
  rerankingStrategy: "fastembed" | "gemini" | "fallback";
  answerProvider?: "ollama" | "gemini" | "ollama_fallback" | "unavailable";
  sources: ContextSource[];
  verificationErrors: string[];
  verifiedCalculations: VerifiedCalculation[];
  numericalGrounding: NumericalGroundingBreakdown;
}

export function resolveAnswerProvider(override?: AnswerProvider): AnswerProvider {
  const raw = (override ?? process.env.ANSWER_PROVIDER ?? env.answerProvider ?? "ollama")
    .trim()
    .toLowerCase();
  if (!raw || raw === "ollama") {
    return "ollama";
  }
  if (raw === "gemini") {
    return "gemini";
  }
  throw new ApiError(
    500,
    `Unsupported ANSWER_PROVIDER "${raw}". Supported providers: ollama, gemini.`
  );
}

async function defaultVerifyDocumentAccess(
  documentId: string,
  tenantId?: string,
  ownerId?: string
): Promise<void> {
  if (!tenantId && !ownerId) {
    return;
  }
  const doc = await prisma.document.findUnique({
    where: { id: documentId },
    select: { id: true, tenantId: true, ownerId: true },
  });
  if (
    doc &&
    ((tenantId && doc.tenantId !== tenantId) || (ownerId && doc.ownerId !== ownerId))
  ) {
    throw new ApiError(403, "Unauthorized access to requested document.");
  }
}

function buildGenerationUnavailableResult(params: {
  question: string;
  errorMessage: string;
  rerankingStrategy: "fastembed" | "gemini" | "fallback";
  sources: ContextSource[];
}): QuestionAnsweringResult {
  return {
    question: params.question,
    answer: `Answer generation is temporarily unavailable (${params.errorMessage}). Relevant document excerpts were retrieved in sources.`,
    isVerified: false,
    isCitationValid: false,
    insufficientEvidence: false,
    generationUnavailable: true,
    rerankingStrategy: params.rerankingStrategy,
    answerProvider: "unavailable",
    sources: params.sources,
    verificationErrors: [params.errorMessage],
    verifiedCalculations: [],
    numericalGrounding: {
      directFigures: [],
      derivedFigures: [],
      ungroundedFigures: [],
    },
  };
}

export async function answerQuestion(
  question: string,
  options: QuestionAnsweringOptions = {}
): Promise<QuestionAnsweringResult> {
  if (!question.trim()) {
    throw new Error("Question cannot be empty");
  }

  const deps = options.deps ?? {};
  throwIfAborted(options.signal, "Question answering canceled by client");

  const primaryProvider = resolveAnswerProvider(options.provider);
  const checkAccess = deps.verifyDocumentAccess ?? defaultVerifyDocumentAccess;
  if (options.filters?.documentId) {
    await checkAccess(
      options.filters.documentId,
      options.filters.tenantId,
      options.filters.ownerId
    );
  }

  throwIfAborted(options.signal, "Question answering canceled by client");
  const runHybrid = deps.hybridSearch ?? hybridSearch;
  const hybridResults = await runHybrid(question, 10, options.filters);
  throwIfAborted(options.signal, "Question answering canceled by client");

  if (hybridResults.length === 0) {
    const emptyContext = buildContext([], resolveDefaultMaxContextChunks());
    const runEmptyGenerate =
      primaryProvider === "ollama"
        ? deps.generateOllamaAnswer ?? generateAnswerWithLocalQwen35
        : deps.generateAnswer ?? generateAnswer;
    const emptyAnswer = await runEmptyGenerate(question, emptyContext, {
      signal: options.signal,
    });
    return {
      question,
      answer: emptyAnswer.answer,
      isVerified: false,
      isCitationValid: false,
      insufficientEvidence: true,
      rerankingStrategy: "fallback",
      answerProvider: primaryProvider,
      sources: [],
      verificationErrors: ["No relevant evidence found in indexed documents."],
      verifiedCalculations: [],
      numericalGrounding: {
        directFigures: [],
        derivedFigures: [],
        ungroundedFigures: [],
      },
    };
  }

  let rerankedResults;
  let rerankingStrategy: "fastembed" | "gemini" | "fallback";

  // Preserve unit tests that inject a mock `deps.rerankChunks` without setting `rerankProvider`.
  if (deps.rerankChunks && !options.rerankProvider) {
    rerankingStrategy = "gemini";
    try {
      rerankedResults = await deps.rerankChunks(question, hybridResults);
    } catch (error) {
      if (
        error instanceof ApiError &&
        [429, 503].includes(error.statusCode)
      ) {
        console.warn(
          "Gemini reranking unavailable. Using fallback reranking."
        );
        rerankedResults = fallbackRerankChunks(hybridResults);
        rerankingStrategy = "fallback";
      } else {
        throw error;
      }
    }
  } else {
    const provider = resolveRerankProvider(options.rerankProvider);

    if (provider === "fallback") {
      rerankedResults = fallbackRerankChunks(hybridResults);
      rerankingStrategy = "fallback";
    } else if (provider === "gemini") {
      rerankingStrategy = "gemini";
      const runGeminiRerank = deps.rerankChunks ?? rerankChunks;
      try {
        rerankedResults = await runGeminiRerank(question, hybridResults);
      } catch (error) {
        if (
          error instanceof ApiError &&
          [429, 503].includes(error.statusCode)
        ) {
          console.warn(
            "Gemini reranking unavailable. Using fallback reranking."
          );
          rerankedResults = fallbackRerankChunks(hybridResults);
          rerankingStrategy = "fallback";
        } else {
          throw error;
        }
      }
    } else {
      rerankingStrategy = "fastembed";
      const runFastEmbedRerank =
        deps.rerankWithFastEmbed ?? rerankWithFastEmbed;
      try {
        rerankedResults = await runFastEmbedRerank(question, hybridResults, {
          signal: options.signal,
        });
      } catch (error) {
        if (isAbortError(error) || options.signal?.aborted) {
          throw error;
        }
        const message =
          error instanceof Error ? error.message : String(error);
        console.warn(
          `FastEmbed reranking unavailable (${message}). Using fallback reranking.`
        );
        rerankedResults = fallbackRerankChunks(hybridResults);
        rerankingStrategy = "fallback";
      }
    }
  }

  throwIfAborted(options.signal, "Question answering canceled by client");

  const baseMaxChunks =
    options.maxContextChunks ?? resolveDefaultMaxContextChunks();
  const { selectedChunks, effectiveMaxChunks } =
    selectContextChunksWithSiblingTables(rerankedResults, baseMaxChunks);

  const context = buildContext(selectedChunks, effectiveMaxChunks);
  const runGenerateGemini = deps.generateAnswer ?? generateAnswer;
  const runGenerateOllama = deps.generateOllamaAnswer ?? generateAnswerWithLocalQwen35;
  const runVerify =
    deps.verifyAnswer ??
    ((
      q: string,
      gen: GeneratedAnswer,
      ctx: ReturnType<typeof buildContext>,
      verifyOpts?: { signal?: AbortSignal }
    ) =>
      verifyAnswer(q, gen, ctx, {
        ...(options.verificationProvider
          ? { provider: options.verificationProvider }
          : {}),
        ...(verifyOpts?.signal ?? options.signal
          ? { signal: verifyOpts?.signal ?? options.signal }
          : {}),
      }));

  const fallbackEnabled =
    options.allowOllamaFallback === true ||
    process.env.QA_ALLOW_OLLAMA_FALLBACK === "true";

  let generatedAnswer: GeneratedAnswer;
  let answerProvider: "ollama" | "gemini" | "ollama_fallback" | "unavailable" =
    primaryProvider;

  if (primaryProvider === "ollama") {
    try {
      generatedAnswer = await runGenerateOllama(question, context, {
        signal: options.signal,
      });
    } catch (error) {
      if (isAbortError(error) || options.signal?.aborted) {
        throw error;
      }
      const errorMessage =
        error instanceof Error ? error.message : String(error);
      return buildGenerationUnavailableResult({
        question,
        errorMessage,
        rerankingStrategy,
        sources: context.sources,
      });
    }
  } else {
    try {
      generatedAnswer = await runGenerateGemini(question, context);
    } catch (error) {
      if (error instanceof ApiError && [429, 503].includes(error.statusCode)) {
        if (fallbackEnabled) {
          console.warn(
            `Gemini generation unavailable (${error.statusCode}). Using explicitly configured Ollama fallback.`
          );
          const runFallbackGen =
            deps.generateFallbackAnswer ??
            ((p: { question: string; context: ReturnType<typeof buildContext> }) =>
              generateAnswerWithOllama({ question: p.question, context: p.context }));
          generatedAnswer = await runFallbackGen({ question, context });
          answerProvider = "ollama_fallback";
        } else {
          return buildGenerationUnavailableResult({
            question,
            errorMessage: error.message,
            rerankingStrategy,
            sources: context.sources,
          });
        }
      } else {
        throw error;
      }
    }
  }

  throwIfAborted(options.signal, "Question answering canceled by client");
  const verification = await runVerify(question, generatedAnswer, context, {
    signal: options.signal,
  });

  const insufficientEvidence =
    generatedAnswer.insufficientEvidence === true ||
    verification.sources.length === 0 ||
    /do not provide enough information|does not contain|do not contain any information|no mention of|not mention|no information regarding|not provided in|couldn't find relevant|insufficient/i.test(
      verification.answer
    );

  return {
    question,
    answer: verification.answer,
    isVerified: verification.isVerified,
    isCitationValid: verification.isCitationValid,
    insufficientEvidence,
    rerankingStrategy,
    answerProvider,
    sources: verification.sources,
    verificationErrors: verification.verificationErrors,
    verifiedCalculations: verification.verifiedCalculations,
    numericalGrounding: verification.numericalGrounding,
  };
}
