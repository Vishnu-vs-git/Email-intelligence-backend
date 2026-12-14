import prisma from "../../config/database.js";
import {
  hybridSearch,
  type HybridSearchDependencies,
  type HybridSearchResult,
} from "../retrieval/hybrid-search.service.js";
import type { RetrievalFilters } from "../retrieval/vector-search.service.js";
import { rerankChunks } from "../retrieval/reranking.service.js";
import { fallbackRerankChunks } from "../retrieval/fallback-reranking.service.js";
import { buildContext, type ContextSource } from "./context-builder.service.js";
import { generateAnswer, type GeneratedAnswer } from "./answer-generation.service.js";
import { generateAnswerWithOllama } from "./ollama-answer-generation.test-service.js";
import {
  verifyAnswer,
  type AnswerVerificationResult,
  type NumericalGroundingBreakdown,
} from "./answer-verification.service.js";
import type { VerifiedCalculation } from "./financial-calculator.service.js";
import { ApiError } from "../../utils/api-error.js";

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
  generateAnswer?: (query: string, context: ReturnType<typeof buildContext>) => Promise<GeneratedAnswer>;
  generateFallbackAnswer?: (params: {
    question: string;
    context: ReturnType<typeof buildContext>;
  }) => Promise<GeneratedAnswer>;
  verifyAnswer?: (
    query: string,
    generatedAnswer: GeneratedAnswer,
    context: ReturnType<typeof buildContext>
  ) => Promise<AnswerVerificationResult>;
}

export interface QuestionAnsweringOptions {
  filters?: RetrievalFilters;
  maxContextChunks?: number;
  allowOllamaFallback?: boolean;
  deps?: QuestionAnsweringDependencies;
}

export interface QuestionAnsweringResult {
  question: string;
  answer: string;
  isVerified: boolean;
  isCitationValid: boolean;
  insufficientEvidence: boolean;
  generationUnavailable?: boolean;
  rerankingStrategy: "gemini" | "fallback";
  answerProvider?: "gemini" | "ollama_fallback" | "unavailable";
  sources: ContextSource[];
  verificationErrors: string[];
  verifiedCalculations: VerifiedCalculation[];
  numericalGrounding: NumericalGroundingBreakdown;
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

export async function answerQuestion(
  question: string,
  options: QuestionAnsweringOptions = {}
): Promise<QuestionAnsweringResult> {
  if (!question.trim()) {
    throw new Error("Question cannot be empty");
  }

  const deps = options.deps ?? {};
  const checkAccess = deps.verifyDocumentAccess ?? defaultVerifyDocumentAccess;
  if (options.filters?.documentId) {
    await checkAccess(
      options.filters.documentId,
      options.filters.tenantId,
      options.filters.ownerId
    );
  }

  const runHybrid = deps.hybridSearch ?? hybridSearch;
  const hybridResults = await runHybrid(question, 10, options.filters);

  if (hybridResults.length === 0) {
    const emptyContext = buildContext([], 5);
    const runGenerate = deps.generateAnswer ?? generateAnswer;
    const emptyAnswer = await runGenerate(question, emptyContext);
    return {
      question,
      answer: emptyAnswer.answer,
      isVerified: false,
      isCitationValid: false,
      insufficientEvidence: true,
      rerankingStrategy: "fallback",
      answerProvider: "gemini",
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
  let rerankingStrategy: "gemini" | "fallback" = "gemini";

  const runRerank = deps.rerankChunks ?? rerankChunks;
  try {
    rerankedResults = await runRerank(question, hybridResults);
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

  const siblingCount = rerankedResults.filter(
    (r) => r.expansionSource === "sibling_table"
  ).length;
  const effectiveMaxChunks =
    options.maxContextChunks ??
    (siblingCount > 0 ? Math.min(10, 5 + siblingCount) : 5);

  const context = buildContext(rerankedResults, effectiveMaxChunks);
  const runGenerate = deps.generateAnswer ?? generateAnswer;
  const runVerify = deps.verifyAnswer ?? verifyAnswer;

  const fallbackEnabled =
    options.allowOllamaFallback === true ||
    process.env.QA_ALLOW_OLLAMA_FALLBACK === "true";

  let generatedAnswer: GeneratedAnswer;
  let answerProvider: "gemini" | "ollama_fallback" | "unavailable" = "gemini";

  try {
    generatedAnswer = await runGenerate(question, context);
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
        return {
          question,
          answer: `Answer generation is temporarily unavailable (${error.message}). Relevant document excerpts were retrieved in sources.`,
          isVerified: false,
          isCitationValid: false,
          insufficientEvidence: false,
          generationUnavailable: true,
          rerankingStrategy,
          answerProvider: "unavailable",
          sources: context.sources,
          verificationErrors: [error.message],
          verifiedCalculations: [],
          numericalGrounding: {
            directFigures: [],
            derivedFigures: [],
            ungroundedFigures: [],
          },
        };
      }
    } else {
      throw error;
    }
  }

  const verification = await runVerify(question, generatedAnswer, context);

  const insufficientEvidence =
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
