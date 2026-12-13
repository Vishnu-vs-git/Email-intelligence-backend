import { hybridSearch } from "../retrieval/hybrid-search.service.js";
import type { RetrievalFilters } from "../retrieval/vector-search.service.js";
import { rerankChunks } from "../retrieval/reranking.service.js";
import { fallbackRerankChunks } from "../retrieval/fallback-reranking.service.js";
import { buildContext, type ContextSource } from "./context-builder.service.js";
import { generateAnswer } from "./answer-generation.service.js";
import {
  verifyAnswer,
  type NumericalGroundingBreakdown,
} from "./answer-verification.service.js";
import type { VerifiedCalculation } from "./financial-calculator.service.js";
import { ApiError } from "../../utils/api-error.js";

export interface QuestionAnsweringOptions {
  filters?: RetrievalFilters;
  maxContextChunks?: number;
}

export interface QuestionAnsweringResult {
  question: string;
  answer: string;
  isVerified: boolean;
  isCitationValid: boolean;
  insufficientEvidence: boolean;
  rerankingStrategy: "gemini" | "fallback";
  sources: ContextSource[];
  verificationErrors: string[];
  verifiedCalculations: VerifiedCalculation[];
  numericalGrounding: NumericalGroundingBreakdown;
}

export async function answerQuestion(
  question: string,
  options: QuestionAnsweringOptions = {}
): Promise<QuestionAnsweringResult> {
  if (!question.trim()) {
    throw new Error("Question cannot be empty");
  }

  const hybridResults = await hybridSearch(question, 10, options.filters);

  if (hybridResults.length === 0) {
    const emptyContext = buildContext([], 5);
    const emptyAnswer = await generateAnswer(question, emptyContext);
    return {
      question,
      answer: emptyAnswer.answer,
      isVerified: false,
      isCitationValid: false,
      insufficientEvidence: true,
      rerankingStrategy: "fallback",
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

  try {
    rerankedResults = await rerankChunks(question, hybridResults);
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

  const context = buildContext(rerankedResults, options.maxContextChunks ?? 5);
  const generatedAnswer = await generateAnswer(question, context);
  const verification = await verifyAnswer(question, generatedAnswer, context);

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
    sources: verification.sources,
    verificationErrors: verification.verificationErrors,
    verifiedCalculations: verification.verifiedCalculations,
    numericalGrounding: verification.numericalGrounding,
  };
}
