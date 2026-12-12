
import { hybridSearch } from "../retrieval/hybrid-search.service.js";
import { rerankChunks } from "../retrieval/reranking.service.js";
import { fallbackRerankChunks } from "../retrieval/fallback-reranking.service.js";
import { buildContext } from "./context-builder.service.js";
import { generateAnswer } from "./answer-generation.service.js";
import { verifyAnswer } from "./answer-verification.service.js";
import { ApiError } from "../../utils/api-error.js";

export interface QuestionAnsweringResult {
  question: string;
  answer: string;
  isVerified: boolean;
  isCitationValid: boolean;
  rerankingStrategy: "gemini" | "fallback";
  sources: {
    sourceId: string;
    documentId: string;
    documentName: string;
    pageNumber: number;
    relevanceScore: number;
  }[];
  verificationErrors: string[];
}

export async function answerQuestion(
  question: string
): Promise<QuestionAnsweringResult> {
  // 1. Validate the question.
  if (!question.trim()) {
    throw new Error("Question cannot be empty");
  }

  // 2. Retrieve relevant chunks using hybrid search.
  const hybridResults = await hybridSearch(question, 10);

  // 3. Rerank retrieved chunks.
  let rerankedResults;
  let rerankingStrategy: "gemini" | "fallback" = "gemini";

  try {
    rerankedResults = await rerankChunks(
      question,
      hybridResults
    );
  } catch (error) {
    // Use fallback only for recognized AI availability errors.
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

  // 4. Build context from the most relevant chunks.
  const context = buildContext(rerankedResults, 5);

  // 5. Generate an answer using Gemini.
  const generatedAnswer = await generateAnswer(
    question,
    context
  );

  // 6. Verify the answer and its citations.
  const verification = await verifyAnswer(
    question,
    generatedAnswer,
    context
  );

  // 7. Return the final result.
  return {
    question,
    answer: verification.answer,
    isVerified: verification.isVerified,
    isCitationValid: verification.isCitationValid,
    rerankingStrategy,
    sources: verification.sources,
    verificationErrors: verification.verificationErrors,
  };
}
