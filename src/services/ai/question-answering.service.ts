
import { hybridSearch } from "../retrieval/hybrid-search.service.js";
import { rerankChunks } from "../retrieval/reranking.service.js";
import { buildContext } from "./context-builder.service.js";
import { generateAnswer } from "./answer-generation.service.js";
import { verifyAnswer } from "./answer-verification.service.js";

export interface QuestionAnsweringResult {
  question: string;
  answer: string;
  isVerified: boolean;
  isCitationValid: boolean;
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
  if (!question.trim()) {
    throw new Error("Question cannot be empty");
  }

  // 1. Retrieve relevant chunks using hybrid search
  const hybridResults = await hybridSearch(question, 10);

  // 2. Rerank retrieved chunks based on relevance
  const rerankedResults = await rerankChunks(
    question,
    hybridResults
  );

  // 3. Build context from the most relevant chunks
  const context = buildContext(rerankedResults, 5);

  // 4. Generate an answer using Gemini
  const generatedAnswer = await generateAnswer(
    question,
    context
  );

  // 5. Verify the answer and its citations
  const verification = await verifyAnswer(
    question,
    generatedAnswer,
    context
  );

  return {
    question,
    answer: verification.answer,
    isVerified: verification.isVerified,
    isCitationValid: verification.isCitationValid,
    sources: verification.sources,
    verificationErrors: verification.verificationErrors,
  };
}
