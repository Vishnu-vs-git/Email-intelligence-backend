
import prisma from "../src/config/database.js";
import { hybridSearch } from "../src/services/retrieval/hybrid-search.service.js";
import { rerankChunks } from "../src/services/retrieval/reranking.service.js";
import { buildContext } from "../src/services/ai/context-builder.service.js";
import { generateAnswer } from "../src/services/ai/answer-generation.service.js";
import { verifyAnswer } from "../src/services/ai/answer-verification.service.js";

async function testAnswerVerification() {
  try {
    const query = "What is cloud computing?";

    console.log("User query:", query);

    // 1. Hybrid search
    const hybridResults = await hybridSearch(query, 5);

    // 2. Reranking
    const rerankedResults = await rerankChunks(query, hybridResults);

    // 3. Context assembly
    const context = buildContext(rerankedResults, 5);

    // 4. Answer generation
    const generatedAnswer = await generateAnswer(query, context);

    console.log("\nGenerated answer:");
    console.log(generatedAnswer.answer);

    // 5. Answer verification
    const verification = await verifyAnswer(
      query,
      generatedAnswer,
      context
    );

    console.log("\nVerification result:");
    console.log(JSON.stringify(verification, null, 2));

  } catch (error) {
    console.error("Answer verification failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testAnswerVerification();
