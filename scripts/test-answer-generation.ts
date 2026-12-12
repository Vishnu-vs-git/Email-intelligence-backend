
import prisma from "../src/config/database.js";
import { hybridSearch } from "../src/services/retrieval/hybrid-search.service.js";
import { rerankChunks } from "../src/services/retrieval/reranking.service.js";
import { buildContext } from "../src/services/ai/context-builder.service.js";
import { generateAnswer } from "../src/services/ai/answer-generation.service.js";

async function testAnswerGeneration() {
  try {
    const query = "What is cloud computing?";

    console.log("User query:", query);

    // 1. Hybrid search
    const hybridResults = await hybridSearch(query, 5);

    // 2. Reranking
    const rerankedResults = await rerankChunks(query, hybridResults);

    // 3. Context assembly
    const context = buildContext(rerankedResults, 5);

    // 4. Generate answer
    const result = await generateAnswer(query, context);

    console.log("\nGenerated answer:");
    console.log(result.answer);

    console.log("\nSources:");
    console.log(JSON.stringify(result.sources, null, 2));

  } catch (error) {
    console.error("Answer generation failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testAnswerGeneration();
