import prisma from "../src/config/database.js";
import { hybridSearch } from "../src/services/retrieval/hybrid-search.service.js";
import { rerankChunks } from "../src/services/retrieval/reranking.service.js";
import { buildContext } from "../src/services/ai/context-builder.service.js";

async function testContextBuilder() {
  try {
    const query = "What is cloud computing?";

    console.log("User query:", query);

    // 1. Hybrid search
    const hybridResults = await hybridSearch(query, 5);

    // 2. Reranking
    const rerankedResults = await rerankChunks(query, hybridResults);

    // 3. Context assembly
    const context = buildContext(rerankedResults, 5);

    console.log("\nAssembled context:");
    console.log(context.contextText);

    console.log("\nSource metadata:");
    console.log(JSON.stringify(context.sources, null, 2));

    console.log("\nTotal chunks:", context.totalChunks);
  } catch (error) {
    console.error("Context builder test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testContextBuilder();