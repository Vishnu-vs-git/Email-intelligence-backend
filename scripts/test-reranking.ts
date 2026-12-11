
import prisma from "../src/config/database.js";
import { hybridSearch } from "../src/services/retrieval/hybrid-search.service.js";
import { rerankChunks } from "../src/services/retrieval/reranking.service.js";

async function testReranking() {
  try {
    const query = "What is cloud computing?";

    console.log("User query:", query);

    // Step 1: Retrieve chunks using hybrid search
    const hybridResults = await hybridSearch(query, 5);

    console.log("\nHybrid search results:", hybridResults.length);

    // Step 2: Rerank retrieved chunks using Gemini
    const rerankedResults = await rerankChunks(
      query,
      hybridResults
    );

    console.log("\nReranked results:");

    for (const result of rerankedResults) {
      console.log("--------------------------------");
      console.log("Document:", result.documentName);
      console.log("Page:", result.pageNumber);
      console.log("Content:", result.content);
      console.log("RRF Score:", result.rrfScore);
      console.log("Relevance Score:", result.relevanceScore);
    }

    console.log("\nTotal reranked results:", rerankedResults.length);
  } catch (error) {
    console.error("Reranking test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testReranking();
