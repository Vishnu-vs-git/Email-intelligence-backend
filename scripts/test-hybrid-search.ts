import prisma from "../src/config/database.js";
import { hybridSearch } from "../src/services/retrieval/hybrid-search.service.js";

async function testHybridSearch() {
  try {
    const query = "What is cloud computing?";

    console.log("Searching for:", query);

    const results = await hybridSearch(query, 5);

    console.log("\nHybrid search results:");

    for (const result of results) {
      console.log("--------------------------------");
      console.log("Document:", result.documentName);
      console.log("Page:", result.pageNumber);
      console.log("Content:", result.content);
      console.log("RRF Score:", result.rrfScore);
      console.log("Vector Rank:", result.vectorRank ?? "Not found");
      console.log("Keyword Rank:", result.keywordRank ?? "Not found");
    }

    console.log("\nTotal results:", results.length);
  } catch (error) {
    console.error("Hybrid search failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testHybridSearch();