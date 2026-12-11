import prisma from "../src/config/database.js";
import { searchKeywordChunks } from "../src/services/retrieval/keyword-search.service.js";

async function testKeywordSearch() {
  try {
    const query = "What is cloud computing?";

    console.log("Searching for:", query);

    const results = await searchKeywordChunks(query, 5);

    console.log("\nKeyword search results:");

    for (const result of results) {
      console.log("--------------------------------");
      console.log("Document:", result.documentName);
      console.log("Page:", result.pageNumber);
      console.log("Content:", result.content);
      console.log("Keyword rank:", result.rank);
    }

    console.log("\nTotal results:", results.length);
  } catch (error) {
    console.error("Keyword search failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testKeywordSearch();