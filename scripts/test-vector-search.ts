
import "dotenv/config";

import prisma from "../src/config/database.js";
import { searchSimilarChunks } from "../src/services/retrieval/vector-search.service.js";

async function testVectorSearch() {
  try {
    const question = "What is cloud computing?";

    console.log("Searching for:", question);

    const results = await searchSimilarChunks(question, 5);

    console.log("\nSearch results:");

    for (const result of results) {
      console.log("-----------------------------");
      console.log("Document:", result.documentName);
      console.log("Page:", result.pageNumber);
      console.log("Content:", result.content);
      console.log("Cosine distance:", result.distance);
    }

    console.log("\nTotal results:", results.length);
  } catch (error) {
    console.error("Vector search failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testVectorSearch();
