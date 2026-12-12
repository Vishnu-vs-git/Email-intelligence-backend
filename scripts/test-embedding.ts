
import "dotenv/config";

import { generateEmbedding } from "../src/services/embedding/embedding.service.js";
async function testEmbedding() {
  try {
    const sampleText =
      "Cloud computing provides scalable computing resources over the internet.";

    console.log("Generating Gemini embedding...");

    const vector = await generateEmbedding(
      sampleText,
      "RETRIEVAL_DOCUMENT"
    );

    console.log("Embedding generated successfully!");
    console.log("Vector dimensions:", vector.length);
    console.log("First 5 values:", vector.slice(0, 5));

  } catch (error) {
    console.error("Embedding generation failed:", error);
  }
}

testEmbedding();
