
import "dotenv/config";

import prisma from "../src/config/database.js";
import { generateEmbedding } from "../src/services/embedding/embedding.service.js";
import { storeEmbedding } from "../src/services/embedding/vector.service.js";

async function testVectorStorage() {
  try {
    const sampleText =
      "Cloud computing provides scalable computing resources over the internet.";

    console.log("Creating test records...");

    // 1. Create Email
    const email = await prisma.email.create({
      data: {
        originalName: "test-email.eml",
        storagePath: "test/email/test-email.eml",
        fileHash: `test-email-${Date.now()}`,
        to: [],
      },
    });

    // 2. Create Attachment
    const attachment = await prisma.attachment.create({
      data: {
        emailId: email.id,
        originalName: "test-document.pdf",
        fileSize: BigInt(1024),
        fileHash: `test-attachment-${Date.now()}`,
        storagePath: "test/attachments/test-document.pdf",
      },
    });

    // 3. Create Document
    const document = await prisma.document.create({
      data: {
        attachmentId: attachment.id,
        originalName: "test-document.pdf",
        storageUrl: "test/document/test-document.pdf",
        fileHash: `test-document-${Date.now()}`,
      },
    });

    // 4. Create DocumentPage
    const page = await prisma.documentPage.create({
      data: {
        documentId: document.id,
        pageNumber: 1,
        extractedText: sampleText,
      },
    });

    // 5. Create DocumentChunk
    const chunk = await prisma.documentChunk.create({
      data: {
        documentPageId: page.id,
        chunkIndex: 0,
        content: sampleText,
      },
    });

    console.log("Test records created.");
    console.log("Chunk ID:", chunk.id);

    // 6. Generate Gemini embedding
    console.log("Generating Gemini embedding...");

    const embedding = await generateEmbedding(
      chunk.content,
      "RETRIEVAL_DOCUMENT"
    );

    console.log("Embedding dimensions:", embedding.length);

    // 7. Store embedding in PostgreSQL
    console.log("Storing embedding in PostgreSQL...");

    await storeEmbedding(chunk.id, embedding);

    console.log("Embedding stored successfully!");
    console.log("Chunk ID:", chunk.id);

  } catch (error) {
    console.error("Vector storage test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testVectorStorage();
