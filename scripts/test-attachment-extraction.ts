
import prisma from "../src/config/database.js";
import { extractAndStoreAttachments } from "../src/services/email/attachment-extraction.service.js";

async function testAttachmentExtraction() {
  try {
    // 1. Retrieve the latest uploaded email.
    const email = await prisma.email.findFirst({
      orderBy: {
        createdAt: "desc",
      },
    });

    if (!email) {
      throw new Error("No uploaded email found.");
    }

    console.log("Email:", email.originalName);
    console.log("Email ID:", email.id);

    // 2. Extract and store attachments.
    const attachments = await extractAndStoreAttachments(email.id);

    // 3. Display extraction results.
    console.log("\n--- ATTACHMENT EXTRACTION RESULT ---");
    console.log("Total attachments:", attachments.length);

    for (const attachment of attachments) {
      console.log("\nAttachment:");
      console.log("ID:", attachment.id);
      console.log("Filename:", attachment.originalName);
      console.log("MIME type:", attachment.mimeType);
      console.log("Size:", attachment.fileSize);
      console.log("Status:", attachment.status);
    }

    // 4. Verify database records.
    const databaseAttachments = await prisma.attachment.findMany({
      where: {
        emailId: email.id,
      },
    });

    console.log("\n--- DATABASE VERIFICATION ---");
    console.log("Records found:", databaseAttachments.length);
  } catch (error) {
    console.error("Attachment extraction test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testAttachmentExtraction();
