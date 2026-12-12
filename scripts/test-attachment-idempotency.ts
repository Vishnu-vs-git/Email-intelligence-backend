import prisma from "../src/config/database.js";
import { extractAndStoreAttachments } from "../src/services/email/attachment-extraction.service.js";

async function testIdempotency() {
  try {
    const email = await prisma.email.findFirst({
      where: {
        originalName: {
          contains: ".eml",
        },
      },
      orderBy: {
        createdAt: "desc",
      },
    });

    if (!email) {
      throw new Error("Email record not found.");
    }

    console.log("Email ID:", email.id);

    console.log("\n--- FIRST EXTRACTION ---");
    const firstResult = await extractAndStoreAttachments(email.id);
    console.log(firstResult);

    console.log("\n--- SECOND EXTRACTION ---");
    const secondResult = await extractAndStoreAttachments(email.id);
    console.log(secondResult);

    const attachmentCount = await prisma.attachment.count({
      where: {
        emailId: email.id,
      },
    });

    console.log("\n--- DATABASE VERIFICATION ---");
    console.log("Attachment count:", attachmentCount);
    console.log("First extraction count:", firstResult.length);
    console.log("Second extraction count:", secondResult.length);

  } catch (error) {
    console.error("Idempotency test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testIdempotency();