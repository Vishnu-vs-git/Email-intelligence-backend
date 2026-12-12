
import prisma from "../src/config/database.js";
import { scanFileWithClamAV } from "../src/services/security/clamav.service.js";

async function testClamAV() {
  try {
    const attachment = await prisma.attachment.findFirst({
      where: {
        originalName: "Financial.pdf",
      },
      orderBy: {
        createdAt: "desc",
      },
    });

    if (!attachment) {
      throw new Error("Financial.pdf attachment not found.");
    }

    console.log("Scanning:", attachment.originalName);

    const result = await scanFileWithClamAV(attachment.storagePath);

    console.log("\n--- CLAMAV SCAN RESULT ---");
    console.log("Status:", result.status);
    console.log("Message:", result.message);
  } catch (error) {
    console.error("ClamAV test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testClamAV();
