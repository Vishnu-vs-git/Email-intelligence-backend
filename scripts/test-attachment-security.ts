
import prisma from "../src/config/database.js";
import { secureAttachment } from "../src/services/security/attachment-security.service.js";

async function testAttachmentSecurity() {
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

    console.log("Attachment:", attachment.originalName);
    console.log("Attachment ID:", attachment.id);

    const result = await secureAttachment(attachment.id);

    console.log("\n--- SECURITY WORKFLOW RESULT ---");
    console.log("Status:", result.status);
    console.log("Message:", result.message);

    // Verify the updated database record.
    const updatedAttachment = await prisma.attachment.findUnique({
      where: {
        id: attachment.id,
      },
    });

    console.log("\n--- DATABASE VERIFICATION ---");
    console.log("Scan status:", updatedAttachment?.scanStatus);
    console.log("Scan result:", updatedAttachment?.scanResult);
    console.log("Scanned at:", updatedAttachment?.scannedAt);
  } catch (error) {
    console.error("Attachment security test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testAttachmentSecurity();
