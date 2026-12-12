
import prisma from "../src/config/database.js";
import { approveAttachment } from "../src/services/storage/approved-storage.service.js";

async function testAttachmentApproval() {
  try {
    const attachment = await prisma.attachment.findUnique({
      where: {
        id: "acbac581-0f95-4f90-88ec-5264e4b9132b",
      },
    });

    if (!attachment) {
      throw new Error("Attachment not found.");
    }

    console.log("Filename:", attachment.originalName);
    console.log("Scan status:", attachment.scanStatus);
    console.log("Approval status:", attachment.approvalStatus);

    const result = await approveAttachment(attachment.id);

    console.log("\n--- APPROVAL RESULT ---");
    console.log(result);

    const updatedAttachment = await prisma.attachment.findUnique({
      where: { id: attachment.id },
    });

    console.log("\n--- DATABASE VERIFICATION ---");
    console.log("Scan status:", updatedAttachment?.scanStatus);
    console.log("Approval status:", updatedAttachment?.approvalStatus);
    console.log("Approved storage path:", updatedAttachment?.approvedStoragePath);
    console.log("Approved at:", updatedAttachment?.approvedAt);

  } catch (error) {
    console.error("Attachment approval test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testAttachmentApproval();
