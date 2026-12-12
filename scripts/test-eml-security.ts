import prisma from "../src/config/database.js";
import { scanFileWithClamAV } from "../src/services/security/clamav.service.js";

async function testEmlSecurity() {
  try {
    const email = await prisma.email.findUnique({
      where: {
        id: "09841dff-5912-4f8d-983a-5ba550cf114a",
      },
    });

    if (!email) {
      throw new Error("Email record not found.");
    }

    console.log("Email:", email.originalName);
    console.log("Storage path:", email.storagePath);

    const result = await scanFileWithClamAV(email.storagePath);

    console.log("\n--- CLAMAV RESULT ---");
    console.log("Status:", result.status);
    console.log("Message:", result.message);
  } catch (error) {
    console.error("EML security test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testEmlSecurity();