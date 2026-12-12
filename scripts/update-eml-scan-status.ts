import prisma from "../src/config/database.js";
import { scanFileWithClamAV } from "../src/services/security/clamav.service.js";

async function updateEmlScanStatus() {
  try {
    const email = await prisma.email.findUnique({
      where: {
        id: "09841dff-5912-4f8d-983a-5ba550cf114a",
      },
    });

    if (!email) {
      throw new Error("Email record not found.");
    }

    console.log("Scanning:", email.originalName);

    await prisma.email.update({
      where: { id: email.id },
      data: { scanStatus: "SCANNING" },
    });

    const result = await scanFileWithClamAV(email.storagePath);

    await prisma.email.update({
      where: { id: email.id },
      data: {
        scanStatus: result.status,
        scanResult: JSON.stringify({
          stage: "CLAMAV_SCAN",
          status: result.status,
          message: result.message,
        }),
        scannedAt: new Date(),
      },
    });

    console.log("\n--- SCAN RESULT ---");
    console.log("Status:", result.status);
    console.log("Message:", result.message);

    console.log("\n--- DATABASE VERIFICATION ---");

    const updatedEmail = await prisma.email.findUnique({
      where: { id: email.id },
    });

    console.log("Processing status:", updatedEmail?.status);
    console.log("Scan status:", updatedEmail?.scanStatus);
    console.log("Scan result:", updatedEmail?.scanResult);
    console.log("Scanned at:", updatedEmail?.scannedAt);
  } catch (error) {
    console.error("EML scan update failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

updateEmlScanStatus();