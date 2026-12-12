
import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";
import { validateAttachmentIntegrity } from "../attachment/attachment-integrity.service.js";
import { scanFileWithClamAV } from "./clamav.service.js";

export async function secureAttachment(attachmentId: string) {
  // 1. Find the attachment in PostgreSQL.
  const attachment = await prisma.attachment.findUnique({
    where: { id: attachmentId },
  });

  if (!attachment) {
    throw new ApiError(404, "Attachment record not found.");
  }

  // 2. Mark the attachment as currently being scanned.
  await prisma.attachment.update({
    where: { id: attachmentId },
    data: {
      scanStatus: "SCANNING",
      scanResult: null,
      scannedAt: null,
    },
  });

  try {
    // 3. Validate attachment integrity.
    const integrityResult =
      await validateAttachmentIntegrity(attachmentId);

    if (!integrityResult.isValid) {
      const scanResult = {
        stage: "INTEGRITY_VALIDATION",
        status: "FAILED",
        errors: integrityResult.errors,
        checks: integrityResult.checks,
      };

      await prisma.attachment.update({
        where: { id: attachmentId },
        data: {
          scanStatus: "ERROR",
          scanResult: JSON.stringify(scanResult),
          scannedAt: new Date(),
        },
      });

      return {
        attachmentId,
        status: "ERROR" as const,
        message: "Attachment integrity validation failed.",
        details: integrityResult,
      };
    }

    // 4. Run ClamAV only after integrity validation succeeds.
    const clamavResult = await scanFileWithClamAV(
      attachment.storagePath
    );

    // 5. Map ClamAV result to the database status.
    const scanStatus =
      clamavResult.status === "CLEAN"
        ? "CLEAN"
        : clamavResult.status === "INFECTED"
          ? "INFECTED"
          : "ERROR";

    const scanResult = {
      stage: "CLAMAV_SCAN",
      status: clamavResult.status,
      message: clamavResult.message,
      integrityValidated: true,
    };

    // 6. Persist the scan result.
    await prisma.attachment.update({
      where: { id: attachmentId },
      data: {
        scanStatus,
        scanResult: JSON.stringify(scanResult),
        scannedAt: new Date(),
      },
    });

    return {
      attachmentId,
      status: scanStatus,
      message: clamavResult.message,
      integrityValidated: true,
    };
  } catch (error) {
    // 7. Mark unexpected processing failures as ERROR.
    try {
      await prisma.attachment.update({
        where: { id: attachmentId },
        data: {
          scanStatus: "ERROR",
          scanResult: JSON.stringify({
            stage: "SECURITY_PROCESSING",
            status: "ERROR",
            message:
              error instanceof Error
                ? error.message
                : "Unknown security processing error.",
          }),
          scannedAt: new Date(),
        },
      });
    } catch (databaseError) {
      console.error(
        "Failed to persist attachment security error:",
        databaseError
      );
    }

    throw error;
  }
}
