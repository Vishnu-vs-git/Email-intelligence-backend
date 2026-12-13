import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";
import { validateAttachmentIntegrity } from "../attachment/attachment-integrity.service.js";
import { scanFileWithClamAV, type ClamAVScanResult } from "./clamav.service.js";

export interface SecureAttachmentOptions {
  scanner?: (filePath: string) => Promise<ClamAVScanResult>;
}

export async function secureAttachment(
  attachmentId: string,
  options: SecureAttachmentOptions = {}
) {
  const attachment = await prisma.attachment.findUnique({
    where: { id: attachmentId },
  });

  if (!attachment) {
    throw new ApiError(404, "Attachment record not found.");
  }

  const scanner = options.scanner ?? scanFileWithClamAV;

  await prisma.attachment.update({
    where: { id: attachmentId },
    data: {
      scanStatus: "SCANNING",
      scanResult: null,
      scannedAt: null,
    },
  });

  try {
    // Stage 1: Verify byte integrity, SHA-256, and content signature (plus PDF structure if PDF).
    const integrityResult = await validateAttachmentIntegrity(attachmentId);

    const basicFileIntegrityOk =
      integrityResult.checks.fileExists &&
      integrityResult.checks.fileSizeMatches &&
      integrityResult.checks.hashMatches;

    if (!basicFileIntegrityOk) {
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
          detectedMimeType: integrityResult.detectedMimeType,
          isPdf: integrityResult.isPdfSignature,
          scanResult: JSON.stringify(scanResult),
          scannedAt: new Date(),
        },
      });

      return {
        attachmentId,
        status: "ERROR" as const,
        isPdf: integrityResult.isPdfSignature,
        pdfStatus: integrityResult.pdfStatus,
        message: "Attachment file integrity validation failed.",
        details: integrityResult,
      };
    }

    // Stage 2: Run ClamAV malware scan on BOTH PDF and non-PDF attachments.
    const clamavResult = await scanner(attachment.storagePath);

    if (clamavResult.status !== "CLEAN") {
      const scanStatus =
        clamavResult.status === "INFECTED" ? "INFECTED" : "ERROR";

      const scanResult = {
        stage: "CLAMAV_SCAN",
        status: clamavResult.status,
        message: clamavResult.message,
        detectedMimeType: integrityResult.detectedMimeType,
        isPdf: integrityResult.isPdfSignature,
        pdfStatus: integrityResult.pdfStatus,
      };

      await prisma.attachment.update({
        where: { id: attachmentId },
        data: {
          scanStatus,
          detectedMimeType: integrityResult.detectedMimeType,
          isPdf: integrityResult.isPdfSignature,
          approvalStatus: "REJECTED",
          scanResult: JSON.stringify(scanResult),
          scannedAt: new Date(),
        },
      });

      return {
        attachmentId,
        status: scanStatus,
        isPdf: integrityResult.isPdfSignature,
        pdfStatus: integrityResult.pdfStatus,
        message: clamavResult.message,
        integrityValidated: true,
      };
    }

    // Stage 3: Separate PDF structural gate (ENCRYPTED_PDF / CORRUPTED_PDF rejected from approval).
    if (integrityResult.isPdfSignature && !integrityResult.checks.validPdfStructure) {
      const scanResult = {
        stage: "PDF_STRUCTURAL_VALIDATION",
        status: integrityResult.pdfStatus ?? "CORRUPTED_PDF",
        clamav: clamavResult,
        errors: integrityResult.errors,
        checks: integrityResult.checks,
      };

      await prisma.attachment.update({
        where: { id: attachmentId },
        data: {
          scanStatus: "ERROR",
          detectedMimeType: integrityResult.detectedMimeType,
          isPdf: true,
          approvalStatus: "REJECTED",
          scanResult: JSON.stringify(scanResult),
          scannedAt: new Date(),
        },
      });

      return {
        attachmentId,
        status: "ERROR" as const,
        isPdf: true,
        pdfStatus: integrityResult.pdfStatus,
        message:
          integrityResult.errors[0] ||
          `PDF structural validation failed (${integrityResult.pdfStatus}).`,
        details: integrityResult,
      };
    }

    // Benign non-PDF attachments are CLEAN malware-wise but marked REJECTED for PDF extraction.
    const isCleanNonPdf = !integrityResult.isPdfSignature;
    const scanResult = {
      stage: "SECURITY_COMPLETE",
      clamav: clamavResult,
      detectedMimeType: integrityResult.detectedMimeType,
      isPdf: integrityResult.isPdfSignature,
      pdfStatus: integrityResult.pdfStatus,
      pageCount: integrityResult.pageCount,
      policyNote: isCleanNonPdf
        ? "Clean non-PDF attachment retained in quarantine; excluded from PDF extraction."
        : null,
    };

    await prisma.attachment.update({
      where: { id: attachmentId },
      data: {
        scanStatus: "CLEAN",
        detectedMimeType: integrityResult.detectedMimeType,
        isPdf: integrityResult.isPdfSignature,
        ...(isCleanNonPdf ? { approvalStatus: "REJECTED" } : {}),
        scanResult: JSON.stringify(scanResult),
        scannedAt: new Date(),
      },
    });

    return {
      attachmentId,
      status: "CLEAN" as const,
      isPdf: integrityResult.isPdfSignature,
      pdfStatus: integrityResult.pdfStatus,
      pageCount: integrityResult.pageCount,
      detectedMimeType: integrityResult.detectedMimeType,
      message: clamavResult.message,
      integrityValidated: true,
    };
  } catch (error) {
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
