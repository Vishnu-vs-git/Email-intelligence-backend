import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createHash } from "node:crypto";
import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";
import {
  detectFileSignatureFromPath,
  validatePdfStructure,
  type PdfValidationStatus,
} from "../security/file-validation.service.js";

export interface AttachmentIntegrityResult {
  attachmentId: string;
  fileName: string;
  isValid: boolean;
  detectedMimeType: string;
  isPdfSignature: boolean;
  pdfStatus: PdfValidationStatus | null;
  pageCount: number | null;
  checks: {
    fileExists: boolean;
    fileSizeMatches: boolean;
    hashMatches: boolean;
    validPdfSignature: boolean;
    validPdfStructure: boolean;
  };
  actualFileSize: number;
  actualFileHash: string;
  errors: string[];
}

async function calculateFileHash(filePath: string): Promise<string> {
  const hash = createHash("sha256");
  const fileStream = createReadStream(filePath);
  for await (const chunk of fileStream) {
    hash.update(chunk);
  }
  return hash.digest("hex");
}

export async function validateAttachmentIntegrity(
  attachmentId: string
): Promise<AttachmentIntegrityResult> {
  const attachment = await prisma.attachment.findUnique({
    where: { id: attachmentId },
  });

  if (!attachment) {
    throw new ApiError(404, "Attachment record not found.");
  }

  const errors: string[] = [];
  let fileExists = false;
  let actualFileSize = 0;
  let actualFileHash = "";
  let detectedMimeType = "application/octet-stream";
  let isPdfSignature = false;
  let pdfStatus: PdfValidationStatus | null = null;
  let pageCount: number | null = null;
  let validPdfStructure = false;

  try {
    const fileStats = await stat(attachment.storagePath);
    if (!fileStats.isFile()) {
      throw new Error("Stored attachment path is not a file.");
    }

    fileExists = true;
    actualFileSize = fileStats.size;
    actualFileHash = await calculateFileHash(attachment.storagePath);

    const sig = await detectFileSignatureFromPath(attachment.storagePath);
    detectedMimeType = sig.detectedMimeType;
    isPdfSignature = sig.isPdfSignature;

    if (isPdfSignature) {
      const structural = await validatePdfStructure(attachment.storagePath);
      pdfStatus = structural.status;
      pageCount = structural.pageCount;
      validPdfStructure = structural.status === "VALID_PDF";

      if (structural.status === "ENCRYPTED_PDF") {
        errors.push(
          structural.error || "Attachment is an encrypted PDF and cannot be processed."
        );
      } else if (structural.status !== "VALID_PDF") {
        errors.push(
          structural.error || `PDF structural validation failed (${structural.status}).`
        );
      }
    }
  } catch (error) {
    if (
      typeof error === "object" &&
      error !== null &&
      "code" in error &&
      error.code === "ENOENT"
    ) {
      errors.push("Attachment file does not exist in quarantine.");
    } else {
      throw error;
    }
  }

  const fileSizeMatches =
    fileExists && BigInt(actualFileSize) === attachment.fileSize;
  const hashMatches =
    fileExists && actualFileHash === attachment.fileHash;

  if (fileExists && !fileSizeMatches) {
    errors.push("Attachment file size does not match database metadata.");
  }
  if (fileExists && !hashMatches) {
    errors.push("Attachment SHA-256 hash does not match database metadata.");
  }

  const isValid =
    fileExists &&
    fileSizeMatches &&
    hashMatches &&
    (!isPdfSignature || validPdfStructure);

  return {
    attachmentId: attachment.id,
    fileName: attachment.originalName,
    isValid,
    detectedMimeType,
    isPdfSignature,
    pdfStatus,
    pageCount,
    checks: {
      fileExists,
      fileSizeMatches,
      hashMatches,
      validPdfSignature: isPdfSignature,
      validPdfStructure: isPdfSignature ? validPdfStructure : false,
    },
    actualFileSize,
    actualFileHash,
    errors,
  };
}
