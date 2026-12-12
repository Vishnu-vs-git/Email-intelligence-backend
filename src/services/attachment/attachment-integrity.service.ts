
import { createReadStream } from "node:fs";
import { open, stat } from "node:fs/promises";
import { createHash } from "node:crypto";
import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";

export interface AttachmentIntegrityResult {
  attachmentId: string;
  fileName: string;
  isValid: boolean;
  checks: {
    fileExists: boolean;
    fileSizeMatches: boolean;
    hashMatches: boolean;
    validPdfSignature: boolean;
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
  // 1. Retrieve attachment metadata from PostgreSQL.
  const attachment = await prisma.attachment.findUnique({
    where: { id: attachmentId },
  });

  if (!attachment) {
    throw new ApiError(404, "Attachment record not found.");
  }

  const errors: string[] = [];

  // 2. Check whether the file exists.
  let fileExists = false;
  let actualFileSize = 0;
  let actualFileHash = "";
  let validPdfSignature = false;

  try {
    const fileStats = await stat(attachment.storagePath);

    if (!fileStats.isFile()) {
      throw new Error("Stored attachment path is not a file.");
    }

    fileExists = true;
    actualFileSize = fileStats.size;

    // 3. Read the beginning of the file to check its PDF signature.
    const fileHandle = await open(attachment.storagePath, "r");

    try {
      const headerBuffer = Buffer.alloc(1024);
      const { bytesRead } = await fileHandle.read(
        headerBuffer,
        0,
        headerBuffer.length,
        0
      );

      const header = headerBuffer.subarray(0, bytesRead);

      // PDF header should appear at or near the beginning.
      validPdfSignature = header.indexOf(Buffer.from("%PDF-")) !== -1;
    } finally {
      await fileHandle.close();
    }

    // 4. Calculate the actual SHA-256 hash.
    actualFileHash = await calculateFileHash(attachment.storagePath);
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

  // 5. Compare actual size with the database value.
  const fileSizeMatches =
    fileExists &&
    BigInt(actualFileSize) === attachment.fileSize;

  // 6. Compare actual hash with the database hash.
  const hashMatches =
    fileExists &&
    actualFileHash === attachment.fileHash;

  // 7. Collect validation errors.
  if (fileExists && !fileSizeMatches) {
    errors.push("Attachment file size does not match database metadata.");
  }

  if (fileExists && !hashMatches) {
    errors.push("Attachment SHA-256 hash does not match database metadata.");
  }

  if (fileExists && !validPdfSignature) {
    errors.push("Attachment does not contain a valid PDF header.");
  }

  // 8. Return integrity validation results.
  const isValid =
    fileExists &&
    fileSizeMatches &&
    hashMatches &&
    validPdfSignature;

  return {
    attachmentId: attachment.id,
    fileName: attachment.originalName,
    isValid,
    checks: {
      fileExists,
      fileSizeMatches,
      hashMatches,
      validPdfSignature,
    },
    actualFileSize,
    actualFileHash,
    errors,
  };
}
