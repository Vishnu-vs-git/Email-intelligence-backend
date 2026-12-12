
import { createHash } from "node:crypto";
import { unlink } from "node:fs/promises";

import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";
import { parseEmlFile } from "./email-parser.service.js";
import { storeAttachmentInQuarantine } from "../storage/attachment-quarantine.service.js";

export interface ExtractedAttachmentResult {
  id: string;
  originalName: string;
  mimeType: string;
  fileSize: number;
  status: "PENDING" | "SCANNING" | "CLEAN" | "INFECTED" | "ERROR";
}

export async function extractAndStoreAttachments(
  emailId: string
): Promise<ExtractedAttachmentResult[]> {
  // 1. Find the uploaded email in PostgreSQL.
  const email = await prisma.email.findUnique({
    where: { id: emailId },
  });

  if (!email) {
    throw new ApiError(404, "Email record not found.");
  }

  // 2. Verify that the EML passed malware scanning.
  if (email.scanStatus !== "CLEAN") {
    throw new ApiError(
      403,
      "Email cannot be processed because it has not passed malware scanning."
    );
  }

  // 3. Parse the EML file only after successful security validation.
  const parsedEmail = await parseEmlFile(email.storagePath);

  const results: ExtractedAttachmentResult[] = [];

  // 4. Process each extracted attachment.
  for (const attachment of parsedEmail.attachments) {
    const originalName = attachment.filename || "unnamed-attachment";

    // 5. Calculate the attachment SHA-256 hash.
    const fileHash = createHash("sha256")
      .update(attachment.content)
      .digest("hex");

    // 6. Check whether this attachment already exists.
    const existingAttachment = await prisma.attachment.findUnique({
      where: {
        emailId_fileHash: {
          emailId: email.id,
          fileHash,
        },
      },
    });

    // 7. Reuse an existing attachment instead of creating a duplicate.
    if (existingAttachment) {
      results.push({
        id: existingAttachment.id,
        originalName: existingAttachment.originalName,
        mimeType:
          existingAttachment.mimeType ?? "application/octet-stream",
        fileSize: Number(existingAttachment.fileSize),
        status: existingAttachment.scanStatus,
      });

      continue;
    }

    // 8. Store only new attachments in quarantine.
    const storageResult = await storeAttachmentInQuarantine({
      buffer: attachment.content,
      originalName,
    });

    try {
      // 9. Save attachment metadata in PostgreSQL.
      const savedAttachment = await prisma.attachment.create({
        data: {
          emailId: email.id,
          originalName,
          mimeType: attachment.contentType,
          fileSize: BigInt(storageResult.fileSize),
          fileHash: storageResult.fileHash,
          storagePath: storageResult.storagePath,
          scanStatus: "PENDING",
        },
      });

      // 10. Add the newly created attachment to the result.
      results.push({
        id: savedAttachment.id,
        originalName: savedAttachment.originalName,
        mimeType:
          savedAttachment.mimeType ?? "application/octet-stream",
        fileSize: storageResult.fileSize,
        status: savedAttachment.scanStatus,
      });
    } catch (error) {
      // 11. Remove the stored file if database persistence fails.
      try {
        await unlink(storageResult.storagePath);
      } catch (cleanupError) {
        console.error(
          "Failed to remove orphaned attachment:",
          cleanupError
        );
      }

      throw error;
    }
  }

  return results;
}
