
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
  status: "PENDING";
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

  // 2. Parse the EML file.
  const parsedEmail = await parseEmlFile(email.storagePath);

  // 3. Process each attachment.
  const results: ExtractedAttachmentResult[] = [];

  for (const attachment of parsedEmail.attachments) {
    const originalName = attachment.filename || "unnamed-attachment";

    // 4. Save the attachment in quarantine.
    const storageResult = await storeAttachmentInQuarantine({
      buffer: attachment.content,
      originalName,
    });

    try {
      // 5. Save attachment metadata in PostgreSQL.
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

      results.push({
        id: savedAttachment.id,
        originalName: savedAttachment.originalName,
        mimeType: savedAttachment.mimeType ?? "application/octet-stream",
        fileSize: storageResult.fileSize,
        status: "PENDING",
      });
    } catch (error) {
      // 6. Clean up the stored file if database persistence fails.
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
