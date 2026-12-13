import { createHash } from "node:crypto";
import { unlink } from "node:fs/promises";
import type { Prisma } from "@prisma/client";

import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";
import { parseEmlFile } from "./email-parser.service.js";
import { storeAttachmentInQuarantine } from "../storage/attachment-quarantine.service.js";
import { detectFileSignatureFromBuffer } from "../security/file-validation.service.js";

export interface ExtractedAttachmentResult {
  id: string;
  attachmentIndex: number;
  originalName: string;
  mimeType: string;
  detectedMimeType: string;
  isPdf: boolean;
  contentDisposition: string | null;
  fileSize: number;
  fileHash: string;
  status: "PENDING" | "SCANNING" | "CLEAN" | "INFECTED" | "ERROR";
}

export async function extractAndStoreAttachments(
  emailId: string
): Promise<ExtractedAttachmentResult[]> {
  const email = await prisma.email.findUnique({
    where: { id: emailId },
  });

  if (!email) {
    throw new ApiError(404, "Email record not found.");
  }

  if (email.scanStatus !== "CLEAN") {
    throw new ApiError(
      403,
      "Email cannot be processed because it has not passed malware scanning."
    );
  }

  const parsedEmail = await parseEmlFile(email.storagePath);

  // Persist parsed headers, body, and MIME structure onto the parent Email record.
  await prisma.email.update({
    where: { id: email.id },
    data: {
      messageId: parsedEmail.messageId ?? null,
      from: parsedEmail.from ?? null,
      to: parsedEmail.to,
      cc: parsedEmail.cc,
      bcc: parsedEmail.bcc,
      subject: parsedEmail.subject ?? null,
      receivedAt: parsedEmail.date ?? null,
      bodyText: parsedEmail.text ?? null,
      bodyHtml: typeof parsedEmail.html === "string" ? parsedEmail.html : null,
      mimeStructure: parsedEmail.mimeStructure as unknown as Prisma.InputJsonValue,
    },
  });

  const results: ExtractedAttachmentResult[] = [];

  for (const attachment of parsedEmail.attachments) {
    const originalName =
      attachment.filename || `unnamed-attachment-${attachment.attachmentIndex}`;
    const fileHash = createHash("sha256")
      .update(attachment.content)
      .digest("hex");
    const sig = detectFileSignatureFromBuffer(attachment.content);

    // Check idempotently by (emailId, attachmentIndex) inside an advisory-locked transaction for concurrency safety.
    const existing = await prisma.attachment.findUnique({
      where: {
        emailId_attachmentIndex: {
          emailId: email.id,
          attachmentIndex: attachment.attachmentIndex,
        },
      },
    });

    if (existing) {
      results.push({
        id: existing.id,
        attachmentIndex: existing.attachmentIndex,
        originalName: existing.originalName,
        mimeType: existing.mimeType ?? "application/octet-stream",
        detectedMimeType: existing.detectedMimeType ?? sig.detectedMimeType,
        isPdf: existing.isPdf,
        contentDisposition: existing.contentDisposition ?? null,
        fileSize: Number(existing.fileSize),
        fileHash: existing.fileHash,
        status: existing.scanStatus,
      });
      continue;
    }

    const storageResult = await storeAttachmentInQuarantine({
      buffer: attachment.content,
      originalName,
    });

    try {
      const saved = await prisma.$transaction(async (tx) => {
        await tx.$executeRawUnsafe(
          `SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))`,
          "att-extract",
          email.id
        );

        const raceExisting = await tx.attachment.findUnique({
          where: {
            emailId_attachmentIndex: {
              emailId: email.id,
              attachmentIndex: attachment.attachmentIndex,
            },
          },
        });
        if (raceExisting) {
          return { record: raceExisting, createdNew: false };
        }

        const created = await tx.attachment.create({
          data: {
            emailId: email.id,
            tenantId: email.tenantId,
            ownerId: email.ownerId,
            attachmentIndex: attachment.attachmentIndex,
            originalName,
            mimeType: attachment.contentType,
            detectedMimeType: sig.detectedMimeType,
            contentDisposition: attachment.contentDisposition ?? null,
            contentId: attachment.contentId ?? null,
            isPdf: sig.isPdfSignature,
            fileSize: BigInt(storageResult.fileSize),
            fileHash,
            storagePath: storageResult.storagePath,
            scanStatus: "PENDING",
          },
        });
        return { record: created, createdNew: true };
      });

      if (!saved.createdNew) {
        await unlink(storageResult.storagePath).catch(() => {});
      }

      results.push({
        id: saved.record.id,
        attachmentIndex: saved.record.attachmentIndex,
        originalName: saved.record.originalName,
        mimeType: saved.record.mimeType ?? "application/octet-stream",
        detectedMimeType: saved.record.detectedMimeType ?? sig.detectedMimeType,
        isPdf: saved.record.isPdf,
        contentDisposition: saved.record.contentDisposition ?? null,
        fileSize: Number(saved.record.fileSize),
        fileHash: saved.record.fileHash,
        status: saved.record.scanStatus,
      });
    } catch (error) {
      await unlink(storageResult.storagePath).catch((cleanupError) => {
        console.error("Failed to remove orphaned attachment:", cleanupError);
      });
      throw error;
    }
  }

  return results;
}
