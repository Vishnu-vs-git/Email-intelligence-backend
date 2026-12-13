import { createHash, randomUUID } from "node:crypto";
import { unlink } from "node:fs/promises";

import prisma from "../../config/database.js";
import type { AuthenticatedActor } from "../../middlewares/auth.middleware.js";
import { ApiError } from "../../utils/api-error.js";
import { validateEmlFile } from "../../utils/eml-validator.js";
import { storeEmlInQuarantine } from "../storage/quarantine.service.js";
import { scanFileWithClamAV, type ClamAVScanResult } from "../security/clamav.service.js";

export interface EmlUploadInput {
  originalname: string;
  mimetype: string;
  buffer: Buffer;
}

export interface EmlUploadResult {
  id: string;
  uploadOccurrenceId: string;
  batchId: string | null;
  originalName: string;
  fileSize: number;
  fileHash: string;
  deduplicated: boolean;
  scanStatus: "CLEAN" | "INFECTED" | "ERROR" | "PENDING" | "SCANNING";
  status: string;
}

export interface MultiEmlBatchItemOutcome {
  originalName: string;
  success: boolean;
  result?: EmlUploadResult;
  error?: string;
}

export interface MultiEmlBatchUploadResult {
  batchId: string;
  totalSubmitted: number;
  succeededCount: number;
  failedCount: number;
  deduplicatedCount: number;
  items: MultiEmlBatchItemOutcome[];
}

export interface UploadEmlOptions {
  actor?: AuthenticatedActor;
  batchId?: string | null;
  scanner?: (filePath: string) => Promise<ClamAVScanResult>;
}

const DEFAULT_LOCAL_ACTOR: AuthenticatedActor = {
  tenantId: "local:org",
  ownerId: "local:operator",
  authSource: "local_operator",
};

function isUniqueConstraintError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    "code" in error &&
    (error as { code?: unknown }).code === "P2002"
  );
}

export async function uploadEmlFile(
  file: EmlUploadInput,
  options: UploadEmlOptions = {}
): Promise<EmlUploadResult> {
  validateEmlFile(file);

  const actor = options.actor ?? DEFAULT_LOCAL_ACTOR;
  const scanner = options.scanner ?? scanFileWithClamAV;
  const batchId = options.batchId ?? null;
  const fileHash = createHash("sha256").update(file.buffer).digest("hex");

  const maxAttempts = 3;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    let createdNewEmailId: string | undefined;
    let newlyStoredPath: string | undefined;

    try {
      const txResult = await prisma.$transaction(async (tx) => {
        await tx.$executeRawUnsafe(
          `SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))`,
          `${actor.tenantId}:${actor.ownerId}`,
          `eml:${fileHash}`
        );

        const existingEmail = await tx.email.findUnique({
          where: {
            tenantId_ownerId_fileHash: {
              tenantId: actor.tenantId,
              ownerId: actor.ownerId,
              fileHash,
            },
          },
        });

        if (existingEmail) {
          const occurrence = await tx.emailUploadOccurrence.create({
            data: {
              emailId: existingEmail.id,
              tenantId: actor.tenantId,
              ownerId: actor.ownerId,
              batchId,
              uploadedFilename: file.originalname,
              declaredMimeType: file.mimetype,
              fileSize: BigInt(file.buffer.length),
              fileHash,
              deduplicated: true,
            },
          });

          return {
            isNew: false as const,
            email: existingEmail,
            occurrence,
          };
        }

        return { isNew: true as const };
      });

      if (!txResult.isNew) {
        if (txResult.email.scanStatus === "INFECTED") {
          throw new ApiError(422, "This EML file was previously flagged as infected.");
        }
        return {
          id: txResult.email.id,
          uploadOccurrenceId: txResult.occurrence.id,
          batchId,
          originalName: txResult.email.originalName,
          fileSize: file.buffer.length,
          fileHash,
          deduplicated: true,
          scanStatus: txResult.email.scanStatus,
          status: txResult.email.status,
        };
      }

      // Store quarantined EML on disk only for new content in this scope.
      const quarantineResult = await storeEmlInQuarantine({
        buffer: file.buffer,
        originalName: file.originalname,
      });
      newlyStoredPath = quarantineResult.storagePath;

      const createdRecords = await prisma.$transaction(async (tx) => {
        await tx.$executeRawUnsafe(
          `SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))`,
          `${actor.tenantId}:${actor.ownerId}`,
          `eml:${fileHash}`
        );

        const raceEmail = await tx.email.findUnique({
          where: {
            tenantId_ownerId_fileHash: {
              tenantId: actor.tenantId,
              ownerId: actor.ownerId,
              fileHash,
            },
          },
        });

        if (raceEmail) {
          const occurrence = await tx.emailUploadOccurrence.create({
            data: {
              emailId: raceEmail.id,
              tenantId: actor.tenantId,
              ownerId: actor.ownerId,
              batchId,
              uploadedFilename: file.originalname,
              declaredMimeType: file.mimetype,
              fileSize: BigInt(file.buffer.length),
              fileHash,
              deduplicated: true,
            },
          });
          return { isNew: false as const, email: raceEmail, occurrence };
        }

        const email = await tx.email.create({
          data: {
            tenantId: actor.tenantId,
            ownerId: actor.ownerId,
            originalName: file.originalname,
            storagePath: quarantineResult.storagePath,
            fileHash: quarantineResult.fileHash,
            to: [],
            status: "UPLOADED",
            scanStatus: "SCANNING",
          },
        });

        const occurrence = await tx.emailUploadOccurrence.create({
          data: {
            emailId: email.id,
            tenantId: actor.tenantId,
            ownerId: actor.ownerId,
            batchId,
            uploadedFilename: file.originalname,
            declaredMimeType: file.mimetype,
            fileSize: BigInt(quarantineResult.fileSize),
            fileHash: quarantineResult.fileHash,
            deduplicated: false,
          },
        });

        return { isNew: true as const, email, occurrence };
      });

      if (!createdRecords.isNew) {
        await unlink(quarantineResult.storagePath).catch(() => {});
        return {
          id: createdRecords.email.id,
          uploadOccurrenceId: createdRecords.occurrence.id,
          batchId,
          originalName: createdRecords.email.originalName,
          fileSize: file.buffer.length,
          fileHash,
          deduplicated: true,
          scanStatus: createdRecords.email.scanStatus,
          status: createdRecords.email.status,
        };
      }

      createdNewEmailId = createdRecords.email.id;

      // Scan new EML with ClamAV in quarantine.
      const scanResult = await scanner(quarantineResult.storagePath);

      await prisma.email.update({
        where: { id: createdRecords.email.id },
        data: {
          scanStatus: scanResult.status,
          scanResult: JSON.stringify({
            stage: "CLAMAV_SCAN",
            status: scanResult.status,
            message: scanResult.message,
          }),
          scannedAt: new Date(),
        },
      });

      if (scanResult.status === "INFECTED") {
        throw new ApiError(422, "The uploaded EML file contains malware.");
      }
      if (scanResult.status === "ERROR") {
        throw new ApiError(503, scanResult.message);
      }

      return {
        id: createdRecords.email.id,
        uploadOccurrenceId: createdRecords.occurrence.id,
        batchId,
        originalName: createdRecords.email.originalName,
        fileSize: quarantineResult.fileSize,
        fileHash: quarantineResult.fileHash,
        deduplicated: false,
        scanStatus: "CLEAN",
        status: "UPLOADED",
      };
    } catch (error) {
      if (!createdNewEmailId && newlyStoredPath) {
        await unlink(newlyStoredPath).catch(() => {});
      }

      if (isUniqueConstraintError(error) && attempt < maxAttempts) {
        continue;
      }

      throw error;
    }
  }

  throw new ApiError(409, "Concurrent EML upload conflict persisted after retries.");
}

export async function uploadMultipleEmlFiles(
  files: EmlUploadInput[],
  options: Omit<UploadEmlOptions, "batchId"> = {}
): Promise<MultiEmlBatchUploadResult> {
  if (!Array.isArray(files) || files.length === 0) {
    throw new ApiError(400, "Please upload at least one EML file.");
  }

  const batchId = randomUUID();
  const items: MultiEmlBatchItemOutcome[] = [];

  for (const file of files) {
    try {
      const result = await uploadEmlFile(file, {
        ...options,
        batchId,
      });
      items.push({
        originalName: file.originalname,
        success: true,
        result,
      });
    } catch (error) {
      items.push({
        originalName: file.originalname,
        success: false,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  return {
    batchId,
    totalSubmitted: files.length,
    succeededCount: items.filter((i) => i.success).length,
    failedCount: items.filter((i) => !i.success).length,
    deduplicatedCount: items.filter((i) => i.success && i.result?.deduplicated).length,
    items,
  };
}
