
import { unlink } from "node:fs/promises";

import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";
import { validateEmlFile } from "../../utils/eml-validator.js";
import { storeEmlInQuarantine } from "../storage/quarantine.service.js";
import { scanFileWithClamAV } from "../security/clamav.service.js";

interface EmlUploadInput {
  originalname: string;
  mimetype: string;
  buffer: Buffer;
}

export interface EmlUploadResult {
  id: string;
  originalName: string;
  fileSize: number;
  status: "UPLOADED";
}

export async function uploadEmlFile(
  file: EmlUploadInput
): Promise<EmlUploadResult> {
  // 1. Validate the EML file.
  validateEmlFile(file);

  // 2. Store the file in quarantine.
  const quarantineResult = await storeEmlInQuarantine({
    buffer: file.buffer,
    originalName: file.originalname,
  });

  let emailId: string | undefined;

  try {
    // 3. Create the email record with PENDING scan status.
    const email = await prisma.email.create({
      data: {
        originalName: file.originalname,
        storagePath: quarantineResult.storagePath,
        fileHash: quarantineResult.fileHash,
        to: [],
        status: "UPLOADED",
        scanStatus: "PENDING",
      },
    });

    emailId = email.id;

    // 4. Mark the email as currently scanning.
    await prisma.email.update({
      where: { id: email.id },
      data: {
        scanStatus: "SCANNING",
      },
    });

    // 5. Scan the EML file using ClamAV.
    const scanResult = await scanFileWithClamAV(
      quarantineResult.storagePath
    );

    // 6. Save the scan result in PostgreSQL.
    await prisma.email.update({
      where: { id: email.id },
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

    // 7. Reject infected files.
    if (scanResult.status === "INFECTED") {
      throw new ApiError(
        422,
        "The uploaded EML file contains malware."
      );
    }

    // 8. Reject scanning errors.
    if (scanResult.status === "ERROR") {
      throw new ApiError(
        503,
        scanResult.message
      );
    }

    // 9. Return success only when the scan is CLEAN.
    return {
      id: email.id,
      originalName: email.originalName,
      fileSize: quarantineResult.fileSize,
      status: "UPLOADED",
    };
  } catch (error) {
    // 10. Clean up only when no database record was created.
    // Keep the file if a record exists so scanning can be retried.
    if (!emailId) {
      try {
        await unlink(quarantineResult.storagePath);
      } catch (cleanupError) {
        console.error(
          "Failed to remove orphaned EML file:",
          cleanupError
        );
      }
    }

    // 11. Handle duplicate EML uploads.
    if (
      typeof error === "object" &&
      error !== null &&
      "code" in error &&
      error.code === "P2002"
    ) {
      throw new ApiError(
        409,
        "This EML file has already been uploaded."
      );
    }

    throw error;
  }
}
