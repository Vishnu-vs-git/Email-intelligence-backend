
import { unlink } from "node:fs/promises";
import prisma from "../../config/database.js";
import { ApiError } from "../../utils/api-error.js";
import { validateEmlFile } from "../../utils/eml-validator.js";
import { storeEmlInQuarantine } from "../storage/quarantine.service.js";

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
  // 1. Validate the uploaded EML file.
  validateEmlFile(file);

  // 2. Store the file in quarantine.
  const quarantineResult = await storeEmlInQuarantine({
    buffer: file.buffer,
    originalName: file.originalname,
  });

  try {
    // 3. Save email metadata in PostgreSQL.
    const email = await prisma.email.create({
      data: {
        originalName: file.originalname,
        storagePath: quarantineResult.storagePath,
        fileHash: quarantineResult.fileHash,
        to: [],
        status: "UPLOADED",
      },
    });

    // 4. Return the public upload result.
    return {
      id: email.id,
      originalName: email.originalName,
      fileSize: quarantineResult.fileSize,
      status: "UPLOADED",
    };
  } catch (error) {
    // 5. Remove the quarantined file if database persistence fails.
    try {
      await unlink(quarantineResult.storagePath);
    } catch (cleanupError) {
      console.error("Failed to remove orphaned quarantine file:", cleanupError);
    }

    // 6. Handle duplicate EML uploads.
    if (
      typeof error === "object" &&
      error !== null &&
      "code" in error &&
      error.code === "P2002"
    ) {
      throw new ApiError(409, "This EML file has already been uploaded.");
    }

    throw error;
  }
}
