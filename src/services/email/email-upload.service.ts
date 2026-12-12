
import { validateEmlFile } from "../../utils/eml-validator.js";
import { storeEmlInQuarantine } from "../storage/quarantine.service.js";

interface EmlUploadInput {
  originalname: string;
  mimetype: string;
  buffer: Buffer;
}

export interface EmlUploadResult {
  originalName: string;
  storedName: string;
  storagePath: string;
  fileHash: string;
  fileSize: number;
  status: "UPLOADED";
}

export async function uploadEmlFile(
  file: EmlUploadInput
): Promise<EmlUploadResult> {
  // 1. Validate the uploaded EML file.
  validateEmlFile(file);

  // 2. Save the validated file in quarantine.
  const quarantineResult = await storeEmlInQuarantine({
    buffer: file.buffer,
    originalName: file.originalname,
  });

  // 3. Return upload metadata.
  return {
    originalName: file.originalname,
    storedName: quarantineResult.storedName,
    storagePath: quarantineResult.storagePath,
    fileHash: quarantineResult.fileHash,
    fileSize: quarantineResult.fileSize,
    status: "UPLOADED",
  };
}
