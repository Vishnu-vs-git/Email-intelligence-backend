import { execFile } from "node:child_process";
import { open, stat } from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
import { env } from "../../config/env.js";

const execFileAsync = promisify(execFile);

const PDF_VALIDATOR_SCRIPT = path.resolve(
  path.dirname(env.pythonMainScript),
  "pdf_validate.py"
);

export type PdfValidationStatus =
  | "VALID_PDF"
  | "ENCRYPTED_PDF"
  | "CORRUPTED_PDF"
  | "NON_PDF"
  | "FILE_MISSING";

export interface FileSignatureInfo {
  detectedMimeType: string;
  isPdfSignature: boolean;
}

export interface PdfStructuralValidationResult {
  exists: boolean;
  isPdfSignature: boolean;
  status: PdfValidationStatus;
  isEncrypted: boolean;
  pageCount: number | null;
  validatedPages?: number | null;
  corruptedPage?: number | null;
  error: string | null;
}

/**
 * Inspects actual bytes (never filename or declared email MIME) to determine
 * whether the buffer starts with a supported binary/text file signature.
 */
export function detectFileSignatureFromBuffer(buffer: Buffer): FileSignatureInfo {
  const head = buffer.subarray(0, Math.min(buffer.length, 1024));

  if (head.indexOf(Buffer.from("%PDF-")) !== -1) {
    return { detectedMimeType: "application/pdf", isPdfSignature: true };
  }

  if (
    head.length >= 8 &&
    head.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))
  ) {
    return { detectedMimeType: "image/png", isPdfSignature: false };
  }

  if (head.length >= 3 && head[0] === 0xff && head[1] === 0xd8 && head[2] === 0xff) {
    return { detectedMimeType: "image/jpeg", isPdfSignature: false };
  }

  if (
    head.length >= 6 &&
    (head.subarray(0, 6).equals(Buffer.from("GIF87a")) ||
      head.subarray(0, 6).equals(Buffer.from("GIF89a")))
  ) {
    return { detectedMimeType: "image/gif", isPdfSignature: false };
  }

  if (head.length >= 4 && head[0] === 0x50 && head[1] === 0x4b && head[2] === 0x03 && head[3] === 0x04) {
    return { detectedMimeType: "application/zip", isPdfSignature: false };
  }

  if (head.length > 0) {
    let binaryControlBytes = 0;
    for (const byte of head) {
      if (byte === 0 || (byte < 0x20 && byte !== 0x09 && byte !== 0x0a && byte !== 0x0d)) {
        binaryControlBytes += 1;
      }
    }
    if (binaryControlBytes === 0) {
      return { detectedMimeType: "text/plain", isPdfSignature: false };
    }
  }

  return { detectedMimeType: "application/octet-stream", isPdfSignature: false };
}

export async function detectFileSignatureFromPath(
  filePath: string
): Promise<FileSignatureInfo> {
  const stats = await stat(filePath);
  if (!stats.isFile()) {
    throw new Error("Stored attachment path is not a file.");
  }

  const handle = await open(filePath, "r");
  try {
    const headerBuffer = Buffer.alloc(1024);
    const { bytesRead } = await handle.read(
      headerBuffer,
      0,
      headerBuffer.length,
      0
    );
    return detectFileSignatureFromBuffer(headerBuffer.subarray(0, bytesRead));
  } finally {
    await handle.close();
  }
}

/**
 * Invokes PyMuPDF structural validation on a file with a %PDF- signature.
 * Distinguishes VALID_PDF, ENCRYPTED_PDF, CORRUPTED_PDF, NON_PDF, and FILE_MISSING.
 */
export async function validatePdfStructure(
  filePath: string
): Promise<PdfStructuralValidationResult> {
  const { stdout } = await execFileAsync(
    env.pythonBin,
    [PDF_VALIDATOR_SCRIPT, "--pdf", filePath],
    {
      windowsHide: true,
      timeout: 30_000,
    }
  );

  const parsed = JSON.parse(stdout) as {
    exists: boolean;
    is_pdf_signature: boolean;
    status: PdfValidationStatus;
    is_encrypted?: boolean;
    page_count?: number | null;
    validated_pages?: number | null;
    corrupted_page?: number | null;
    error?: string | null;
  };

  return {
    exists: Boolean(parsed.exists),
    isPdfSignature: Boolean(parsed.is_pdf_signature),
    status: parsed.status,
    isEncrypted: Boolean(parsed.is_encrypted),
    pageCount:
      typeof parsed.page_count === "number" ? parsed.page_count : null,
    validatedPages:
      typeof parsed.validated_pages === "number" ? parsed.validated_pages : null,
    corruptedPage:
      typeof parsed.corrupted_page === "number" ? parsed.corrupted_page : null,
    error: parsed.error ?? null,
  };
}
