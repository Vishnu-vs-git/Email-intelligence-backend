
import path from "node:path";

interface UploadedFile {
  originalname: string;
  mimetype: string;
  buffer: Buffer;
}

const ALLOWED_EXTENSION = ".eml";

const ALLOWED_MIME_TYPES = [
  "message/rfc822",
  "application/octet-stream",
];

export function validateEmlFile(file: UploadedFile): void {
  // 1. Validate filename extension.
  const extension = path.extname(file.originalname).toLowerCase();

  if (extension !== ALLOWED_EXTENSION) {
    throw new Error("Only .eml files are allowed");
  }

  // 2. Validate MIME type.
  if (!ALLOWED_MIME_TYPES.includes(file.mimetype)) {
    throw new Error("Invalid EML file MIME type");
  }

  // 3. Validate file content.
  if (!file.buffer || file.buffer.length === 0) {
    throw new Error("Uploaded file is empty");
  }

  // 4. Check for basic email header structure.
  const content = file.buffer.toString("utf8", 0, Math.min(file.buffer.length, 8192));

  const hasEmailHeaders =
    /^From:.*$/im.test(content) ||
    /^Subject:.*$/im.test(content) ||
    /^MIME-Version:.*$/im.test(content);

  if (!hasEmailHeaders) {
    throw new Error("Uploaded file does not appear to contain email headers");
  }
}
