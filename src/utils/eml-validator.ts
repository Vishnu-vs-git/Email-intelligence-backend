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
  "message/global",
];

export function validateEmlFile(file: UploadedFile): void {
  // 1. Validate filename extension.
  const extension = path.extname(file.originalname).toLowerCase();

  if (extension !== ALLOWED_EXTENSION) {
    throw new Error("Only .eml files are allowed");
  }

  // 2. Validate MIME type when declared (clients may upload .eml as text/plain or octet-stream).
  const normalizedMime = file.mimetype.split(";")[0].trim().toLowerCase();
  if (!ALLOWED_MIME_TYPES.includes(normalizedMime)) {
    throw new Error("Invalid EML file MIME type");
  }

  // 3. Validate file content.
  if (!file.buffer || file.buffer.length === 0) {
    throw new Error("Uploaded file is empty");
  }

  // 4. Check for RFC-5322 / MIME header structure (allows missing From or Subject).
  const content = file.buffer.toString("utf8", 0, Math.min(file.buffer.length, 16384));

  const hasEmailHeaders =
    /^(?:From|To|Cc|Bcc|Subject|Date|Message-ID|MIME-Version|Content-Type|Received):.*$/im.test(
      content
    );

  if (!hasEmailHeaders) {
    throw new Error("Uploaded file does not appear to contain email headers");
  }
}
