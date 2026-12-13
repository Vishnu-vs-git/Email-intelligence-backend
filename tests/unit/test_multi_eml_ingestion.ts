import test from "node:test";
import assert from "node:assert/strict";
import { createHmac } from "node:crypto";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";

import { env } from "../../src/config/env.js";
import { resolveAuthenticatedActor } from "../../src/middlewares/auth.middleware.js";
import { validateEmlFile } from "../../src/utils/eml-validator.js";
import { parseEmlFile } from "../../src/services/email/email-parser.service.js";
import {
  detectFileSignatureFromBuffer,
  validatePdfStructure,
} from "../../src/services/security/file-validation.service.js";

const execFileAsync = promisify(execFile);

test("resolveAuthenticatedActor ignores untrusted client tenant/owner headers and verifies signed tokens", () => {
  const prevSecret = process.env.AUTH_TOKEN_SECRET;
  const prevReqAuth = process.env.REQUIRE_AUTH;

  try {
    process.env.AUTH_TOKEN_SECRET = "test-hmac-secret-123";
    process.env.REQUIRE_AUTH = "true";

    const spoofedReq = {
      headers: {
        "x-tenant-id": "evil-tenant",
        "x-owner-id": "evil-owner",
      },
      body: { tenantId: "evil-tenant", ownerId: "evil-owner" },
      query: { tenantId: "evil-tenant" },
    } as unknown as Parameters<typeof resolveAuthenticatedActor>[0];

    assert.throws(() => resolveAuthenticatedActor(spoofedReq), /Authentication is required/i);

    const payloadB64 = Buffer.from(
      JSON.stringify({ tenantId: "tenant-acme", ownerId: "alice", exp: Math.floor(Date.now() / 1000) + 300 })
    ).toString("base64url");
    const sigHex = createHmac("sha256", "test-hmac-secret-123")
      .update(payloadB64)
      .digest("hex");

    const authedReq = {
      headers: {
        authorization: `Bearer ${payloadB64}.${sigHex}`,
        "x-tenant-id": "spoofed-other-tenant",
      },
      body: { tenantId: "spoofed-other-tenant", ownerId: "bob" },
    } as unknown as Parameters<typeof resolveAuthenticatedActor>[0];

    const actor = resolveAuthenticatedActor(authedReq);
    assert.equal(actor.tenantId, "tenant-acme");
    assert.equal(actor.ownerId, "alice");
    assert.equal(actor.authSource, "bearer_token");
  } finally {
    process.env.AUTH_TOKEN_SECRET = prevSecret;
    process.env.REQUIRE_AUTH = prevReqAuth;
  }
});

test("EML validator accepts emails missing From and Subject headers when RFC headers exist", () => {
  assert.doesNotThrow(() =>
    validateEmlFile({
      originalname: "no-sender.eml",
      mimetype: "message/rfc822",
      buffer: Buffer.from("To: team@example.com\r\nDate: Sun, 13 Dec 2026 12:00:00 +0000\r\nMIME-Version: 1.0\r\n\r\nBody"),
    })
  );
});

test("parseEmlFile extracts CC, BCC, MIME structure, inline attachments, and missing headers cleanly", async () => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), "eml-parser-unit-"));
  try {
    const boundary = "----=_Part_12345";
    const emlContent = [
      "Message-ID: <msg-001@example.test>",
      "To: a@example.com",
      "Cc: cc1@example.com, cc2@example.com",
      "Bcc: bcc1@example.com",
      "Date: Sun, 13 Dec 2026 12:00:00 +0000",
      "MIME-Version: 1.0",
      `Content-Type: multipart/mixed; boundary="${boundary}"`,
      "",
      `--${boundary}`,
      "Content-Type: text/plain; charset=utf-8",
      "",
      "Hello team.",
      `--${boundary}`,
      "Content-Type: application/octet-stream; name=\"dup.pdf\"",
      "Content-Transfer-Encoding: base64",
      "Content-Disposition: inline; filename=\"dup.pdf\"",
      "Content-ID: <cid-1>",
      "",
      Buffer.from("%PDF-1.4\n%inline").toString("base64"),
      `--${boundary}`,
      "Content-Type: application/pdf; name=\"dup.pdf\"",
      "Content-Transfer-Encoding: base64",
      "Content-Disposition: attachment; filename=\"dup.pdf\"",
      "",
      Buffer.from("%PDF-1.4\n%attach").toString("base64"),
      `--${boundary}--`,
      "",
    ].join("\r\n");

    const emlPath = path.join(tmpDir, "test.eml");
    await writeFile(emlPath, emlContent, "utf8");

    const parsed = await parseEmlFile(emlPath);
    assert.equal(parsed.from, undefined);
    assert.equal(parsed.subject, undefined);
    assert.deepEqual(parsed.to, ["a@example.com"]);
    assert.deepEqual(parsed.cc, ["cc1@example.com", "cc2@example.com"]);
    assert.deepEqual(parsed.bcc, ["bcc1@example.com"]);
    assert.equal(parsed.attachments.length, 2);
    assert.equal(parsed.attachments[0].attachmentIndex, 0);
    assert.equal(parsed.attachments[0].contentDisposition, "inline");
    assert.equal(parsed.attachments[1].attachmentIndex, 1);
    assert.equal(parsed.attachments[1].contentDisposition, "attachment");
    assert.equal(parsed.mimeStructure.attachmentCount, 2);
  } finally {
    await rm(tmpDir, { recursive: true, force: true });
  }
});

test("file signature detector & PyMuPDF validator separate valid, encrypted, corrupted, and non-PDF files", async () => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), "pdf-sig-unit-"));
  try {
    const validPath = path.join(tmpDir, "valid.pdf");
    const encPath = path.join(tmpDir, "encrypted.pdf");
    const corruptPath = path.join(tmpDir, "corrupt.pdf");
    const pngPath = path.join(tmpDir, "pic.png");

    await execFileAsync(env.pythonBin, [
      "-c",
      [
        "import fitz, sys",
        "d1 = fitz.open(); d1.new_page().insert_text((72,72), 'Valid PDF'); d1.save(sys.argv[1]); d1.close()",
        "d2 = fitz.open(); d2.new_page().insert_text((72,72), 'Secret'); d2.save(sys.argv[2], encryption=fitz.PDF_ENCRYPT_AES_128, owner_pw='o', user_pw='u'); d2.close()",
      ].join("; "),
      validPath,
      encPath,
    ]);
    await writeFile(corruptPath, Buffer.from("%PDF-1.4\n1 0 obj\n<< /Broken "));
    await writeFile(pngPath, Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00]));

    assert.equal(detectFileSignatureFromBuffer(await readFile(validPath)).isPdfSignature, true);
    assert.equal(detectFileSignatureFromBuffer(await readFile(pngPath)).detectedMimeType, "image/png");
    assert.equal(detectFileSignatureFromBuffer(await readFile(pngPath)).isPdfSignature, false);

    const validRes = await validatePdfStructure(validPath);
    const encRes = await validatePdfStructure(encPath);
    const corruptRes = await validatePdfStructure(corruptPath);
    const pngRes = await validatePdfStructure(pngPath);

    assert.equal(validRes.status, "VALID_PDF");
    assert.equal(validRes.pageCount, 1);
    assert.equal(encRes.status, "ENCRYPTED_PDF");
    assert.equal(encRes.isEncrypted, true);
    assert.equal(corruptRes.status, "CORRUPTED_PDF");
    assert.equal(pngRes.status, "NON_PDF");
  } finally {
    await rm(tmpDir, { recursive: true, force: true });
  }
});
