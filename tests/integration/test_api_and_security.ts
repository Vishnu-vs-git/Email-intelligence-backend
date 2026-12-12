import "dotenv/config";
import assert from "node:assert/strict";
import http from "node:http";
import test from "node:test";

import prisma from "../../src/config/database.js";
import app from "../../src/app.js";
import { createOrReuseDocumentForAttachment } from "../../src/repositories/document.repository.js";

test("Security gate rejects unapproved or infected attachment registration", async () => {
  const email = await prisma.email.findFirst();
  assert.ok(email, "Expected at least one email record in DB");

  const tempAtt = await prisma.attachment.create({
    data: {
      emailId: email.id,
      originalName: "unapproved-test.pdf",
      mimeType: "application/pdf",
      fileSize: BigInt(1234),
      fileHash: `unapproved-test-${Date.now()}`,
      storagePath: "quarantine/attachments/nonexistent.pdf",
      scanStatus: "INFECTED",
      approvalStatus: "PENDING",
    },
  });

  try {
    await assert.rejects(
      () => createOrReuseDocumentForAttachment(tempAtt.id),
      /Only CLEAN and APPROVED attachments/
    );
  } finally {
    await prisma.attachment.delete({ where: { id: tempAtt.id } });
  }
});

test("API exposes emails, documents, status, and extraction endpoints", async () => {
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;

  try {
    const emailsResp = await fetch(`http://127.0.0.1:${port}/api/emails`);
    assert.equal(emailsResp.status, 200);
    const emailsJson = (await emailsResp.json()) as { success: boolean; data: unknown[] };
    assert.equal(emailsJson.success, true);
    assert.ok(Array.isArray(emailsJson.data));

    const docsResp = await fetch(`http://127.0.0.1:${port}/api/documents`);
    assert.equal(docsResp.status, 200);
    const docsJson = (await docsResp.json()) as { success: boolean; data: Array<{ id: string }> };
    assert.equal(docsJson.success, true);
    assert.ok(Array.isArray(docsJson.data));

    if (docsJson.data.length > 0) {
      const docId = docsJson.data[0].id;
      const statusResp = await fetch(`http://127.0.0.1:${port}/api/documents/${docId}/status`);
      assert.equal(statusResp.status, 200);
      const extResp = await fetch(`http://127.0.0.1:${port}/api/documents/${docId}/extraction`);
      assert.equal(extResp.status, 200);
    }

    const notFoundResp = await fetch(
      `http://127.0.0.1:${port}/api/documents/00000000-0000-0000-0000-000000000000/status`
    );
    assert.equal(notFoundResp.status, 404);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await prisma.$disconnect();
  }
});
