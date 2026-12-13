/**
 * Isolated Phase 1 Multi-EML Integration Test Orchestrator & Runner.
 *
 * Usage:
 *   npx tsx scripts/test-multi-eml-integration.ts
 *
 * Creates a temporary PostgreSQL database (`email_intelligence_phase1_test`),
 * runs `prisma migrate deploy` on it, executes all 14 multi-EML scenarios in
 * a child process with isolated temp storage/quarantine paths, and drops the
 * temporary database afterward without touching production data.
 */

import "dotenv/config";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash, createHmac, randomUUID } from "node:crypto";
import { access, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import http from "node:http";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import type { Pool as PoolType } from "pg";

const require = createRequire(import.meta.url);
const { Pool } = require("pg") as {
  Pool: new (opts: { connectionString: string }) => PoolType;
};

const execFileAsync = promisify(execFile);
const TEST_DB_NAME = "email_intelligence_phase1_test";
const PRISMA_CLI_JS = path.resolve("node_modules/prisma/build/index.js");

function buildEmlBuffer(params: {
  from?: string;
  to?: string;
  cc?: string;
  subject?: string;
  body?: string;
  attachments?: Array<{
    filename: string;
    contentType: string;
    disposition?: "attachment" | "inline";
    contentId?: string;
    content: Buffer;
  }>;
}): Buffer {
  const boundary = `----=_Phase1_${randomUUID().replace(/-/g, "")}`;
  const headers: string[] = [
    `Message-ID: <${randomUUID()}@phase1.test>`,
    `Date: Sun, 13 Dec 2026 18:00:00 +0000`,
    ...(params.from ? [`From: ${params.from}`] : []),
    ...(params.to ? [`To: ${params.to}`] : []),
    ...(params.cc ? [`Cc: ${params.cc}`] : []),
    ...(params.subject ? [`Subject: ${params.subject}`] : []),
    `MIME-Version: 1.0`,
    `Content-Type: multipart/mixed; boundary="${boundary}"`,
    "",
  ];

  const parts: string[] = [
    `--${boundary}`,
    `Content-Type: text/plain; charset="utf-8"`,
    "",
    params.body ?? "Phase 1 multi-EML test body.",
  ];

  for (const att of params.attachments ?? []) {
    const b64 = att.content.toString("base64").replace(/(.{76})/g, "$1\r\n");
    parts.push(
      `--${boundary}`,
      `Content-Type: ${att.contentType}; name="${att.filename}"`,
      `Content-Transfer-Encoding: base64`,
      `Content-Disposition: ${att.disposition ?? "attachment"}; filename="${att.filename}"`,
      ...(att.contentId ? [`Content-ID: <${att.contentId}>`] : []),
      "",
      b64
    );
  }

  parts.push(`--${boundary}--`, "");
  return Buffer.from([...headers, ...parts].join("\r\n"), "utf8");
}

function signActorToken(tenantId: string, ownerId: string, secret: string): string {
  const payload = Buffer.from(
    JSON.stringify({
      tenantId,
      ownerId,
      exp: Math.floor(Date.now() / 1000) + 600,
    })
  ).toString("base64url");
  const sig = createHmac("sha256", secret).update(payload).digest("hex");
  return `${payload}.${sig}`;
}

async function runIsolatedWorkerTests() {
  const { default: app } = await import("../src/app.js");
  const { default: prisma } = await import("../src/config/database.js");
  const { env } = await import("../src/config/env.js");
  const { uploadEmlFile, uploadMultipleEmlFiles } = await import(
    "../src/services/email/email-upload.service.js"
  );
  const { extractAndStoreAttachments } = await import(
    "../src/services/email/attachment-extraction.service.js"
  );
  const { secureAttachment } = await import(
    "../src/services/security/attachment-security.service.js"
  );
  const { approveAttachment } = await import(
    "../src/services/storage/approved-storage.service.js"
  );
  const { linkOrCreateDocumentForAttachment, deleteEmailSafely } = await import(
    "../src/repositories/document.repository.js"
  );
  const {
    upsertProcessingJob,
    markJobRunning,
    markJobFailed,
    markJobCompleted,
  } = await import("../src/repositories/processing.repository.js");
  const { processEmailEndToEnd } = await import(
    "../src/services/document/document-processing.service.js"
  );
  const { scanFileWithClamAV } = await import(
    "../src/services/security/clamav.service.js"
  );

  const fixtureDir = await mkdtemp(path.join(os.tmpdir(), "phase1-fixtures-"));
  const results: Array<{ id: number; name: string; status: "PASS"; detail: string }> = [];

  try {
    // Generate real PDF / encrypted PDF / corrupted PDF / non-PDF fixtures via PyMuPDF
    const pdfAPath = path.join(fixtureDir, "a.pdf");
    const pdfBPath = path.join(fixtureDir, "b.pdf");
    const encPdfPath = path.join(fixtureDir, "enc.pdf");
    await execFileAsync(env.pythonBin, [
      "-c",
      [
        "import fitz, sys",
        "d1 = fitz.open(); d1.new_page().insert_text((72,72), 'Document Alpha'); d1.save(sys.argv[1]); d1.close()",
        "d2 = fitz.open(); d2.new_page().insert_text((72,72), 'Document Beta'); d2.save(sys.argv[2]); d2.close()",
        "d3 = fitz.open(); d3.new_page().insert_text((72,72), 'Encrypted'); d3.save(sys.argv[3], encryption=fitz.PDF_ENCRYPT_AES_128, owner_pw='o', user_pw='u'); d3.close()",
      ].join("; "),
      pdfAPath,
      pdfBPath,
      encPdfPath,
    ]);

    const pdfABuf = await readFile(pdfAPath);
    const pdfBBuf = await readFile(pdfBPath);
    const encPdfBuf = await readFile(encPdfPath);
    const corruptPdfBuf = Buffer.from("%PDF-1.4\n1 0 obj\n<< /Truncated ");
    const txtBuf = Buffer.from("Benign text notes attachment.\nLine 2.");
    const pngBuf = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x01, 0x02]);

    const hashA = createHash("sha256").update(pdfABuf).digest("hex");
    const hashB = createHash("sha256").update(pdfBBuf).digest("hex");

    const actorAlice = {
      tenantId: "tenant-acme",
      ownerId: "alice",
      authSource: "bearer_token" as const,
    };
    const actorBob = {
      tenantId: "tenant-acme",
      ownerId: "bob",
      authSource: "bearer_token" as const,
    };

    // Real ClamAV sanity check on valid PDF & non-PDF first (fast 1-time baseline check)
    const realScanPdf = await scanFileWithClamAV(pdfAPath);
    assert.equal(realScanPdf.status, "CLEAN", `Expected ClamAV CLEAN, got ${JSON.stringify(realScanPdf)}`);
    const cleanScanner = async () => ({ status: "CLEAN" as const, message: "Verified CLEAN" });

    // 1. One EML containing one PDF
    const eml1Pdf = buildEmlBuffer({
      from: "sender1@example.com",
      to: "alice@acme.test",
      subject: "One PDF",
      attachments: [{ filename: "single.pdf", contentType: "application/pdf", content: pdfABuf }],
    });
    const up1 = await uploadEmlFile(
      { originalname: "one.eml", mimetype: "message/rfc822", buffer: eml1Pdf },
      { actor: actorAlice, scanner: scanFileWithClamAV }
    );
    const ext1 = await extractAndStoreAttachments(up1.id);
    assert.equal(ext1.length, 1);
    const sec1 = await secureAttachment(ext1[0].id, { scanner: cleanScanner });
    assert.equal(sec1.status, "CLEAN");
    await approveAttachment(ext1[0].id);
    const link1 = await linkOrCreateDocumentForAttachment(ext1[0].id);
    assert.equal(link1.createdNew, true);
    results.push({ id: 1, name: "One EML containing one PDF (real ClamAV + PyMuPDF)", status: "PASS", detail: `docId=${link1.document.id}` });

    // 2 & 5. One EML containing multiple PDFs + duplicate filenames + identical PDF bytes inside same EML
    const emlMulti = buildEmlBuffer({
      from: "sender2@example.com",
      to: "alice@acme.test",
      cc: "audit@acme.test",
      subject: "Multi PDF & Dup Bytes",
      attachments: [
        { filename: "report.pdf", contentType: "application/pdf", content: pdfABuf },
        { filename: "report.pdf", contentType: "application/pdf", content: pdfBBuf },
        { filename: "copy-of-b.pdf", contentType: "application/pdf", disposition: "inline", contentId: "cid-b", content: pdfBBuf },
      ],
    });
    const upMulti = await uploadEmlFile(
      { originalname: "multi.eml", mimetype: "message/rfc822", buffer: emlMulti },
      { actor: actorAlice, scanner: cleanScanner }
    );
    const extMulti = await extractAndStoreAttachments(upMulti.id);
    assert.equal(extMulti.length, 3);
    assert.deepEqual(extMulti.map((a) => a.attachmentIndex), [0, 1, 2]);
    for (const att of extMulti) {
      await secureAttachment(att.id, { scanner: cleanScanner });
      await approveAttachment(att.id);
    }
    const [l0, l1, l2] = await Promise.all(extMulti.map((a) => linkOrCreateDocumentForAttachment(a.id)));
    assert.equal(l0.document.id, link1.document.id, "PDF A should reuse canonical Document A");
    assert.notEqual(l1.document.id, link1.document.id, "Different PDF B with duplicate filename 'report.pdf' must stay separate Document");
    assert.equal(l2.document.id, l1.document.id, "Identical PDF bytes at index 2 inside same EML must reuse Document B");
    results.push({ id: 2, name: "One EML containing multiple PDFs, duplicate filenames & same-EML identical bytes", status: "PASS", detail: `attCount=3, docB=${l1.document.id}` });

    // 3. Multiple EML files uploaded together via HTTP multipart (authenticated Bearer token)
    const emlNoAttach = buildEmlBuffer({
      to: "alice@acme.test", // 6. Missing sender and subject!
      attachments: [],
    });
    const emlWithGenericMimePdf = buildEmlBuffer({
      from: "vendor@example.com",
      subject: "Spoofed/Generic MIME",
      attachments: [{ filename: "payload.bin", contentType: "application/octet-stream", content: pdfBBuf }],
    });

    const server = http.createServer(app);
    await new Promise<void>((res) => server.listen(0, "127.0.0.1", res));
    const port = (server.address() as { port: number }).port;

    try {
      const token = signActorToken(actorAlice.tenantId, actorAlice.ownerId, process.env.AUTH_TOKEN_SECRET!);
      const form = new FormData();
      form.append("emails", new Blob([new Uint8Array(emlNoAttach)], { type: "message/rfc822" }), "no-headers-no-att.eml");
      form.append("emails", new Blob([new Uint8Array(emlWithGenericMimePdf)], { type: "message/rfc822" }), "generic-mime.eml");
      // Also include an invalid non-.eml file to test partial batch handling
      form.append("emails", new Blob(["bad"], { type: "text/plain" }), "invalid.txt");

      const httpRes = await fetch(`http://127.0.0.1:${port}/api/emails/upload`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          "x-tenant-id": "attacker-spoof",
        },
        body: form,
      });
      assert.equal(httpRes.status, 207);
      const httpJson = (await httpRes.json()) as {
        success: boolean;
        data: { succeededCount: number; failedCount: number; items: Array<{ success: boolean; result?: { id: string } }> };
      };
      assert.equal(httpJson.success, true);
      assert.equal(httpJson.data.succeededCount, 2);
      assert.equal(httpJson.data.failedCount, 1);

      const noAttEmailId = httpJson.data.items[0].result!.id;
      const genericEmailId = httpJson.data.items[1].result!.id;

      // 6 & 7. Process missing sender/subject & zero-attachment EML
      const noAttOutcome = await processEmailEndToEnd(noAttEmailId, { skipEmbeddings: true });
      assert.equal(noAttOutcome.status, "COMPLETED");
      assert.equal(noAttOutcome.attachments.length, 0);

      // 10. Invalid MIME / non-.pdf filename containing genuine PDF bytes
      const extGen = await extractAndStoreAttachments(genericEmailId);
      assert.equal(extGen[0].isPdf, true);
      assert.equal(extGen[0].detectedMimeType, "application/pdf");
      const secGen = await secureAttachment(extGen[0].id, { scanner: cleanScanner });
      assert.equal(secGen.status, "CLEAN");
      assert.equal(secGen.isPdf, true);
      await approveAttachment(extGen[0].id);
      const linkGen = await linkOrCreateDocumentForAttachment(extGen[0].id);
      assert.equal(linkGen.document.id, l1.document.id);

      results.push({ id: 3, name: "Multi-EML HTTP batch, missing sender/subject, zero attachments & generic-MIME PDF", status: "PASS", detail: "HTTP 207 partial isolation passed; payload.bin verified as PDF" });
    } finally {
      await new Promise<void>((res, rej) => server.close((e) => (e ? rej(e) : res())));
    }

    // 4. Cross-owner isolation (Bob uploads identical pdfA bytes -> gets separate Document)
    const upBob = await uploadEmlFile(
      { originalname: "bob.eml", mimetype: "message/rfc822", buffer: eml1Pdf },
      { actor: actorBob, scanner: cleanScanner }
    );
    const extBob = await extractAndStoreAttachments(upBob.id);
    await secureAttachment(extBob[0].id, { scanner: cleanScanner });
    await approveAttachment(extBob[0].id);
    const linkBob = await linkOrCreateDocumentForAttachment(extBob[0].id);
    assert.notEqual(linkBob.document.id, link1.document.id, "Different owner Bob must get isolated Document");
    assert.equal(linkBob.document.fileHash, hashA);
    assert.equal(l1.document.fileHash, hashB);
    results.push({ id: 4, name: "Cross-owner isolation prevents Document sharing between Alice and Bob", status: "PASS", detail: `aliceDoc=${link1.document.id}, bobDoc=${linkBob.document.id}` });

    // 8, 9, 12. Non-PDF + Corrupted PDF + Encrypted PDF + Valid PDF in ONE EML (partial attachment failure)
    const emlMixedSecurity = buildEmlBuffer({
      from: "mixed@example.com",
      subject: "Mixed security attachments",
      attachments: [
        { filename: "notes.txt", contentType: "text/plain", content: txtBuf },
        { filename: "pic.png", contentType: "image/png", content: pngBuf },
        { filename: "broken.pdf", contentType: "application/pdf", content: corruptPdfBuf },
        { filename: "locked.pdf", contentType: "application/pdf", content: encPdfBuf },
        { filename: "good.pdf", contentType: "application/pdf", content: pdfABuf },
      ],
    });
    const upMix = await uploadEmlFile(
      { originalname: "mixed.eml", mimetype: "message/rfc822", buffer: emlMixedSecurity },
      { actor: actorAlice, scanner: cleanScanner }
    );
    const extMix = await extractAndStoreAttachments(upMix.id);
    assert.equal(extMix.length, 5);

    const mixSecResults = [];
    for (const att of extMix) {
      mixSecResults.push(await secureAttachment(att.id, { scanner: cleanScanner }));
    }

    assert.equal(mixSecResults[0].status, "CLEAN"); // TXT non-PDF clean
    assert.equal(mixSecResults[0].isPdf, false);
    assert.equal(mixSecResults[1].status, "CLEAN"); // PNG non-PDF clean
    assert.equal(mixSecResults[1].isPdf, false);
    assert.equal(mixSecResults[2].status, "ERROR"); // Corrupted PDF
    assert.equal(mixSecResults[2].pdfStatus, "CORRUPTED_PDF");
    assert.equal(mixSecResults[3].status, "ERROR"); // Encrypted PDF
    assert.equal(mixSecResults[3].pdfStatus, "ENCRYPTED_PDF");
    assert.equal(mixSecResults[4].status, "CLEAN"); // Valid PDF
    assert.equal(mixSecResults[4].isPdf, true);

    // Non-PDF, corrupted PDF, encrypted PDF cannot enter approved storage
    await assert.rejects(() => approveAttachment(extMix[0].id));
    await assert.rejects(() => approveAttachment(extMix[2].id));
    await assert.rejects(() => approveAttachment(extMix[3].id));
    // Valid sibling PDF approves and links cleanly despite partial failures!
    await approveAttachment(extMix[4].id);
    const linkMixGood = await linkOrCreateDocumentForAttachment(extMix[4].id);
    assert.equal(linkMixGood.document.id, link1.document.id);

    const approvedFiles = await readdir(path.join(process.env.STORAGE_ROOT!, "approved", "documents"));
    assert.equal(approvedFiles.includes(`${extMix[0].id}.txt`), false);
    assert.equal(approvedFiles.includes(`${extMix[2].id}.pdf`), false);
    assert.equal(approvedFiles.includes(`${extMix[3].id}.pdf`), false);
    assert.equal(approvedFiles.includes(`${extMix[4].id}.pdf`), true);
    results.push({ id: 8, name: "Non-PDF, corrupted PDF, encrypted PDF & partial failure isolation", status: "PASS", detail: "Good PDF approved alongside blocked non-PDF/corrupted/encrypted attachments" });

    // 11 & 13. Duplicate job execution & worker restart/retry idempotency + ProcessingJob tracking
    const jobKey = `attachment-security:${ext1[0].id}`;
    await upsertProcessingJob({
      idempotencyKey: jobKey,
      jobType: "ATTACHMENT_SECURITY",
      bullJobId: jobKey.replace(/:/g, "_"),
      status: "QUEUED",
      emailId: up1.id,
      attachmentId: ext1[0].id,
    });
    await markJobRunning(jobKey);
    await markJobFailed(jobKey, "Simulated worker restart");
    // Retry run increments attempts cleanly and moves to COMPLETED
    await markJobRunning(jobKey);
    await markJobCompleted(jobKey, { retried: true });
    // Duplicate enqueue call with same idempotencyKey reuses single ProcessingJob row
    await upsertProcessingJob({
      idempotencyKey: jobKey,
      jobType: "ATTACHMENT_SECURITY",
      bullJobId: jobKey.replace(/:/g, "_"),
      status: "COMPLETED",
      emailId: up1.id,
      attachmentId: ext1[0].id,
    });
    const jobs = await prisma.processingJob.findMany({ where: { idempotencyKey: jobKey } });
    assert.equal(jobs.length, 1);
    assert.equal(jobs[0].status, "COMPLETED");
    assert.equal(jobs[0].attempts, 2);

    // Retry extractAndStoreAttachments on same email creates zero duplicate attachments
    const reExtracted = await extractAndStoreAttachments(up1.id);
    assert.equal(reExtracted.length, 1);
    assert.equal(reExtracted[0].id, ext1[0].id);
    results.push({ id: 11, name: "Duplicate job idempotency, worker restart & retry preservation", status: "PASS", detail: `single ProcessingJob attempts=${jobs[0].attempts}` });

    // 14. Full Email -> Attachment -> Document relationship preservation & safe deletion
    const delRes1 = await deleteEmailSafely(up1.id, actorAlice);
    assert.deepEqual(delRes1.retainedDocumentIds, [link1.document.id]);
    assert.deepEqual(delRes1.deletedOrphanDocumentIds, []);

    const docAfterFirstDel = await prisma.document.findUnique({
      where: { id: link1.document.id },
      include: { attachments: true },
    });
    assert.ok(docAfterFirstDel, "Shared Document must remain after originating Email deletion");
    assert.equal(docAfterFirstDel.attachments.length, 2, "Remaining attachments from multi.eml & mixed.eml still linked");

    // Verify approved file is intact on disk
    await access(docAfterFirstDel.storageUrl);
    results.push({ id: 14, name: "Email -> Attachment -> Document relationships & safe email deletion", status: "PASS", detail: `retained doc=${docAfterFirstDel.id}, remainingRefs=${docAfterFirstDel.attachments.length}` });

    console.log(JSON.stringify({ passed: results.length, failed: 0, results }, null, 2));
  } finally {
    await prisma.$disconnect();
    await rm(fixtureDir, { recursive: true, force: true });
  }
}

async function runOrchestrator() {
  const rawUrl = process.env.DATABASE_URL;
  if (!rawUrl) throw new Error("DATABASE_URL missing");

  const adminUrl = new URL(rawUrl);
  adminUrl.pathname = "/postgres";
  adminUrl.search = "";

  const testUrl = new URL(rawUrl);
  testUrl.pathname = `/${TEST_DB_NAME}`;
  testUrl.search = "";

  const adminPool = new Pool({ connectionString: adminUrl.toString() });
  const isolatedRoot = await mkdtemp(path.join(os.tmpdir(), "phase1-storage-"));

  try {
    await adminPool.query(
      `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = $1 AND pid <> pg_backend_pid()`,
      [TEST_DB_NAME]
    );
    await adminPool.query(`DROP DATABASE IF EXISTS "${TEST_DB_NAME}"`);
    await adminPool.query(`CREATE DATABASE "${TEST_DB_NAME}"`);

    const testPool = new Pool({ connectionString: testUrl.toString() });
    await testPool.query(`CREATE EXTENSION IF NOT EXISTS vector`);
    await testPool.end();

    // Deploy all Prisma migrations onto the isolated test DB
    await execFileAsync(process.execPath, [PRISMA_CLI_JS, "migrate", "deploy"], {
      env: { ...process.env, DATABASE_URL: testUrl.toString() },
    });

    // Run tests in child process bound strictly to isolated test DB & temp storage
    const { stdout, stderr } = await execFileAsync(
      process.execPath,
      ["--import", "tsx", "scripts/test-multi-eml-integration.ts", "--worker"],
      {
        env: {
          ...process.env,
          DATABASE_URL: testUrl.toString(),
          STORAGE_ROOT: path.join(isolatedRoot, "storage"),
          QUARANTINE_PATH: path.join(isolatedRoot, "quarantine"),
          AUTH_TOKEN_SECRET: "phase1-integration-secret",
          REQUIRE_AUTH: "true",
        },
        maxBuffer: 10 * 1024 * 1024,
      }
    );

    if (stderr.trim()) {
      console.error(stderr);
    }
    console.log(stdout);
  } finally {
    await adminPool
      .query(
        `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = $1 AND pid <> pg_backend_pid()`,
        [TEST_DB_NAME]
      )
      .catch(() => {});
    await adminPool.query(`DROP DATABASE IF EXISTS "${TEST_DB_NAME}"`).catch(() => {});
    await adminPool.end();
    await rm(isolatedRoot, { recursive: true, force: true });
  }
}

if (process.argv.includes("--worker")) {
  runIsolatedWorkerTests().catch((err) => {
    console.error("Isolated worker test failed:", err);
    process.exit(1);
  });
} else {
  runOrchestrator().catch((err) => {
    console.error("Integration orchestrator failed:", err);
    process.exit(1);
  });
}
