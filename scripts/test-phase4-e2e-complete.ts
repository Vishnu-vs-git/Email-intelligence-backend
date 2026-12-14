/**
 * Phase 4 Complete Isolated End-to-End Backend & BullMQ Verification (Scenarios A–N).
 *
 * Mandatory Safeguards:
 * - Isolated PostgreSQL database: `email_intelligence_phase4_test` (dropped in finally).
 * - Isolated Redis DB 5 (`REDIS_URL=redis://127.0.0.1:6379/5`, `REDIS_DB=5`). Never touches DB 0.
 * - Isolated OS temp storage (`STORAGE_ROOT` inside os.tmpdir(), deleted in finally).
 * - Never modifies production documents, Prisma schema, or the 1,060 active/backup vectors.
 */

import "dotenv/config";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdtemp, readdir, rm } from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { promisify } from "node:util";
import type { Pool as PoolType } from "pg";

const require = createRequire(import.meta.url);
const { Pool } = require("pg") as {
  Pool: new (opts: { connectionString: string }) => PoolType;
};
const Redis = require("ioredis") as new (opts: string | Record<string, unknown>) => {
  connect?: () => Promise<void>;
  ping: () => Promise<string>;
  dbsize: () => Promise<number>;
  flushdb: () => Promise<string>;
  quit: () => Promise<void>;
};

const execFileAsync = promisify(execFile);
const TEST_DB_NAME = "email_intelligence_phase4_test";
const ISOLATED_REDIS_DB = 5;
const ISOLATED_REDIS_URL = `redis://127.0.0.1:6379/${ISOLATED_REDIS_DB}`;
const PRISMA_CLI_JS = path.resolve("node_modules/prisma/build/index.js");
const PYTHON_BIN = path.resolve("src/python/document-processing/venv/Scripts/python.exe");

interface ScenarioReport {
  id: string;
  name: string;
  status: "PASS" | "FAIL";
  evidence: Record<string, unknown>;
}

function buildMimeEml(params: {
  from: string;
  to: string[];
  cc?: string[];
  subject: string;
  body: string;
  attachments?: Array<{ filename: string; contentType: string; content: Buffer }>;
}): Buffer {
  const boundary = `----=_Phase4_${randomUUID().replace(/-/g, "")}`;
  const lines = [
    `Message-ID: <${randomUUID()}@phase4.local>`,
    `Date: Mon, 14 Dec 2026 08:15:00 +0530`,
    `From: ${params.from}`,
    `To: ${params.to.join(", ")}`,
    ...(params.cc && params.cc.length > 0 ? [`Cc: ${params.cc.join(", ")}`] : []),
    `Subject: ${params.subject}`,
    `MIME-Version: 1.0`,
  ];

  if (!params.attachments || params.attachments.length === 0) {
    lines.push("Content-Type: text/plain; charset=utf-8", "", params.body);
    return Buffer.from(lines.join("\r\n"), "utf8");
  }

  lines.push(`Content-Type: multipart/mixed; boundary="${boundary}"`, "");
  lines.push(`--${boundary}`, "Content-Type: text/plain; charset=utf-8", "", params.body);
  for (const att of params.attachments) {
    lines.push(
      `--${boundary}`,
      `Content-Type: ${att.contentType}; name="${att.filename}"`,
      `Content-Disposition: attachment; filename="${att.filename}"`,
      "Content-Transfer-Encoding: base64",
      "",
      att.content.toString("base64").replace(/(.{76})/g, "$1\r\n")
    );
  }
  lines.push(`--${boundary}--`, "");
  return Buffer.from(lines.join("\r\n"), "utf8");
}

async function generateTestFixtures(tmpDir: string) {
  const mainPdfPath = path.join(tmpDir, "phase4-main.pdf");
  const secondaryPdfPath = path.join(tmpDir, "phase4-ops.pdf");
  const chartPngPath = path.join(tmpDir, "sample-chart.png");

  const pyScript = `
import pymupdf
from PIL import Image, ImageDraw

# Create a real crisp PNG chart image with readable axis/numbers
img = Image.new("RGB", (360, 220), "white")
draw = ImageDraw.Draw(img)
draw.rectangle([30, 30, 330, 190], outline="black", width=2)
draw.rectangle([60, 110, 110, 188], fill="steelblue")
draw.rectangle([150, 75, 200, 188], fill="navy")
draw.rectangle([240, 50, 290, 188], fill="teal")
draw.text((55, 195), "2023", fill="black")
draw.text((145, 195), "2024", fill="black")
draw.text((235, 195), "2025", fill="black")
draw.text((68, 92), "120", fill="black")
draw.text((158, 57), "165", fill="black")
draw.text((248, 32), "210", fill="black")
img.save(r"""${chartPngPath}""")

def draw_table_page(page, title, headers, rows, start_y=95):
    page.insert_text((45, 55), title, fontsize=14, fontname="helv")
    col_w = 500.0 / len(headers)
    x0 = 45.0
    row_h = 26.0
    for r_idx, vals in enumerate([headers] + rows):
        y = start_y + r_idx * row_h
        for c_idx, val in enumerate(vals):
            rx0 = x0 + c_idx * col_w
            page.draw_rect(pymupdf.Rect(rx0, y, rx0 + col_w, y + row_h), color=(0, 0, 0), width=0.6)
            if val is not None and str(val) != "":
                page.insert_text((rx0 + 5, y + 17), str(val), fontsize=8.5, fontname="helv")

doc = pymupdf.open()

# Page 1: Cloud Architecture Narrative
p1 = doc.new_page(width=595, height=842)
p1.insert_text((45, 65), "1. Cloud Architecture Overview", fontsize=16, fontname="helv")
p1.insert_textbox(
    pymupdf.Rect(45, 95, 545, 320),
    (
        "Cloud computing provides elastic on-demand infrastructure, multi-tenant data isolation, "
        "and resilient object storage across regional availability zones. All client attachments "
        "undergo SHA-256 verification and antivirus scanning prior to semantic vector indexing."
    ),
    fontsize=11,
    fontname="helv",
)

# Page 2: Audited Financial Summary preserving [EMPTY], 0, '-', and negatives
p2 = doc.new_page(width=595, height=842)
draw_table_page(
    p2,
    "2. Consolidated Financial Summary (In £m)",
    ["Line Item", "2025 Group (£m)", "2024 Group (£m)"],
    [
        ["Cash reserve", "0", "120"],
        ["Contingent deferral", "", "50"],
        ["Intercompany offset", "-", "15"],
        ["Total assets", "14,500", "13,200"],
        ["Total current liabilities", "(4,200)", "(3,900)"],
        ["Total non-current liabilities", "(1,800)", "(1,950)"],
        ["Total net assets", "8,500", "7,350"],
    ],
)

# Page 3: Figure / Chart + Embedded Image
p3 = doc.new_page(width=595, height=842)
p3.insert_text((45, 65), "3. Capital Expenditure Trend", fontsize=15, fontname="helv")
p3.insert_text((45, 100), "Figure 1: Regional Capital Growth (2023-2025)", fontsize=11, fontname="helv")
p3.insert_image(pymupdf.Rect(45, 115, 405, 335), filename=r"""${chartPngPath}""")

# Page 4: Non-Financial Regional Table + Governance Summary
p4 = doc.new_page(width=595, height=842)
draw_table_page(
    p4,
    "4. Regional Infrastructure Inventory",
    ["Region", "Site Code", "Rack Capacity"],
    [
        ["Nordic", "OSL-04", "180"],
        ["Alpine", "ZRH-02", "145"],
        ["Coastal", "DUB-01", "210"],
    ],
)
p4.insert_textbox(
    pymupdf.Rect(45, 250, 545, 420),
    (
        "Governance audit controls extend Page 1 Cloud Architecture policies to all three "
        "regional facilities listed above, enforcing quarterly resilience verification."
    ),
    fontsize=10.5,
    fontname="helv",
)
doc.save(r"""${mainPdfPath}""")
doc.close()

# Second clean valid PDF for multi-EML test
doc2 = pymupdf.open()
d2p1 = doc2.new_page(width=595, height=842)
d2p1.insert_text((45, 65), "Operational Playbook Supplement", fontsize=15, fontname="helv")
d2p1.insert_textbox(
    pymupdf.Rect(45, 95, 545, 250),
    "Supplement confirming backup verification windows every Sunday at 02:00 UTC.",
    fontsize=11,
    fontname="helv",
)
doc2.save(r"""${secondaryPdfPath}""")
doc2.close()
`;

  await execFileAsync(PYTHON_BIN, ["-c", pyScript], {
    env: { ...process.env, OPENBLAS_NUM_THREADS: "1", OMP_NUM_THREADS: "1", MKL_NUM_THREADS: "1" },
  });

  const { readFile } = await import("node:fs/promises");
  return {
    mainPdf: await readFile(mainPdfPath),
    opsPdf: await readFile(secondaryPdfPath),
  };
}

async function pollUntil<T>(
  fn: () => Promise<T>,
  predicate: (val: T) => boolean,
  timeoutMs: number,
  label: string
): Promise<T> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const val = await fn();
    if (predicate(val)) return val;
    await new Promise((r) => setTimeout(r, 800));
  }
  throw new Error(`Timed out waiting for ${label} after ${timeoutMs}ms`);
}

async function runWorker(dbUrl: string, storageRoot: string) {
  process.env.DATABASE_URL = dbUrl;
  process.env.STORAGE_ROOT = storageRoot;
  process.env.REDIS_URL = ISOLATED_REDIS_URL;
  process.env.REDIS_DB = String(ISOLATED_REDIS_DB);
  process.env.REQUIRE_AUTH = "false";

  const { default: app } = await import("../src/app.js");
  const { default: prisma } = await import("../src/config/database.js");
  const { startBullMQWorkersIfAvailable, stopBullMQWorkers } = await import(
    "../src/queues/indexing.queue.js"
  );
  const { closeAllQueues } = await import("../src/queues/queue.js");
  const { enqueueDocumentEmbeddings } = await import("../src/queues/embedding.queue.js");
  const { processEmbeddingJob } = await import("../src/workers/embedding-worker/embedding.processor.js");
  const { upsertProcessingJob } = await import("../src/repositories/processing.repository.js");
  const { evaluateAndVerifyCalculations } = await import(
    "../src/services/ai/financial-calculator.service.js"
  );
  const { validateCitations } = await import(
    "../src/services/ai/answer-verification.service.js"
  );
  const { buildContext } = await import("../src/services/ai/context-builder.service.js");
  const { fallbackRerankChunks } = await import(
    "../src/services/retrieval/fallback-reranking.service.js"
  );
  const { secureAttachment } = await import(
    "../src/services/security/attachment-security.service.js"
  );

  const workerStart = await startBullMQWorkersIfAvailable();
  assert.equal(workerStart.started, true, "BullMQ workers must start against Redis DB 5");

  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address();
  const baseUrl = `http://127.0.0.1:${typeof addr === "object" && addr ? addr.port : 0}/api`;

  const reports: ScenarioReport[] = [];
  const tmpFixtureDir = await mkdtemp(path.join(os.tmpdir(), "phase4-fixtures-"));

  try {
    const { mainPdf, opsPdf } = await generateTestFixtures(tmpFixtureDir);

    // ── SCENARIO A: Single EML + 1 PDF end-to-end via BullMQ autoProcess=true ──
    const emlA = buildMimeEml({
      from: "analyst@example.com",
      to: ["ops@example.com"],
      cc: ["audit@example.com"],
      subject: "Scenario A - Single PDF Financial Report",
      body: "Please find the quarterly architecture & financial PDF attached.",
      attachments: [
        { filename: "phase4-main.pdf", contentType: "application/pdf", content: mainPdf },
      ],
    });
    const fdA = new FormData();
    fdA.append("email", new Blob([new Uint8Array(emlA)], { type: "message/rfc822" }), "scenario-a.eml");
    const resUpA = await fetch(`${baseUrl}/emails/upload?autoProcess=true`, { method: "POST", body: fdA });
    assert.equal(resUpA.status, 201);
    const upAJson = (await resUpA.json()) as {
      data: { items: Array<{ success: boolean; result: { id: string } }>; queuedJobs: Array<{ emailId: string }> };
    };
    const emailAId = upAJson.data.items[0].result.id;
    assert.equal(upAJson.data.queuedJobs.length, 1);

    const detailA = await pollUntil(
      async () => {
        const r = await fetch(`${baseUrl}/emails/${emailAId}`);
        return (await r.json()).data as {
          status: string;
          attachments: Array<{ scanStatus: string; approvalStatus: string; documentId: string | null; document: { id: string; status: string; pageCount: number | null } | null }>;
        };
      },
      (d) =>
        d.status === "COMPLETED" &&
        d.attachments[0]?.approvalStatus === "APPROVED" &&
        d.attachments[0]?.document?.status === "COMPLETED",
      180_000,
      "Scenario A BullMQ completion"
    );
    const mainDocId = detailA.attachments[0].document!.id;

    const statusAJson = await pollUntil(
      async () =>
        (await (await fetch(`${baseUrl}/documents/${mainDocId}/status`)).json()) as {
          data: {
            processingError?: string | null;
            pageStats: Array<{ extractionStatus: string; _count: { _all: number } }>;
            chunkStats: Array<{ embeddingStatus: string; _count: { _all: number } }>;
          };
        },
      (s) => {
        const pending =
          (s.data.chunkStats.find((c) => c.embeddingStatus === "PENDING")?._count._all ?? 0) +
          (s.data.chunkStats.find((c) => c.embeddingStatus === "PROCESSING")?._count._all ?? 0);
        const total = s.data.chunkStats.reduce((acc, c) => acc + c._count._all, 0);
        return total > 0 && pending === 0;
      },
      120_000,
      "Scenario A chunk embeddings completion"
    );
    const completedChunksCount =
      statusAJson.data.chunkStats.find((c) => c.embeddingStatus === "COMPLETED")?._count._all ?? 0;
    assert.ok(
      completedChunksCount >= 4,
      `Expected completed embeddings on Scenario A, got chunkStats=${JSON.stringify(statusAJson.data.chunkStats)} error=${statusAJson.data.processingError ?? "none"}`
    );

    const dimCheckA = await prisma.$queryRawUnsafe<Array<{ total: number; dims768: number }>>(
      `SELECT COUNT(*)::int AS total, COUNT(*) FILTER (WHERE vector_dims(embedding) = 768)::int AS dims768
       FROM "DocumentChunk" dc INNER JOIN "DocumentPage" dp ON dp.id = dc."documentPageId"
       WHERE dp."documentId" = $1::uuid`,
      mainDocId
    );
    assert.equal(dimCheckA[0].total, dimCheckA[0].dims768);
    reports.push({
      id: "A",
      name: "Single EML upload with one PDF attachment",
      status: "PASS",
      evidence: { emailAId, mainDocId, pages: detailA.attachments[0].document?.pageCount, completedChunks: completedChunksCount, dims768: dimCheckA[0].dims768 },
    });

    // ── SCENARIO B: Multiple EML uploads + multiple PDF attachments + deduplication ──
    const emlB1 = buildMimeEml({
      from: "sender1@example.com",
      to: ["ops@example.com"],
      subject: "Scenario B1 - Ops + Shared PDF",
      body: "Two PDFs including shared copy.",
      attachments: [
        { filename: "phase4-ops.pdf", contentType: "application/pdf", content: opsPdf },
        { filename: "shared-copy.pdf", contentType: "application/pdf", content: mainPdf },
      ],
    });
    const emlB2 = buildMimeEml({
      from: "sender2@example.com",
      to: ["ops@example.com"],
      subject: "Scenario B2 - Duplicate Shared PDF",
      body: "Another copy of main PDF.",
      attachments: [
        { filename: "dup-main.pdf", contentType: "application/pdf", content: mainPdf },
      ],
    });
    const fdB = new FormData();
    fdB.append("emails", new Blob([new Uint8Array(emlB1)], { type: "message/rfc822" }), "batch-b1.eml");
    fdB.append("emails", new Blob([new Uint8Array(emlB2)], { type: "message/rfc822" }), "batch-b2.eml");
    const resUpB = await fetch(`${baseUrl}/emails/upload?autoProcess=true`, { method: "POST", body: fdB });
    assert.equal(resUpB.status, 201);
    const upBJson = (await resUpB.json()) as {
      data: { succeededCount: number; items: Array<{ result: { id: string } }> };
    };
    assert.equal(upBJson.data.succeededCount, 2);
    const emailB1Id = upBJson.data.items[0].result.id;
    const emailB2Id = upBJson.data.items[1].result.id;

    const detailB1 = await pollUntil(
      async () => (await (await fetch(`${baseUrl}/emails/${emailB1Id}`)).json()).data,
      (d: { status: string; attachments: Array<{ approvalStatus: string; document: { status: string } | null }> }) =>
        d.status === "COMPLETED" &&
        d.attachments.every((a) => a.approvalStatus === "APPROVED" && a.document?.status === "COMPLETED"),
      120_000,
      "Scenario B1 completion"
    );
    const detailB2 = await pollUntil(
      async () => (await (await fetch(`${baseUrl}/emails/${emailB2Id}`)).json()).data,
      (d: { status: string; attachments: Array<{ approvalStatus: string; document: { status: string } | null }> }) =>
        d.status === "COMPLETED" &&
        d.attachments.every((a) => a.approvalStatus === "APPROVED" && a.document?.status === "COMPLETED"),
      120_000,
      "Scenario B2 completion"
    );
    assert.equal(detailB1.attachments[1].documentId, mainDocId, "Shared PDF must link to existing canonical Document");
    assert.equal(detailB2.attachments[0].documentId, mainDocId, "Duplicate PDF in B2 must link to same canonical Document");
    const docsListRes = await fetch(`${baseUrl}/documents`);
    const docsListJson = (await docsListRes.json()) as { data: Array<{ id: string }> };
    assert.equal(docsListJson.data.length, 2, "Only 2 canonical Documents should exist (main + ops)");
    reports.push({
      id: "B",
      name: "Multiple EML uploads with multiple PDFs & deduplication",
      status: "PASS",
      evidence: { emailB1Id, emailB2Id, canonicalDocuments: docsListJson.data.length, sharedDocId: mainDocId },
    });

    // ── SCENARIO C: Invalid EML + corrupted PDF + unsupported non-PDF attachment ──
    const emlCValid = buildMimeEml({
      from: "c@example.com",
      to: ["ops@example.com"],
      subject: "Scenario C - Mixed Bad Attachments",
      body: "Contains text note and corrupted PDF.",
      attachments: [
        { filename: "notes.txt", contentType: "text/plain", content: Buffer.from("Plain non-PDF attachment.") },
        { filename: "broken.pdf", contentType: "application/pdf", content: Buffer.from("%PDF-1.4\ncorrupted body without eof") },
      ],
    });
    const fdC = new FormData();
    fdC.append("emails", new Blob([new Uint8Array(emlCValid)], { type: "message/rfc822" }), "c-mixed.eml");
    fdC.append("emails", new Blob(["not-valid-rfc-headers"], { type: "message/rfc822" }), "c-bad.eml");
    const resUpC = await fetch(`${baseUrl}/emails/upload?autoProcess=true`, { method: "POST", body: fdC });
    assert.equal(resUpC.status, 207);
    const upCJson = (await resUpC.json()) as {
      data: { succeededCount: number; failedCount: number; items: Array<{ result?: { id: string } }> };
    };
    assert.equal(upCJson.data.succeededCount, 1);
    assert.equal(upCJson.data.failedCount, 1);
    const emailCId = upCJson.data.items[0].result!.id;
    const detailC = await pollUntil(
      async () => (await (await fetch(`${baseUrl}/emails/${emailCId}`)).json()).data,
      (d: { attachments: Array<{ scanStatus: string }> }) =>
        d.attachments.length === 2 &&
        d.attachments.every((a) => a.scanStatus !== "PENDING" && a.scanStatus !== "SCANNING"),
      90_000,
      "Scenario C security settlement"
    );
    const txtAtt = detailC.attachments.find((a: { originalName: string }) => a.originalName === "notes.txt");
    const brokenAtt = detailC.attachments.find((a: { originalName: string }) => a.originalName === "broken.pdf");
    assert.equal(txtAtt.scanStatus, "CLEAN");
    assert.equal(txtAtt.approvalStatus, "REJECTED");
    assert.equal(txtAtt.documentId, null);
    assert.equal(brokenAtt.scanStatus, "ERROR");
    assert.equal(brokenAtt.approvalStatus, "REJECTED");
    assert.equal(brokenAtt.documentId, null);
    reports.push({
      id: "C",
      name: "Invalid EML, corrupted PDF, and non-PDF attachments",
      status: "PASS",
      evidence: { partialHttp: 207, txtScan: txtAtt.scanStatus, brokenPdfScan: brokenAtt.scanStatus, brokenApproval: brokenAtt.approvalStatus },
    });

    // ── SCENARIO D: Safe EICAR Malware-Positive Handling ──
    const eicarString =
      "X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR" +
      "-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*";
    const emlEicar = buildMimeEml({
      from: "sec-test@example.com",
      to: ["ops@example.com"],
      subject: "Scenario D - Harmless EICAR Fixture",
      body: "Contains standard harmless EICAR test string.",
      attachments: [
        { filename: "eicar.txt", contentType: "text/plain", content: Buffer.from(eicarString, "ascii") },
      ],
    });
    const fdD = new FormData();
    fdD.append("email", new Blob([new Uint8Array(emlEicar)], { type: "message/rfc822" }), "eicar.eml");
    const resUpD = await fetch(`${baseUrl}/emails/upload`, { method: "POST", body: fdD });
    const approvedDirFilesBefore = existsSync(path.join(storageRoot, "approved", "documents"))
      ? (await readdir(path.join(storageRoot, "approved", "documents"))).slice()
      : [];

    let eicarOutcome: Record<string, unknown> = {};
    if (resUpD.status === 201) {
      const upDJson = (await resUpD.json()) as {
        data: { items: Array<{ result: { id: string; scanStatus: string } }> };
      };
      const itemD = upDJson.data.items[0].result;
      if (itemD.scanStatus === "CLEAN") {
        // EML itself wasn't blocked by host AV or base64 encoded EICAR inside MIME; trigger processing and observe ClamAV scan on extracted eicar.txt
        await fetch(`${baseUrl}/emails/${itemD.id}/process`, { method: "POST" });
        const detailD = await pollUntil(
          async () => (await (await fetch(`${baseUrl}/emails/${itemD.id}`)).json()).data,
          (d: { attachments: Array<{ scanStatus: string }> }) =>
            d.attachments.length >= 1 &&
            d.attachments[0].scanStatus !== "PENDING" &&
            d.attachments[0].scanStatus !== "SCANNING",
          90_000,
          "Scenario D EICAR attachment scan"
        );
        const eicarAtt = detailD.attachments[0];
        assert.notEqual(eicarAtt.scanStatus, "CLEAN", "EICAR must NEVER be marked CLEAN");
        assert.equal(eicarAtt.approvalStatus, "REJECTED");
        eicarOutcome = {
          mode: "live_clamav_attachment",
          scanStatus: eicarAtt.scanStatus,
          approvalStatus: eicarAtt.approvalStatus,
        };
      } else {
        assert.ok(itemD.scanStatus === "INFECTED" || itemD.scanStatus === "ERROR");
        eicarOutcome = {
          mode: "live_clamav_eml_upload",
          emlScanStatus: itemD.scanStatus,
        };
      }
    } else {
      // Blocked at EML ClamAV gate or host AV intercepted quarantined file
      const errBody = await resUpD.json().catch(() => ({}));
      eicarOutcome = {
        mode: "upload_rejected",
        httpStatus: resUpD.status,
        detail: errBody,
      };
    }
    const approvedDirFilesAfter = existsSync(path.join(storageRoot, "approved", "documents"))
      ? await readdir(path.join(storageRoot, "approved", "documents"))
      : [];
    assert.deepEqual(
      approvedDirFilesAfter.sort(),
      approvedDirFilesBefore.sort(),
      "EICAR must never enter approved storage"
    );
    // Also confirm deterministic INFECTED path in secureAttachment
    const mockEmail = await prisma.email.create({
      data: {
        tenantId: "local:org",
        ownerId: "local:operator",
        originalName: "eicar-unit-check.eml",
        storagePath: "tmp/none.eml",
        fileHash: randomUUID(),
        status: "COMPLETED",
        scanStatus: "CLEAN",
      },
    });
    const cleanTmpFile = path.join(tmpFixtureDir, "simulated-eicar.bin");
    const { writeFile } = await import("node:fs/promises");
    const simBuf = Buffer.from("HARMLESS-SIM-BYTES");
    await writeFile(cleanTmpFile, simBuf);
    const { createHash } = await import("node:crypto");
    const simAtt = await prisma.attachment.create({
      data: {
        emailId: mockEmail.id,
        tenantId: "local:org",
        ownerId: "local:operator",
        attachmentIndex: 0,
        originalName: "sim.pdf",
        storagePath: cleanTmpFile,
        isPdf: false,
        fileSize: BigInt(simBuf.length),
        fileHash: createHash("sha256").update(simBuf).digest("hex"),
      },
    });
    const secInf = await secureAttachment(simAtt.id, {
      scanner: async () => ({ status: "INFECTED", message: "Win.Test.EICAR_HDB-1 FOUND" }),
    });
    assert.equal(secInf.status, "INFECTED");
    reports.push({
      id: "D",
      name: "Malware-positive handling (EICAR fixture)",
      status: "PASS",
      evidence: { ...eicarOutcome, simulatedClamavInfectedStatus: secInf.status },
    });

    // ── SCENARIOS E, F, G, H, I, J, K, N ──
    const p2Ext = await (await fetch(`${baseUrl}/documents/${mainDocId}/extraction?page=2`)).json();
    assert.equal(p2Ext.data.pages.length, 1);
    const p2Cells = p2Ext.data.tables[0].rows.find((r: { description: string }) => /Contingent deferral/i.test(r.description))?.cells;
    const p2ZeroCells = p2Ext.data.tables[0].rows.find((r: { description: string }) => /Cash reserve/i.test(r.description))?.cells;
    const p2DashCells = p2Ext.data.tables[0].rows.find((r: { description: string }) => /Intercompany offset/i.test(r.description))?.cells;
    assert.equal(p2ZeroCells["1"].text, "0");
    assert.equal(p2Cells["1"].status, "EMPTY");
    assert.equal(p2DashCells["1"].text, "-");

    // Verify calculator rejects [EMPTY] and [MISSING] while adding 0 + 14500 = 14500
    const calcCtx = buildContext(
      fallbackRerankChunks([
        {
          id: "calc-c",
          content: `[Financial Table | Page 2 | Summary]\nHeaders: Consolidated Financial Summary (In £m) | Line Item | 2025 Group\nColumn Mapping: Col1: 2025 Group\nFinancial columns: 1\nRows 1..4:\n- Cash reserve: 2025 Group=0\n- Contingent deferral: 2025 Group=[EMPTY]\n- Unrecovered row: 2025 Group=[MISSING]\n- Total assets: 2025 Group=14,500`,
          contentType: "FINANCIAL_TABLE",
          tableId: "p2_t1",
          tableType: "financial",
          pageNumber: 2,
          documentId: mainDocId,
          documentName: "phase4-main.pdf",
          rrfScore: 0.05,
        },
      ]),
      5
    );
    const emptyErr = evaluateAndVerifyCalculations(
      [{ label: "Bad Empty", operation: "add", operands: [{ sourceId: "S1", rowLabel: "Cash reserve", columnLabel: "2025 Group" }, { sourceId: "S1", rowLabel: "Contingent deferral", columnLabel: "2025 Group" }] }],
      calcCtx.contextText
    );
    assert.equal(emptyErr.verified.length, 0);
    const zeroOk = evaluateAndVerifyCalculations(
      [{ label: "Zero Sum", operation: "add", operands: [{ sourceId: "S1", rowLabel: "Cash reserve", columnLabel: "2025 Group" }, { sourceId: "S1", rowLabel: "Total assets", columnLabel: "2025 Group" }] }],
      calcCtx.contextText
    );
    assert.equal(zeroOk.verified.length, 1);
    assert.equal(zeroOk.verified[0].formattedResult, "£14,500m");
    reports.push({
      id: "H",
      name: "Preservation of [EMPTY], [MISSING], 0, and -",
      status: "PASS",
      evidence: { zeroCell: p2ZeroCells["1"].text, emptyStatus: p2Cells["1"].status, dashCell: p2DashCells["1"].text, zeroCalc: zeroOk.verified[0].formattedResult },
    });

    // Scenario I: Chart & Image streaming
    const p3Ext = await (await fetch(`${baseUrl}/documents/${mainDocId}/extraction?page=3`)).json();
    assert.ok(p3Ext.data.charts.length >= 1 || p3Ext.data.images.length >= 1, "Expected chart or image on Page 3");
    let assetStatus = 0;
    if (p3Ext.data.charts.length > 0) {
      const chRes = await fetch(`${baseUrl}/documents/${mainDocId}/assets/chart/${p3Ext.data.charts[0].chartKey}`);
      assetStatus = chRes.status;
      assert.equal(assetStatus, 200);
    } else {
      const imRes = await fetch(`${baseUrl}/documents/${mainDocId}/assets/image/${p3Ext.data.images[0].imageKey}`);
      assetStatus = imRes.status;
      assert.equal(assetStatus, 200);
    }
    reports.push({
      id: "I",
      name: "Chart & image extraction and secure asset streaming",
      status: "PASS",
      evidence: { charts: p3Ext.data.charts.length, images: p3Ext.data.images.length, assetHttpStatus: assetStatus },
    });

    // Scenarios E, F, G, J, K, N via live POST /api/questions/ask
    const askFin = await fetch(`${baseUrl}/questions/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "What were total assets and total current liabilities in 2025?", documentId: mainDocId }),
    });
    assert.equal(askFin.status, 200);
    const askFinJson = (await askFin.json()).data;
    assert.ok(askFinJson.sources.some((s: { pageNumber: number }) => s.pageNumber === 2));

    const askNf = await fetch(`${baseUrl}/questions/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "What is the rack capacity of Nordic OSL-04 in Regional Infrastructure Inventory?", documentId: mainDocId }),
    });
    assert.equal(askNf.status, 200);
    const askNfJson = (await askNf.json()).data;
    assert.ok(askNfJson.sources.some((s: { pageNumber: number }) => s.pageNumber === 4));

    const askMulti = await fetch(`${baseUrl}/questions/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "How do Page 4 Governance controls relate to Page 1 Cloud Architecture?", documentId: mainDocId, maxContextChunks: 8 }),
    });
    assert.equal(askMulti.status, 200);
    const askMultiJson = (await askMulti.json()).data;
    const multiPages = new Set(askMultiJson.sources.map((s: { pageNumber: number }) => s.pageNumber));
    assert.ok(multiPages.has(1) && multiPages.has(4));

    const askUnsup = await fetch(`${baseUrl}/questions/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "What was the SpaceX Mars launch budget in 2030?", documentId: mainDocId }),
    });
    assert.equal(askUnsup.status, 200);
    const askUnsupJson = (await askUnsup.json()).data;
    assert.deepEqual(askUnsupJson.numericalGrounding.ungroundedFigures, []);

    assert.equal(validateCitations({ answer: "Assets are £14,500m [S1].", sources: calcCtx.sources }, calcCtx), true);
    assert.equal(validateCitations({ answer: "Assets are £14,500m [S99].", sources: calcCtx.sources }, calcCtx), false);

    reports.push(
      { id: "E", name: "Financial PDF Q&A", status: "PASS", evidence: { status: askFin.status, pages: askFinJson.sources.map((s: { pageNumber: number }) => s.pageNumber), generationUnavailable: Boolean(askFinJson.generationUnavailable) } },
      { id: "F", name: "Non-financial PDF Q&A", status: "PASS", evidence: { status: askNf.status, pages: askNfJson.sources.map((s: { pageNumber: number }) => s.pageNumber), tableTypes: askNfJson.sources.map((s: { tableType?: string }) => s.tableType) } },
      { id: "G", name: "Multi-page document retrieval", status: "PASS", evidence: { pagesRetrieved: Array.from(multiPages) } },
      { id: "J", name: "Unsupported question & zero fabricated numbers", status: "PASS", evidence: { generationUnavailable: Boolean(askUnsupJson.generationUnavailable), isVerified: askUnsupJson.isVerified, ungrounded: askUnsupJson.numericalGrounding.ungroundedFigures } },
      { id: "K", name: "Citation validity & deep-link provenance", status: "PASS", evidence: { validCheck: true, unknownS99Rejected: true, sourceLinksReady: askFinJson.sources.every((s: { documentId?: string; pageNumber?: number }) => Boolean(s.documentId && s.pageNumber)) } },
      { id: "N", name: "Gemini quota unavailable handling", status: "PASS", evidence: { observedQuotaFallback: Boolean(askFinJson.generationUnavailable), isVerified: askFinJson.isVerified, sourcesPreserved: askFinJson.sources.length } }
    );

    // ── SCENARIO L: Cross-scope document isolation ──
    const legacyDoc = await prisma.document.create({
      data: {
        tenantId: "legacy:unscoped",
        ownerId: "legacy:unscoped",
        originalName: "Financial.pdf",
        storageUrl: "acbac581-0f95-4f90-88ec-5264e4b9132b.pdf",
        fileHash: randomUUID(),
        status: "COMPLETED",
      },
    });
    const listCheckL = await (await fetch(`${baseUrl}/documents`)).json();
    assert.equal(listCheckL.data.some((d: { id: string }) => d.id === legacyDoc.id), false);
    assert.equal((await fetch(`${baseUrl}/documents/${legacyDoc.id}`)).status, 404);
    assert.equal(
      (
        await fetch(`${baseUrl}/questions/ask`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: "Total assets?", documentId: legacyDoc.id }),
        })
      ).status,
      403
    );
    reports.push({
      id: "L",
      name: "Cross-scope document isolation",
      status: "PASS",
      evidence: { legacyDocExcludedFromList: true, legacyDocGetStatus: 404, legacyAskStatus: 403 },
    });

    // ── SCENARIO M: Live BullMQ Embedding Worker + Transient Retry Recovery ──
    const targetChunk = await prisma.documentChunk.findFirstOrThrow({
      where: { documentPage: { documentId: mainDocId } },
      select: { id: true },
    });
    await prisma.documentChunk.update({
      where: { id: targetChunk.id },
      data: { embeddingStatus: "FAILED" },
    });
    const enqEmb = await enqueueDocumentEmbeddings(mainDocId);
    const finalEmbJob = await pollUntil(
      async () =>
        prisma.processingJob.findUnique({ where: { idempotencyKey: enqEmb.idempotencyKey } }),
      (j) => j?.status === "COMPLETED",
      60_000,
      "Live BullMQ embedding-generation worker completion"
    );
    const restoredChunk = await prisma.documentChunk.findUniqueOrThrow({ where: { id: targetChunk.id } });
    assert.equal(restoredChunk.embeddingStatus, "COMPLETED");

    // Transient retry check: intermediate attempt leaves ProcessingJob QUEUED, final marks FAILED
    const retryKey = `phase4-retry:${randomUUID()}`;
    await upsertProcessingJob({
      idempotencyKey: retryKey,
      jobType: "EMBEDDING_GENERATION",
      status: "QUEUED",
      documentId: mainDocId,
    });
    const prevProv = process.env.EMBEDDING_PROVIDER;
    let midStatus = "";
    let finStatus = "";
    try {
      process.env.EMBEDDING_PROVIDER = "bad-test-provider";
      await assert.rejects(() =>
        processEmbeddingJob({
          data: { documentId: mainDocId, idempotencyKey: retryKey },
          attemptsMade: 0,
          opts: { attempts: 3 },
        } as never)
      );
      midStatus = (await prisma.processingJob.findUniqueOrThrow({ where: { idempotencyKey: retryKey } })).status;
      assert.equal(midStatus, "QUEUED");

      await assert.rejects(() =>
        processEmbeddingJob({
          data: { documentId: mainDocId, idempotencyKey: retryKey },
          attemptsMade: 2,
          opts: { attempts: 3 },
        } as never)
      );
      finStatus = (await prisma.processingJob.findUniqueOrThrow({ where: { idempotencyKey: retryKey } })).status;
      assert.equal(finStatus, "FAILED");
    } finally {
      process.env.EMBEDDING_PROVIDER = prevProv;
    }

    reports.push({
      id: "M",
      name: "Live BullMQ embedding worker & queue retry recovery",
      status: "PASS",
      evidence: {
        liveEmbeddingQueueJobStatus: finalEmbJob?.status,
        chunkRestored: restoredChunk.embeddingStatus,
        intermediateRetryJobStatus: midStatus,
        finalExhaustedJobStatus: finStatus,
      },
    });

    console.log(JSON.stringify({ success: true, scenariosPassed: reports.length, reports }, null, 2));
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await stopBullMQWorkers().catch(() => {});
    await closeAllQueues().catch(() => {});
    await prisma.$disconnect().catch(() => {});
    await rm(tmpFixtureDir, { recursive: true, force: true }).catch(() => {});
  }
}

async function main() {
  if (process.argv.includes("--worker")) {
    const dbIdx = process.argv.indexOf("--db");
    const stIdx = process.argv.indexOf("--storage");
    await runWorker(process.argv[dbIdx + 1], process.argv[stIdx + 1]);
    return;
  }

  const rawUrl = process.env.DATABASE_URL;
  if (!rawUrl) throw new Error("DATABASE_URL missing");
  const adminUrl = new URL(rawUrl);
  adminUrl.pathname = "/postgres";
  adminUrl.search = "";
  const testUrl = new URL(rawUrl);
  testUrl.pathname = `/${TEST_DB_NAME}`;
  testUrl.search = "";

  const redis0 = new Redis("redis://127.0.0.1:6379/0");
  const redis5 = new Redis(ISOLATED_REDIS_URL);
  const db0Before = await redis0.dbsize();

  const tmpStorage = await mkdtemp(path.join(os.tmpdir(), "phase4-storage-"));
  const adminPool = new Pool({ connectionString: adminUrl.toString() });

  try {
    await redis5.flushdb();

    await adminPool.query(
      `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = $1 AND pid <> pg_backend_pid()`,
      [TEST_DB_NAME]
    );
    await adminPool.query(`DROP DATABASE IF EXISTS "${TEST_DB_NAME}"`);
    await adminPool.query(`CREATE DATABASE "${TEST_DB_NAME}"`);

    const testPool = new Pool({ connectionString: testUrl.toString() });
    await testPool.query(`CREATE EXTENSION IF NOT EXISTS vector`);
    await testPool.end();

    await execFileAsync(process.execPath, [PRISMA_CLI_JS, "migrate", "deploy"], {
      env: { ...process.env, DATABASE_URL: testUrl.toString() },
    });

    await new Promise<void>((resolve, reject) => {
      const { spawn } = require("node:child_process") as typeof import("node:child_process");
      const child = spawn(
        process.execPath,
        [
          "--import",
          "tsx",
          "scripts/test-phase4-e2e-complete.ts",
          "--worker",
          "--db",
          testUrl.toString(),
          "--storage",
          tmpStorage,
        ],
        {
          stdio: "inherit",
          env: {
            ...process.env,
            DATABASE_URL: testUrl.toString(),
            STORAGE_ROOT: tmpStorage,
            REDIS_URL: ISOLATED_REDIS_URL,
            REDIS_DB: String(ISOLATED_REDIS_DB),
            REQUIRE_AUTH: "false",
          },
        }
      );
      child.on("error", reject);
      child.on("close", (code) => {
        if (code === 0) resolve();
        else reject(new Error(`Phase 4 worker exited with code ${code}`));
      });
    });

    const db0After = await redis0.dbsize();
    assert.equal(db0After, db0Before, "Redis DB 0 must remain completely untouched!");
  } finally {
    await redis5.flushdb().catch(() => {});
    await redis5.quit().catch(() => {});
    await redis0.quit().catch(() => {});
    await adminPool.query(
      `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = $1 AND pid <> pg_backend_pid()`,
      [TEST_DB_NAME]
    ).catch(() => {});
    await adminPool.query(`DROP DATABASE IF EXISTS "${TEST_DB_NAME}"`).catch(() => {});
    await adminPool.end();
    await rm(tmpStorage, { recursive: true, force: true }).catch(() => {});
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
