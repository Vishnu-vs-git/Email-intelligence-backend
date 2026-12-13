/**
 * Isolated Phase 2.4 PostgreSQL persistence, empty-page stale chunk pruning,
 * unchanged embedding preservation, and RAG retrieval compatibility verification.
 * Uses temporary database `email_intelligence_phase24_test` and drops it in finally.
 */

import "dotenv/config";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { createRequire } from "node:module";
import path from "node:path";
import { promisify } from "node:util";
import type { Pool as PoolType } from "pg";

const require = createRequire(import.meta.url);
const { Pool } = require("pg") as {
  Pool: new (opts: { connectionString: string }) => PoolType;
};

const execFileAsync = promisify(execFile);
const TEST_DB_NAME = "email_intelligence_phase24_test";
const PRISMA_CLI_JS = path.resolve("node_modules/prisma/build/index.js");

function sha256(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

async function runWorker(dbUrl: string) {
  process.env.DATABASE_URL = dbUrl;
  const { default: prisma } = await import("../src/config/database.js");
  const { persistDocumentExtraction } = await import("../src/repositories/document.repository.js");
  const { applyNomicPrefix } = await import("../src/services/embedding/ollama-embedding.service.js");
  const { buildContext } = await import("../src/services/ai/context-builder.service.js");

  const dbCheck = await prisma.$queryRawUnsafe<Array<{ db: string }>>(
    `SELECT current_database() AS db`
  );
  assert.equal(dbCheck[0].db, TEST_DB_NAME);

  const email = await prisma.email.create({
    data: {
      tenantId: "phase24-tenant",
      ownerId: "phase24-owner",
      originalName: "phase24.eml",
      storagePath: "quarantine/emails/phase24.eml",
      fileHash: randomUUID(),
      status: "COMPLETED",
      scanStatus: "CLEAN",
    },
  });

  const att = await prisma.attachment.create({
    data: {
      emailId: email.id,
      tenantId: "phase24-tenant",
      ownerId: "phase24-owner",
      attachmentIndex: 0,
      originalName: "phase24.pdf",
      storagePath: "quarantine/attachments/phase24.pdf",
      approvedStoragePath: "approved/documents/phase24.pdf",
      isPdf: true,
      fileSize: BigInt(2048),
      fileHash: randomUUID(),
      scanStatus: "CLEAN",
      approvalStatus: "APPROVED",
    },
  });

  const doc = await prisma.document.create({
    data: {
      tenantId: "phase24-tenant",
      ownerId: "phase24-owner",
      attachmentId: att.id,
      attachmentTenantId: "phase24-tenant",
      attachmentOwnerId: "phase24-owner",
      originalName: "phase24.pdf",
      storageUrl: "approved/documents/phase24.pdf",
      fileHash: att.fileHash,
      status: "PROCESSING",
    },
  });

  const stableText = "[Section: Overview]\nThis stable executive summary paragraph must keep its COMPLETED embedding across re-extractions.";
  const stableHash = sha256(stableText);
  const removedP1Text = "[Section: Old]\nTemporary note removed on page 1 re-run.";
  const tableChunkText = "[Table | Page 1 | Schedule]\nHeaders: Metric | Value\nColumns: 2\nRows 1..1:\n- Line A=10 | Line B=20";
  const p2Text = "Page 2 text prior to becoming blank.";

  // Pass 1: persist 3 chunks on Page 1 and 1 chunk on Page 2
  await persistDocumentExtraction(doc.id, {
    document_metadata: {
      document_id: doc.id,
      email_id: email.id,
      attachment_id: att.id,
      file_name: "phase24.pdf",
      file_path: "approved/documents/phase24.pdf",
      file_sha256: att.fileHash,
      total_pages: 2,
      processed_pages: 2,
      failed_pages: 0,
    },
    pages: [
      {
        page_number: 1,
        status: "COMPLETED",
        narrative: {
          extraction_method: "pymupdf_native",
          average_confidence: 100.0,
          blocks: [
            { role: "heading", text: "Overview", bbox: [40, 40, 300, 70] },
            { role: "paragraph", text: "This stable executive summary paragraph must keep its COMPLETED embedding across re-extractions.", bbox: [40, 80, 500, 120] },
          ],
        },
        tables: [],
        charts: [],
        images: [],
      },
      {
        page_number: 2,
        status: "COMPLETED",
        narrative: {
          extraction_method: "pymupdf_native",
          average_confidence: 100.0,
          blocks: [{ role: "paragraph", text: p2Text, bbox: [40, 80, 400, 110] }],
        },
        tables: [],
        charts: [],
        images: [],
      },
    ],
    chunks: [
      {
        page_number: 1,
        chunk_index: 0,
        content: stableText,
        content_type: "NARRATIVE",
        heading_context: "Overview",
        source_coordinates: { bboxes: [[40, 80, 500, 120]] },
        extraction_method: "pymupdf_native",
        confidence: 100,
        token_count: 24,
        start_char: 10,
        end_char: 10 + "This stable executive summary paragraph must keep its COMPLETED embedding across re-extractions.".length,
        content_hash: stableHash,
        metadata: {
          document_id: doc.id,
          email_id: email.id,
          attachment_id: att.id,
          page_number: 1,
          page_range: [1, 1],
          offsets_basis: "document_page_extracted_text",
        },
      },
      {
        page_number: 1,
        chunk_index: 1,
        content: removedP1Text,
        content_type: "NARRATIVE",
        heading_context: "Old",
        source_coordinates: { bboxes: [[40, 150, 500, 180]] },
        extraction_method: "pymupdf_native",
        confidence: 100,
        token_count: 14,
        content_hash: sha256(removedP1Text),
        metadata: { document_id: doc.id, page_number: 1, page_range: [1, 1] },
      },
      {
        page_number: 1,
        chunk_index: 2,
        content: tableChunkText,
        content_type: "FINANCIAL_TABLE",
        heading_context: "Schedule",
        source_coordinates: { bbox: [40, 200, 500, 300] },
        extraction_method: "pymupdf_find_tables",
        confidence: 100,
        token_count: 35,
        start_char: null,
        end_char: null,
        content_hash: sha256(tableChunkText),
        metadata: {
          document_id: doc.id,
          table_id: "page_1_table_1",
          table_type: "non_financial",
          row_range: [1, 1],
        },
      },
      {
        page_number: 2,
        chunk_index: 0,
        content: p2Text,
        content_type: "NARRATIVE",
        heading_context: null,
        source_coordinates: { bboxes: [[40, 80, 400, 110]] },
        extraction_method: "pymupdf_native",
        confidence: 100,
        token_count: 12,
        start_char: 0,
        end_char: p2Text.length,
        content_hash: sha256(p2Text),
        metadata: { document_id: doc.id, page_number: 2, page_range: [2, 2] },
      },
    ],
  });

  // Simulate an existing COMPLETED 768-dim embedding on Page 1 chunk_index = 0
  const syntheticVectorLiteral = `[${Array.from({ length: 768 }, (_, i) => (i === 0 ? "0.125" : "0.001")).join(",")}]`;
  const p1Chunk0 = await prisma.documentChunk.findFirstOrThrow({
    where: { documentPage: { documentId: doc.id, pageNumber: 1 }, chunkIndex: 0 },
  });
  await prisma.$executeRawUnsafe(
    `UPDATE "DocumentChunk"
     SET embedding = $1::vector, "embeddingStatus" = 'COMPLETED'
     WHERE id = $2::uuid`,
    syntheticVectorLiteral,
    p1Chunk0.id
  );

  // Pass 2: Page 1 keeps only chunk 0 (same content_hash, updated metadata), Page 2 becomes COMPLETED with 0 chunks!
  const persistPass2 = await persistDocumentExtraction(doc.id, {
    document_metadata: {
      document_id: doc.id,
      email_id: email.id,
      attachment_id: att.id,
      file_name: "phase24.pdf",
      file_path: "approved/documents/phase24.pdf",
      file_sha256: att.fileHash,
      total_pages: 2,
      processed_pages: 2,
      failed_pages: 0,
    },
    pages: [
      {
        page_number: 1,
        status: "COMPLETED",
        narrative: {
          extraction_method: "pymupdf_native",
          average_confidence: 100.0,
          blocks: [
            { role: "heading", text: "Overview", bbox: [40, 40, 300, 70] },
            { role: "paragraph", text: "This stable executive summary paragraph must keep its COMPLETED embedding across re-extractions.", bbox: [40, 80, 500, 120] },
          ],
        },
        tables: [],
        charts: [],
        images: [],
      },
      {
        page_number: 2,
        status: "COMPLETED",
        narrative: { extraction_method: "skipped_blank_page", average_confidence: 0.0, blocks: [] },
        tables: [],
        charts: [],
        images: [],
      },
    ],
    chunks: [
      {
        page_number: 1,
        chunk_index: 0,
        content: stableText,
        content_type: "NARRATIVE",
        heading_context: "Overview",
        source_coordinates: { bboxes: [[40, 80, 500, 120]] },
        extraction_method: "pymupdf_native",
        confidence: 100,
        token_count: 24,
        start_char: 10,
        end_char: 10 + "This stable executive summary paragraph must keep its COMPLETED embedding across re-extractions.".length,
        content_hash: stableHash,
        metadata: {
          document_id: doc.id,
          email_id: email.id,
          attachment_id: att.id,
          page_number: 1,
          page_range: [1, 1],
          offsets_basis: "document_page_extracted_text",
          verified_pass2: true,
        },
      },
    ],
  });

  assert.equal(persistPass2.skippedExistingEmbeddings, 1);

  const remainingChunks = await prisma.documentChunk.findMany({
    where: { documentPage: { documentId: doc.id } },
    include: { documentPage: { select: { pageNumber: true } } },
  });
  assert.equal(remainingChunks.length, 1);
  assert.equal(remainingChunks[0].id, p1Chunk0.id);
  assert.equal(remainingChunks[0].embeddingStatus, "COMPLETED");
  assert.equal((remainingChunks[0].metadata as Record<string, unknown>).verified_pass2, true);

  // Verify the actual vector column remained populated (not overwritten to NULL)
  const vecCheck = await prisma.$queryRawUnsafe<Array<{ not_null: boolean }>>(
    `SELECT embedding IS NOT NULL AS not_null FROM "DocumentChunk" WHERE id = $1::uuid`,
    p1Chunk0.id
  );
  assert.equal(vecCheck[0].not_null, true);

  // Verify RAG compatibility: Nomic prefix + context builder
  const prefixed = applyNomicPrefix(remainingChunks[0].content, "RETRIEVAL_DOCUMENT");
  assert.ok(prefixed.startsWith("search_document:"));
  const built = buildContext([
    {
      chunkId: remainingChunks[0].id,
      documentId: doc.id,
      documentName: "phase24.pdf",
      pageNumber: remainingChunks[0].documentPage.pageNumber,
      content: remainingChunks[0].content,
      contentType: remainingChunks[0].contentType,
      headingContext: remainingChunks[0].headingContext,
      confidence: remainingChunks[0].confidence,
      relevanceScore: 0.92,
      rerankReason: "isolated test",
    },
  ]);
  assert.equal(built.totalChunks, 1);
  assert.ok(built.contextText.includes('<source id="S1">'));

  console.log(
    JSON.stringify({
      success: true,
      remainingChunks: remainingChunks.length,
      preservedEmbeddingId: p1Chunk0.id,
      skippedExistingEmbeddings: persistPass2.skippedExistingEmbeddings,
    })
  );
  await prisma.$disconnect();
}

async function main() {
  if (process.argv.includes("--worker")) {
    const idx = process.argv.indexOf("--db");
    await runWorker(process.argv[idx + 1]);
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

  const adminPool = new Pool({ connectionString: adminUrl.toString() });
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

    await execFileAsync(process.execPath, [PRISMA_CLI_JS, "migrate", "deploy"], {
      env: { ...process.env, DATABASE_URL: testUrl.toString() },
    });

    const { stdout } = await execFileAsync(
      process.execPath,
      ["--import", "tsx", "scripts/test-phase24-persistence-isolated.ts", "--worker", "--db", testUrl.toString()],
      { env: { ...process.env, DATABASE_URL: testUrl.toString() } }
    );
    console.log(stdout.trim());
  } finally {
    await adminPool.query(
      `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = $1 AND pid <> pg_backend_pid()`,
      [TEST_DB_NAME]
    ).catch(() => {});
    await adminPool.query(`DROP DATABASE IF EXISTS "${TEST_DB_NAME}"`).catch(() => {});
    await adminPool.end();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
