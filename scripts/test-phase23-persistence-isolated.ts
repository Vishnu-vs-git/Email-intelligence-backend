/**
 * Isolated Phase 2.3 PostgreSQL persistence & stale-table cleanup verification.
 * Uses temporary database `email_intelligence_phase23_test` and drops it in finally.
 */

import "dotenv/config";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { createRequire } from "node:module";
import path from "node:path";
import { promisify } from "node:util";
import type { Pool as PoolType } from "pg";

const require = createRequire(import.meta.url);
const { Pool } = require("pg") as {
  Pool: new (opts: { connectionString: string }) => PoolType;
};

const execFileAsync = promisify(execFile);
const TEST_DB_NAME = "email_intelligence_phase23_test";
const PRISMA_CLI_JS = path.resolve("node_modules/prisma/build/index.js");

async function runWorker(dbUrl: string) {
  process.env.DATABASE_URL = dbUrl;
  const { default: prisma } = await import("../src/config/database.js");
  const { persistDocumentExtraction } = await import("../src/repositories/document.repository.js");

  const dbCheck = await prisma.$queryRawUnsafe<Array<{ db: string }>>(`SELECT current_database() AS db`);
  assert.equal(dbCheck[0].db, TEST_DB_NAME);

  const email = await prisma.email.create({
    data: {
      tenantId: "phase23-tenant",
      ownerId: "phase23-owner",
      originalName: "phase23.eml",
      storagePath: "quarantine/emails/phase23.eml",
      fileHash: randomUUID(),
      status: "COMPLETED",
      scanStatus: "CLEAN",
    },
  });

  const att = await prisma.attachment.create({
    data: {
      emailId: email.id,
      tenantId: "phase23-tenant",
      ownerId: "phase23-owner",
      attachmentIndex: 0,
      originalName: "multi.pdf",
      storagePath: "quarantine/attachments/multi.pdf",
      approvedStoragePath: "approved/documents/multi.pdf",
      isPdf: true,
      fileSize: BigInt(1024),
      fileHash: randomUUID(),
      scanStatus: "CLEAN",
      approvalStatus: "APPROVED",
    },
  });

  const doc = await prisma.document.create({
    data: {
      tenantId: "phase23-tenant",
      ownerId: "phase23-owner",
      attachmentId: att.id,
      attachmentTenantId: "phase23-tenant",
      attachmentOwnerId: "phase23-owner",
      originalName: "multi.pdf",
      storageUrl: "approved/documents/multi.pdf",
      fileHash: att.fileHash,
      status: "PROCESSING",
    },
  });

  // Pass 1: Page 1 has two tables (p1_table_1 and p1_table_2), Page 2 has one table (p2_table_1)
  await persistDocumentExtraction(doc.id, {
    document_metadata: {
      document_id: doc.id,
      file_name: "multi.pdf",
      file_path: "approved/documents/multi.pdf",
      file_sha256: att.fileHash,
      total_pages: 2,
      processed_pages: 2,
      failed_pages: 0,
    },
    pages: [
      {
        page_number: 1,
        status: "COMPLETED",
        tables: [
          {
            table_id: "p1_table_1",
            page_number: 1,
            num_columns: 2,
            extraction_method: "financial_table_pipeline",
            rows: [
              { row_number: 1, y: 200, description: "Row A", cells: { "1": { text: "100" }, "2": { text: "200" } } },
              { row_number: 2, y: 240, description: "Row B", cells: { "1": { text: "300" }, "2": { text: "400" } } },
            ],
          },
          {
            table_id: "p1_table_2",
            page_number: 1,
            num_columns: 2,
            extraction_method: "pymupdf_find_tables",
            rows: [
              { row_number: 1, y: 500, description: "Stale Table", cells: { "1": { text: "X" }, "2": { text: "Y" } } },
            ],
          },
        ],
      },
      {
        page_number: 2,
        status: "COMPLETED",
        tables: [
          {
            table_id: "p2_table_1",
            page_number: 2,
            num_columns: 2,
            extraction_method: "pymupdf_find_tables",
            rows: [
              { row_number: 1, y: 180, description: "Keep P2", cells: { "1": { text: "Z1" }, "2": { text: "Z2" } } },
            ],
          },
        ],
      },
    ],
  });

  assert.equal(await prisma.extractedTable.count({ where: { documentId: doc.id } }), 3);

  // Pass 2: Reprocess ONLY Page 1 with 1 table and updated extraction_method
  await persistDocumentExtraction(doc.id, {
    document_metadata: {
      document_id: doc.id,
      file_name: "multi.pdf",
      file_path: "approved/documents/multi.pdf",
      file_sha256: att.fileHash,
      total_pages: 2,
      processed_pages: 1,
      failed_pages: 0,
    },
    pages: [
      {
        page_number: 1,
        status: "COMPLETED",
        tables: [
          {
            table_id: "p1_table_1",
            page_number: 1,
            num_columns: 2,
            extraction_method: "pymupdf_find_tables",
            rows: [
              { row_number: 1, y: 200, description: "Row A Updated", cells: { "1": { text: "150" }, "2": { text: "250" } } },
            ],
          },
        ],
      },
    ],
  });

  const remainingTables = await prisma.extractedTable.findMany({
    where: { documentId: doc.id },
    orderBy: [{ pageNumber: "asc" }, { tableKey: "asc" }],
    include: { rows: true },
  });
  assert.equal(remainingTables.length, 2);
  assert.equal(remainingTables[0].tableKey, "p1_table_1");
  assert.equal(remainingTables[0].extractionMethod, "pymupdf_find_tables");
  assert.equal(remainingTables[0].rows.length, 1);
  assert.equal(remainingTables[0].rows[0].description, "Row A Updated");
  assert.equal(remainingTables[1].tableKey, "p2_table_1");

  console.log(JSON.stringify({ success: true, remainingTableKeys: remainingTables.map((t) => `${t.tableKey}:${t.extractionMethod}`) }));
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
      ["--import", "tsx", "scripts/test-phase23-persistence-isolated.ts", "--worker", "--db", testUrl.toString()],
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
