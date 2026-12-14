/**
 * Isolated Phase 2.5 End-to-End Integration Harness:
 * Synthetic PDF -> Phase 2.4 Chunking -> PG Persistence -> BullMQ/Ollama Embedding (768d) ->
 * Vector / Keyword / Hybrid Search (with tenant isolation & sibling expansion) ->
 * Context Builder -> Answer Generation / Graceful Quota Fallback -> Verification.
 *
 * Uses temporary PostgreSQL database `email_intelligence_phase25_test` and temporary OS directory.
 * Never modifies production database records, Redis production queues, or Financial.pdf vectors.
 */

import "dotenv/config";
import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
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
const TEST_DB_NAME = "email_intelligence_phase25_test";
const PRISMA_CLI_JS = path.resolve("node_modules/prisma/build/index.js");
const PYTHON_BIN = path.resolve("src/python/document-processing/venv/Scripts/python.exe");
const PYTHON_MAIN = path.resolve("src/python/document-processing/main.py");

function sha256File(buf: Buffer): string {
  return createHash("sha256").update(buf).digest("hex");
}

async function generateSyntheticPdfFixtures(tmpRoot: string) {
  const pdfA = path.join(tmpRoot, "enterprise-report.pdf");
  const pdfB = path.join(tmpRoot, "confidential-beta.pdf");

  const pyScript = `
import pymupdf

def draw_table_page(page, title, headers, rows, start_y=90):
    page.insert_text((45, 55), title, fontsize=15, fontname="helv")
    num_cols = len(headers)
    col_w = 500.0 / num_cols
    x0 = 45.0
    row_h = 26.0
    all_rows = [headers] + rows
    for r_idx, r_vals in enumerate(all_rows):
        y = start_y + r_idx * row_h
        for c_idx, val in enumerate(r_vals):
            rx0 = x0 + c_idx * col_w
            rect = pymupdf.Rect(rx0, y, rx0 + col_w, y + row_h)
            page.draw_rect(rect, color=(0, 0, 0), width=0.6)
            if val is not None and str(val) != "":
                page.insert_text((rx0 + 5, y + 17), str(val), fontsize=8.5, fontname="helv")

doc_a = pymupdf.open()

# Page 1: Narrative ("Cloud Computing")
p1 = doc_a.new_page(width=595, height=842)
p1.insert_text((45, 65), "1. Cloud Computing Architecture", fontsize=16, fontname="helv")
p1.insert_textbox(
    pymupdf.Rect(45, 95, 545, 320),
    (
        "Cloud computing is the on-demand delivery of elastic compute servers, distributed storage, "
        "relational databases, and networking services over a private or public network with automated "
        "multi-tenant isolation. Under our 2025 platform standard, workloads scale horizontally across "
        "regional availability zones while enforcing cryptographic tenant boundaries and daily snapshot backups."
    ),
    fontsize=11,
    fontname="helv",
)

# Page 2: Financial Table with 24 rows (forces Phase 2.4 split), 0, and empty cell -> [EMPTY]
p2 = doc_a.new_page(width=595, height=842)
fin_rows = [
    ["Operating staff costs", "1,250", "1,180"],
    ["Property depreciation", "410", "395"],
    ["Cash equivalents", "0", "120"],
    ["Grant deferral", "", "50"],
]
for i in range(5, 21):
    fin_rows.append([f"Programme expense tranche {i}", f"{100 + i}", f"{90 + i}"])
fin_rows.extend([
    ["Total assets", "14,500", "13,200"],
    ["Total current liabilities", "(4,200)", "(3,900)"],
    ["Total non-current liabilities", "(1,800)", "(1,950)"],
    ["Total net assets", "8,500", "7,350"],
])
draw_table_page(
    p2,
    "2. Consolidated Financial Summary (In £m)",
    ["Line Item", "2025 Group (£m)", "2024 Group (£m)"],
    fin_rows,
)

# Page 3: Non-Financial Regional Infrastructure Table (23 rows -> splits into 2 slices)
p3 = doc_a.new_page(width=595, height=842)
inv_rows = []
for i in range(1, 22):
    inv_rows.append([f"Zone-{i:02d}", f"DC-{i:02d}", str(100 + i), "Tier-III"])
inv_rows.append(["Nordic", "OSL-04", "180", "Tier-III"])
inv_rows.append(["Alpine", "ZRH-02", "145", "Tier-IV"])
draw_table_page(
    p3,
    "3. Regional Infrastructure Inventory",
    ["Region", "Site Code", "Rack Capacity", "Service Tier"],
    inv_rows,
)

# Page 4: Multi-page Governance Comparison
p4 = doc_a.new_page(width=595, height=842)
p4.insert_text((45, 65), "4. Cloud Governance Comparison", fontsize=16, fontname="helv")
p4.insert_textbox(
    pymupdf.Rect(45, 95, 545, 320),
    (
        "Extending the Page 1 Cloud Computing Architecture controls, the 2025 governance audit "
        "mandates quarterly penetration reviews across Nordic OSL-04 and Alpine ZRH-02 facilities, "
        "complementing Page 1 disaster recovery guarantees with board-approved capital controls."
    ),
    fontsize=11,
    fontname="helv",
)
doc_a.save(r"""${pdfA}""")
doc_a.close()

# Tenant Beta private document
doc_b = pymupdf.open()
pb = doc_b.new_page(width=595, height=842)
pb.insert_text((45, 65), "Confidential Beta Memorandum", fontsize=16, fontname="helv")
pb.insert_textbox(
    pymupdf.Rect(45, 95, 545, 250),
    "Project Aurora Confidential Balance is £99,999m and sovereign reserve is £77,000m for Beta Org only.",
    fontsize=11,
    fontname="helv",
)
doc_b.save(r"""${pdfB}""")
doc_b.close()
`;

  await execFileAsync(PYTHON_BIN, ["-c", pyScript], {
    env: { ...process.env, OPENBLAS_NUM_THREADS: "1", OMP_NUM_THREADS: "1", MKL_NUM_THREADS: "1" },
  });

  return { pdfA, pdfB };
}

async function runWorker(dbUrl: string) {
  process.env.DATABASE_URL = dbUrl;
  const { default: prisma } = await import("../src/config/database.js");
  const { isRedisAvailable } = await import("../src/config/redis.js");
  const { persistDocumentExtraction } = await import("../src/repositories/document.repository.js");
  const {
    generatePendingEmbeddingsForDocument,
  } = await import("../src/services/document/document-processing.service.js");
  const { enqueueDocumentEmbeddings } = await import("../src/queues/embedding.queue.js");
  const { QUEUE_NAMES, getQueue, closeAllQueues } = await import("../src/queues/queue.js");
  const { createEmbeddingWorker } = await import("../src/workers/embedding-worker/embedding.worker.js");
  const { processEmbeddingJob } = await import("../src/workers/embedding-worker/embedding.processor.js");
  const { upsertProcessingJob } = await import("../src/repositories/processing.repository.js");
  const { searchSimilarChunks } = await import("../src/services/retrieval/vector-search.service.js");
  const { searchKeywordChunks } = await import("../src/services/retrieval/keyword-search.service.js");
  const { hybridSearch } = await import("../src/services/retrieval/hybrid-search.service.js");
  const { answerQuestion } = await import("../src/services/ai/question-answering.service.js");
  const { ApiError } = await import("../src/utils/api-error.js");

  const tmpRoot = await mkdtemp(path.join(os.tmpdir(), "phase25-e2e-"));
  const metrics: Record<string, unknown> = {};

  try {
    const { pdfA, pdfB } = await generateSyntheticPdfFixtures(tmpRoot);
    const [bufA, bufB] = await Promise.all([readFile(pdfA), readFile(pdfB)]);

    const emailA = await prisma.email.create({
      data: {
        tenantId: "tenant-alpha",
        ownerId: "owner-alpha",
        originalName: "alpha.eml",
        storagePath: "tmp/alpha.eml",
        fileHash: sha256File(Buffer.from("alpha-eml-" + randomUUID())),
        status: "COMPLETED",
        scanStatus: "CLEAN",
      },
    });
    const attA = await prisma.attachment.create({
      data: {
        emailId: emailA.id,
        tenantId: "tenant-alpha",
        ownerId: "owner-alpha",
        attachmentIndex: 0,
        originalName: "enterprise-report.pdf",
        storagePath: "tmp/alpha.pdf",
        approvedStoragePath: pdfA,
        isPdf: true,
        fileSize: BigInt(bufA.length),
        fileHash: sha256File(bufA),
        scanStatus: "CLEAN",
        approvalStatus: "APPROVED",
      },
    });
    const docA = await prisma.document.create({
      data: {
        tenantId: "tenant-alpha",
        ownerId: "owner-alpha",
        attachmentId: attA.id,
        attachmentTenantId: "tenant-alpha",
        attachmentOwnerId: "owner-alpha",
        originalName: "enterprise-report.pdf",
        storageUrl: pdfA,
        fileHash: attA.fileHash,
        status: "PROCESSING",
      },
    });

    const emailB = await prisma.email.create({
      data: {
        tenantId: "tenant-beta",
        ownerId: "owner-beta",
        originalName: "beta.eml",
        storagePath: "tmp/beta.eml",
        fileHash: sha256File(Buffer.from("beta-eml-" + randomUUID())),
        status: "COMPLETED",
        scanStatus: "CLEAN",
      },
    });
    const attB = await prisma.attachment.create({
      data: {
        emailId: emailB.id,
        tenantId: "tenant-beta",
        ownerId: "owner-beta",
        attachmentIndex: 0,
        originalName: "confidential-beta.pdf",
        storagePath: "tmp/beta.pdf",
        approvedStoragePath: pdfB,
        isPdf: true,
        fileSize: BigInt(bufB.length),
        fileHash: sha256File(bufB),
        scanStatus: "CLEAN",
        approvalStatus: "APPROVED",
      },
    });
    const docB = await prisma.document.create({
      data: {
        tenantId: "tenant-beta",
        ownerId: "owner-beta",
        attachmentId: attB.id,
        attachmentTenantId: "tenant-beta",
        attachmentOwnerId: "owner-beta",
        originalName: "confidential-beta.pdf",
        storageUrl: pdfB,
        fileHash: attB.fileHash,
        status: "PROCESSING",
      },
    });

    console.log("[Phase 2.5 E2E] Running Stage 1: Python extraction & persistence...");
    const outDirA = path.join(tmpRoot, "outA");
    const outJsonA = path.join(outDirA, "resA.json");
    const outDirB = path.join(tmpRoot, "outB");
    const outJsonB = path.join(outDirB, "resB.json");
    await mkdir(outDirA, { recursive: true });
    await mkdir(outDirB, { recursive: true });

    const pyEnv = {
      ...process.env,
      OPENBLAS_NUM_THREADS: "1",
      OMP_NUM_THREADS: "1",
      MKL_NUM_THREADS: "1",
    };

    await execFileAsync(
      PYTHON_BIN,
      [
        PYTHON_MAIN,
        "--pdf",
        pdfA,
        "--output-dir",
        outDirA,
        "--output-json",
        outJsonA,
        "--document-id",
        docA.id,
        "--email-id",
        emailA.id,
        "--attachment-id",
        attA.id,
      ],
      { env: pyEnv }
    );
    await execFileAsync(
      PYTHON_BIN,
      [
        PYTHON_MAIN,
        "--pdf",
        pdfB,
        "--output-dir",
        outDirB,
        "--output-json",
        outJsonB,
        "--document-id",
        docB.id,
        "--email-id",
        emailB.id,
        "--attachment-id",
        attB.id,
      ],
      { env: pyEnv }
    );

    const extA = JSON.parse(await readFile(outJsonA, "utf8"));
    const extB = JSON.parse(await readFile(outJsonB, "utf8"));

    assert.equal(extA.document_metadata.processed_pages, 4);
    assert.equal(extA.document_metadata.failed_pages, 0);
    assert.ok((extA.chunks ?? []).length >= 6);

    await persistDocumentExtraction(docA.id, extA);
    await persistDocumentExtraction(docB.id, extB);

    console.log("[Phase 2.5 E2E] Running Stage 2: BullMQ & live Ollama 768d embeddings...");
    const embedStart = Date.now();
    const redisUp = await isRedisAvailable();
    let usedBullMqWorker = false;

    if (redisUp) {
      const worker = createEmbeddingWorker();
      try {
        const queued = await enqueueDocumentEmbeddings(docA.id);
        await new Promise<void>((resolve, reject) => {
          const timer = setTimeout(() => reject(new Error("BullMQ embedding job timed out")), 120_000);
          worker.on("completed", (job) => {
            if (job.id === queued.jobId) {
              clearTimeout(timer);
              resolve();
            }
          });
          worker.on("failed", (job, err) => {
            if (job?.id === queued.jobId) {
              clearTimeout(timer);
              reject(err);
            }
          });
        });
        usedBullMqWorker = true;
      } finally {
        await worker.close();
        const q = getQueue(QUEUE_NAMES.EMBEDDING);
        const testJob = await q.getJob(`doc-embeddings_${docA.id}`).catch(() => null);
        await testJob?.remove().catch(() => {});
      }
    } else {
      await generatePendingEmbeddingsForDocument(docA.id, { provider: "ollama", batchSize: 5 });
    }

    const embedDocB = await generatePendingEmbeddingsForDocument(docB.id, {
      provider: "ollama",
      batchSize: 5,
    });
    const embedElapsedMs = Date.now() - embedStart;
    assert.equal(embedDocB.failed, 0);

    // Verify 768 dimensions and Ollama provenance in pgvector
    const dimCheck = await prisma.$queryRawUnsafe<
      Array<{ total: number; completed: number; dims768: number; ollama_meta: number }>
    >(
      `SELECT
         COUNT(*)::int AS total,
         COUNT(*) FILTER (WHERE "embeddingStatus" = 'COMPLETED')::int AS completed,
         COUNT(*) FILTER (WHERE vector_dims(embedding) = 768)::int AS dims768,
         COUNT(*) FILTER (WHERE metadata->>'embeddingProvider' = 'ollama')::int AS ollama_meta
       FROM "DocumentChunk" dc
       INNER JOIN "DocumentPage" dp ON dp.id = dc."documentPageId"
       WHERE dp."documentId" IN ($1::uuid, $2::uuid)`,
      docA.id,
      docB.id
    );
    assert.equal(dimCheck[0].total, dimCheck[0].completed);
    assert.equal(dimCheck[0].total, dimCheck[0].dims768);
    assert.equal(dimCheck[0].total, dimCheck[0].ollama_meta);

    // Verify extraction-vs-embedding separation: resetting one chunk to FAILED leaves Document.status COMPLETED
    // and re-running embedding recovery restores it without re-running Python PDF extraction.
    const oneChunk = await prisma.documentChunk.findFirstOrThrow({
      where: { documentPage: { documentId: docA.id } },
      select: { id: true },
    });
    await prisma.documentChunk.update({
      where: { id: oneChunk.id },
      data: { embeddingStatus: "FAILED" },
    });
    const retryEmbedRun = await generatePendingEmbeddingsForDocument(docA.id, {
      provider: "ollama",
      batchSize: 5,
    });
    assert.equal(retryEmbedRun.generated, 1);
    assert.equal(retryEmbedRun.failed, 0);
    const docAAfterRetry = await prisma.document.findUniqueOrThrow({ where: { id: docA.id } });
    assert.equal(docAAfterRetry.status, "COMPLETED");

    // Verify idempotency: unchanged COMPLETED chunks are skipped on subsequent run
    const secondEmbedRun = await generatePendingEmbeddingsForDocument(docA.id, {
      provider: "ollama",
      batchSize: 5,
    });
    assert.equal(secondEmbedRun.generated, 0);
    assert.ok(secondEmbedRun.skipped > 0);

    // Verify embedding.processor retry-pending vs terminal-failure job tracking
    const retryTestKey = `test-embed-retry:${randomUUID()}`;
    await upsertProcessingJob({
      idempotencyKey: retryTestKey,
      jobType: "EMBEDDING_GENERATION",
      status: "QUEUED",
      documentId: docA.id,
    });
    const prevProv = process.env.EMBEDDING_PROVIDER;
    try {
      process.env.EMBEDDING_PROVIDER = "invalid-provider-for-retry-test";
      await assert.rejects(() =>
        processEmbeddingJob({
          data: { documentId: docA.id, idempotencyKey: retryTestKey },
          attemptsMade: 0,
          opts: { attempts: 3 },
        } as never)
      );
      const midJob = await prisma.processingJob.findUniqueOrThrow({
        where: { idempotencyKey: retryTestKey },
      });
      assert.equal(midJob.status, "QUEUED");

      await assert.rejects(() =>
        processEmbeddingJob({
          data: { documentId: docA.id, idempotencyKey: retryTestKey },
          attemptsMade: 2,
          opts: { attempts: 3 },
        } as never)
      );
      const finalJob = await prisma.processingJob.findUniqueOrThrow({
        where: { idempotencyKey: retryTestKey },
      });
      assert.equal(finalJob.status, "FAILED");
    } finally {
      process.env.EMBEDDING_PROVIDER = prevProv;
    }

    console.log("[Phase 2.5 E2E] Running Stage 3: Vector/Keyword/Hybrid retrieval & tenant isolation...");
    const alphaScope = { tenantId: "tenant-alpha", ownerId: "owner-alpha" };

    const tVec0 = Date.now();
    const vecNarrative = await searchSimilarChunks("What does cloud computing mean?", 5, alphaScope);
    const vectorSearchMs = Date.now() - tVec0;
    assert.ok(vecNarrative.length > 0);
    assert.ok(vecNarrative.every((r) => r.documentId === docA.id));
    assert.ok(vecNarrative.some((r) => r.pageNumber === 1));

    const tKw0 = Date.now();
    const kwInventory = await searchKeywordChunks("Nordic OSL-04", 5, alphaScope);
    const keywordSearchMs = Date.now() - tKw0;
    assert.ok(kwInventory.length > 0);
    assert.ok(kwInventory.every((r) => r.documentId === docA.id));
    assert.ok(kwInventory.some((r) => r.pageNumber === 3 && /180/.test(r.content)));

    // Cross-tenant isolation check: tenant-alpha search NEVER returns tenant-beta content
    const crossTenantVec = await searchSimilarChunks(
      "Project Aurora Confidential Balance 99,999",
      5,
      alphaScope
    );
    const crossTenantKw = await searchKeywordChunks("Project Aurora 99,999", 5, alphaScope);
    assert.equal(crossTenantVec.some((r) => r.documentId === docB.id), false);
    assert.equal(crossTenantKw.some((r) => r.documentId === docB.id), false);

    // Unauthorized documentId access rejected with 403
    await assert.rejects(
      () =>
        answerQuestion("What is the sovereign reserve?", {
          filters: { ...alphaScope, documentId: docB.id },
        }),
      (err: unknown) => err instanceof ApiError && err.statusCode === 403
    );

    // Scenarios B, C, D, F retrieval checks
    const tHyb0 = Date.now();
    const hybB = await hybridSearch(
      "What are the total assets and total liabilities in 2025?",
      5,
      alphaScope
    );
    const hybridSearchMs = Date.now() - tHyb0;
    assert.ok(hybB.some((r) => r.pageNumber === 2 && /14,500/.test(r.content)));

    const hybC = await hybridSearch(
      "What values are reported in the consolidated financial table on page 2?",
      8,
      alphaScope
    );
    const p2Slices = hybC.filter((r) => r.pageNumber === 2 && r.contentType === "FINANCIAL_TABLE");
    assert.equal(p2Slices.length, 2, "Expected both Page 2 financial slices via sibling expansion");
    assert.ok(p2Slices.some((s) => /\[EMPTY\]/.test(s.content)));

    const hybD = await hybridSearch(
      "Compare cloud computing architecture and governance between page 1 and page 4",
      8,
      alphaScope
    );
    const pagesInD = new Set(hybD.map((r) => r.pageNumber));
    assert.ok(pagesInD.has(1) && pagesInD.has(4), "Expected both Page 1 and Page 4 for comparison");

    const hybF = await hybridSearch(
      "Regional Infrastructure Inventory rack capacity OSL-04",
      8,
      alphaScope
    );
    const p3Slices = hybF.filter((r) => r.pageNumber === 3 && r.contentType === "FINANCIAL_TABLE");
    assert.equal(p3Slices.length, 2, "Expected both Page 3 non-financial table slices");

    console.log("[Phase 2.5 E2E] Running Stage 4: E2E Question Answering Scenarios A-F...");
    const qaStart = Date.now();
    const scenarios = [
      { key: "A_narrative", q: "What does cloud computing mean according to the document?" },
      { key: "B_financial", q: "What were total assets and total current liabilities in 2025?" },
      { key: "C_table", q: "What is Cash equivalents and Grant deferral in the Page 2 consolidated financial table?" },
      { key: "D_multipage", q: "Compare cloud computing governance controls between Page 1 and Page 4." },
      { key: "E_unsupported", q: "What was the SpaceX Mars launch budget in 2030?" },
      { key: "F_non_financial_table", q: "What rack capacity and service tier are listed for Nordic OSL-04 in the Regional Infrastructure Inventory table?" },
    ];
    const qaResults: Record<string, unknown> = {};
    for (const sc of scenarios) {
      const tQ0 = Date.now();
      const res = await answerQuestion(sc.q, {
        filters: alphaScope,
        allowOllamaFallback: true,
      });
      console.log(`[Phase 2.5 E2E]   Scenario ${sc.key} completed in ${Date.now() - tQ0}ms (${res.answerProvider}, verified=${res.isVerified}, citValid=${res.isCitationValid}, insuff=${res.insufficientEvidence})`);
      qaResults[sc.key] = {
        elapsedMs: Date.now() - tQ0,
        answerProvider: res.answerProvider,
        rerankingStrategy: res.rerankingStrategy,
        isVerified: res.isVerified,
        isCitationValid: res.isCitationValid,
        insufficientEvidence: res.insufficientEvidence,
        sourcePages: res.sources.map((s) => `${s.sourceId}:p${s.pageNumber}`),
        ungrounded: res.numericalGrounding.ungroundedFigures,
        answerPreview: res.answer.slice(0, 180).replace(/\s+/g, " "),
      };
      if (sc.key === "E_unsupported") {
        assert.equal(res.insufficientEvidence, true);
        assert.deepEqual(res.numericalGrounding.ungroundedFigures, []);
      } else {
        assert.ok(res.sources.length > 0);
      }
    }
    const qaElapsedMs = Date.now() - qaStart;

    metrics.usedBullMqWorker = usedBullMqWorker;
    metrics.totalTestChunks = dimCheck[0].total;
    metrics.embedElapsedMs = embedElapsedMs;
    metrics.vectorSearchMs = vectorSearchMs;
    metrics.keywordSearchMs = keywordSearchMs;
    metrics.hybridSearchMs = hybridSearchMs;
    metrics.qaElapsedMs = qaElapsedMs;
    metrics.peakRssMb = Math.round((process.memoryUsage().rss / (1024 * 1024)) * 10) / 10;
    metrics.qaResults = qaResults;

    console.log(JSON.stringify({ success: true, metrics }, null, 2));
  } finally {
    await closeAllQueues().catch(() => {});
    await prisma.$disconnect().catch(() => {});
    await rm(tmpRoot, { recursive: true, force: true }).catch(() => {});
  }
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

    await new Promise<void>((resolve, reject) => {
      const child = spawn(
        process.execPath,
        ["--import", "tsx", "scripts/test-phase25-e2e-isolated.ts", "--worker", "--db", testUrl.toString()],
        {
          stdio: "inherit",
          env: { ...process.env, DATABASE_URL: testUrl.toString() },
        }
      );
      child.on("error", reject);
      child.on("close", (code) => {
        if (code === 0) resolve();
        else reject(new Error(`Worker exited with code ${code}`));
      });
    });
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
