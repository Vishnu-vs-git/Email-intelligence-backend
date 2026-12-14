import assert from "node:assert/strict";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import app from "../../src/app.js";
import prisma from "../../src/config/database.js";
import { STORAGE_PATHS } from "../../src/config/storage.js";

const LOCAL_DOC_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";
const LEGACY_DOC_ID = "f292a509-2189-4166-8320-660ba9e46a6d";
const OTHER_DOC_ID = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb";

async function withMockedDocumentStore(
  run: (baseUrl: string, tmpDir: string) => Promise<void>
) {
  const prevRequireAuth = process.env.REQUIRE_AUTH;
  process.env.REQUIRE_AUTH = "false";

  const tmpDir = await mkdtemp(path.join(os.tmpdir(), "phase31-doc-api-"));
  const approvedDir = path.join(tmpDir, "approved", "documents");
  const extractedDir = path.join(tmpDir, "approved", "extracted");
  const localDocAssetsDir = path.join(extractedDir, LOCAL_DOC_ID, "charts");
  const otherDocAssetsDir = path.join(extractedDir, OTHER_DOC_ID, "charts");
  const outsideFile = path.join(tmpDir, "outside-secret.txt");

  await mkdir(approvedDir, { recursive: true });
  await mkdir(localDocAssetsDir, { recursive: true });
  await mkdir(otherDocAssetsDir, { recursive: true });
  await writeFile(outsideFile, "TOP-SECRET-OUTSIDE-ROOT", "utf8");

  const samplePdfPath = path.join(approvedDir, "local-sample.pdf");
  const pdfBytes = Buffer.from("%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n%%EOF\n", "utf8");
  await writeFile(samplePdfPath, pdfBytes);

  const validChartPngPath = path.join(localDocAssetsDir, "chart_p1.png");
  const pngMagic = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  await writeFile(validChartPngPath, pngMagic);

  const otherTenantChartPath = path.join(otherDocAssetsDir, "secret.png");
  await writeFile(otherTenantChartPath, Buffer.from("OTHER-TENANT-PNG"));

  const prevApprovedRoot = STORAGE_PATHS.approvedDocuments;
  const prevExtractedRoot = STORAGE_PATHS.extractedAssets;
  STORAGE_PATHS.approvedDocuments = approvedDir;
  STORAGE_PATHS.extractedAssets = extractedDir;

  const docs = [
    {
      id: LOCAL_DOC_ID,
      tenantId: "local:org",
      ownerId: "local:operator",
      originalName: "local-sample.pdf",
      storageUrl: "local-sample.pdf",
      status: "COMPLETED",
      pageCount: 2,
      processingError: null,
      processedAt: new Date(),
      updatedAt: new Date(),
      metadata: { source: "test" },
      attachmentId: "11111111-1111-1111-1111-111111111111",
      attachments: [],
      attachment: {
        id: "11111111-1111-1111-1111-111111111111",
        emailId: "22222222-2222-2222-2222-222222222222",
        originalName: "local-sample.pdf",
        mimeType: "application/pdf",
        scanStatus: "CLEAN",
        approvalStatus: "APPROVED",
        approvedAt: new Date(),
      },
      _count: { pages: 2, tables: 1, charts: 1, images: 0, jobs: 1 },
      pages: [
        { id: "p1", pageNumber: 1, printedPageNumber: "1", classification: ["NARRATIVE"], classificationConf: 99, extractionMethod: "pymupdf", extractionConfidence: 100, extractionStatus: "COMPLETED", extractionError: null, _count: { chunks: 1, tables: 0, charts: 1, images: 0 } },
        { id: "p2", pageNumber: 2, printedPageNumber: "2", classification: ["FINANCIAL_TABLE"], classificationConf: 97, extractionMethod: "financial_table_pipeline", extractionConfidence: 96, extractionStatus: "COMPLETED", extractionError: null, _count: { chunks: 1, tables: 1, charts: 0, images: 0 } },
      ],
    },
    {
      id: LEGACY_DOC_ID,
      tenantId: "legacy:unscoped",
      ownerId: "legacy:unscoped",
      originalName: "Financial.pdf",
      storageUrl: "acbac581-0f95-4f90-88ec-5264e4b9132b.pdf",
      status: "COMPLETED",
      pageCount: 254,
      processingError: null,
      processedAt: new Date(),
      updatedAt: new Date(),
      metadata: {},
      attachmentId: null,
      attachments: [],
      attachment: null,
      _count: { pages: 254, tables: 70, charts: 15, images: 61, jobs: 1 },
      pages: [],
    },
    {
      id: "cccccccc-cccc-cccc-cccc-cccccccccccc",
      tenantId: "local:org",
      ownerId: "local:operator",
      originalName: "traversal.pdf",
      storageUrl: "..\\..\\outside-secret.txt",
      status: "COMPLETED",
      pageCount: 1,
      processingError: null,
      processedAt: new Date(),
      updatedAt: new Date(),
      metadata: {},
      attachmentId: null,
      attachments: [],
      attachment: null,
      _count: { pages: 1, tables: 0, charts: 0, images: 0, jobs: 0 },
      pages: [],
    },
  ];

  // Save original Prisma delegates
  const origDocFindMany = prisma.document.findMany;
  const origDocFindFirst = prisma.document.findFirst;
  const origPageGroupBy = prisma.documentPage.groupBy;
  const origPageFindMany = prisma.documentPage.findMany;
  const origChunkGroupBy = prisma.documentChunk.groupBy;
  const origJobFindMany = prisma.processingJob.findMany;
  const origTableFindMany = prisma.extractedTable.findMany;
  const origChartFindMany = prisma.extractedChart.findMany;
  const origChartFindFirst = prisma.extractedChart.findFirst;
  const origImageFindMany = prisma.extractedImage.findMany;
  const origImageFindFirst = prisma.extractedImage.findFirst;

  const docMutable = prisma.document as unknown as Record<string, unknown>;
  const pageMutable = prisma.documentPage as unknown as Record<string, unknown>;
  const chunkMutable = prisma.documentChunk as unknown as Record<string, unknown>;
  const jobMutable = prisma.processingJob as unknown as Record<string, unknown>;
  const tableMutable = prisma.extractedTable as unknown as Record<string, unknown>;
  const chartMutable = prisma.extractedChart as unknown as Record<string, unknown>;
  const imageMutable = prisma.extractedImage as unknown as Record<string, unknown>;

  docMutable.findMany = async (args?: { where?: { tenantId?: string; ownerId?: string } }) =>
    docs.filter(
      (d) =>
        (!args?.where?.tenantId || d.tenantId === args.where.tenantId) &&
        (!args?.where?.ownerId || d.ownerId === args.where.ownerId)
    );

  docMutable.findFirst = async (args?: {
    where?: { id?: string; tenantId?: string; ownerId?: string };
  }) =>
    docs.find(
      (d) =>
        d.id === args?.where?.id &&
        (!args?.where?.tenantId || d.tenantId === args.where.tenantId) &&
        (!args?.where?.ownerId || d.ownerId === args.where.ownerId)
    ) ?? null;

  pageMutable.groupBy = async () => [{ extractionStatus: "COMPLETED", _count: { _all: 2 } }];
  chunkMutable.groupBy = async () => [{ embeddingStatus: "COMPLETED", _count: { _all: 2 } }];
  jobMutable.findMany = async () => [];

  pageMutable.findMany = async (args?: { where?: { documentId?: string; pageNumber?: number } }) => {
    const base = docs[0].pages;
    if (args?.where?.pageNumber !== undefined) {
      return base.filter((p) => p.pageNumber === args.where!.pageNumber);
    }
    return base;
  };
  tableMutable.findMany = async (args?: { where?: { pageNumber?: number } }) => {
    const tables = [{ id: "t2", pageNumber: 2, tableKey: "p2_table_1", rows: [] }];
    return args?.where?.pageNumber !== undefined
      ? tables.filter((t) => t.pageNumber === args.where!.pageNumber)
      : tables;
  };
  chartMutable.findMany = async (args?: { where?: { pageNumber?: number } }) => {
    const charts = [
      { id: "c1", pageNumber: 1, chartKey: "p1_chart_1", imagePath: validChartPngPath },
    ];
    return args?.where?.pageNumber !== undefined
      ? charts.filter((c) => c.pageNumber === args.where!.pageNumber)
      : charts;
  };
  chartMutable.findFirst = async (args?: {
    where?: { documentId?: string; chartKey?: string };
  }) => {
    if (args?.where?.documentId !== LOCAL_DOC_ID) return null;
    if (args?.where?.chartKey === "p1_chart_1") return { imagePath: validChartPngPath };
    if (args?.where?.chartKey === "p1_escape_other") return { imagePath: otherTenantChartPath };
    if (args?.where?.chartKey === "p1_escape_fs") return { imagePath: outsideFile };
    return null;
  };
  imageMutable.findMany = async () => [];
  imageMutable.findFirst = async () => null;

  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;

  try {
    await run(`http://127.0.0.1:${port}`, tmpDir);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    docMutable.findMany = origDocFindMany;
    docMutable.findFirst = origDocFindFirst;
    pageMutable.groupBy = origPageGroupBy;
    pageMutable.findMany = origPageFindMany;
    chunkMutable.groupBy = origChunkGroupBy;
    jobMutable.findMany = origJobFindMany;
    tableMutable.findMany = origTableFindMany;
    chartMutable.findMany = origChartFindMany;
    chartMutable.findFirst = origChartFindFirst;
    imageMutable.findMany = origImageFindMany;
    imageMutable.findFirst = origImageFindFirst;
    STORAGE_PATHS.approvedDocuments = prevApprovedRoot;
    STORAGE_PATHS.extractedAssets = prevExtractedRoot;
    process.env.REQUIRE_AUTH = prevRequireAuth;
    await rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}

test("document APIs scope strictly to local:org/local:operator and exclude legacy:unscoped", async () => {
  await withMockedDocumentStore(async (baseUrl) => {
    const listResp = await fetch(`${baseUrl}/api/documents`);
    assert.equal(listResp.status, 200);
    const listBody = (await listResp.json()) as { data: Array<{ id: string }> };
    assert.ok(listBody.data.some((d) => d.id === LOCAL_DOC_ID));
    assert.equal(
      listBody.data.some((d) => d.id === LEGACY_DOC_ID),
      false,
      "legacy:unscoped document must never appear in local operator listing"
    );

    for (const suffix of [
      "",
      "/status",
      "/extraction",
      "/file",
      "/assets/chart/p1_chart_1",
    ]) {
      const legacyResp = await fetch(`${baseUrl}/api/documents/${LEGACY_DOC_ID}${suffix}`);
      assert.equal(legacyResp.status, 404, `Expected 404 for legacy doc route ${suffix}`);
    }

    const legacyRetryResp = await fetch(`${baseUrl}/api/documents/${LEGACY_DOC_ID}/retry`, {
      method: "POST",
    });
    assert.equal(legacyRetryResp.status, 404);

    const statusResp = await fetch(`${baseUrl}/api/documents/${LOCAL_DOC_ID}/status`);
    assert.equal(statusResp.status, 200);
    const statusJson = (await statusResp.json()) as {
      data: { pageStats: unknown[]; chunkStats: unknown[] };
    };
    assert.equal(statusJson.data.pageStats.length, 1);
    assert.equal(statusJson.data.chunkStats.length, 1);

    const badIdResp = await fetch(`${baseUrl}/api/documents/not-a-uuid`);
    assert.equal(badIdResp.status, 400);
  });
});

test("extraction endpoint supports optional page filtering and validates bad page queries", async () => {
  await withMockedDocumentStore(async (baseUrl) => {
    const allResp = await fetch(`${baseUrl}/api/documents/${LOCAL_DOC_ID}/extraction`);
    assert.equal(allResp.status, 200);
    const allJson = (await allResp.json()) as {
      data: { pages: unknown[]; tables: unknown[]; charts: unknown[]; requestedPage?: number };
    };
    assert.equal(allJson.data.pages.length, 2);
    assert.equal(allJson.data.tables.length, 1);
    assert.equal(allJson.data.charts.length, 1);
    assert.equal(allJson.data.requestedPage, undefined);

    const p2Resp = await fetch(`${baseUrl}/api/documents/${LOCAL_DOC_ID}/extraction?page=2`);
    assert.equal(p2Resp.status, 200);
    const p2Json = (await p2Resp.json()) as {
      data: { pages: Array<{ pageNumber: number }>; tables: unknown[]; charts: unknown[]; requestedPage: number };
    };
    assert.equal(p2Json.data.requestedPage, 2);
    assert.equal(p2Json.data.pages.length, 1);
    assert.equal(p2Json.data.pages[0].pageNumber, 2);
    assert.equal(p2Json.data.tables.length, 1);
    assert.equal(p2Json.data.charts.length, 0);

    const badPageResp = await fetch(`${baseUrl}/api/documents/${LOCAL_DOC_ID}/extraction?page=0`);
    assert.equal(badPageResp.status, 400);
  });
});

test("PDF streaming supports full GET, HTTP Byte Range 206, 416 invalid range, and blocks traversal", async () => {
  await withMockedDocumentStore(async (baseUrl) => {
    const fullResp = await fetch(`${baseUrl}/api/documents/${LOCAL_DOC_ID}/file`);
    assert.equal(fullResp.status, 200);
    assert.equal(fullResp.headers.get("content-type"), "application/pdf");
    assert.equal(fullResp.headers.get("accept-ranges"), "bytes");
    assert.equal(fullResp.headers.get("x-content-type-options"), "nosniff");
    const fullBytes = Buffer.from(await fullResp.arrayBuffer());
    assert.ok(fullBytes.toString("utf8").startsWith("%PDF-1.4"));

    // Byte range 0..7
    const partResp = await fetch(`${baseUrl}/api/documents/${LOCAL_DOC_ID}/file`, {
      headers: { Range: "bytes=0-7" },
    });
    assert.equal(partResp.status, 206);
    assert.equal(
      partResp.headers.get("content-range"),
      `bytes 0-7/${fullBytes.length}`
    );
    const partText = await partResp.text();
    assert.equal(partText, "%PDF-1.4");

    // Suffix byte range -6
    const suffixResp = await fetch(`${baseUrl}/api/documents/${LOCAL_DOC_ID}/file`, {
      headers: { Range: "bytes=-6" },
    });
    assert.equal(suffixResp.status, 206);
    assert.equal(await suffixResp.text(), "%%EOF\n");

    // Out-of-bounds byte range
    const oobResp = await fetch(`${baseUrl}/api/documents/${LOCAL_DOC_ID}/file`, {
      headers: { Range: "bytes=99999-" },
    });
    assert.equal(oobResp.status, 416);

    // Path traversal blocked
    const travResp = await fetch(
      `${baseUrl}/api/documents/cccccccc-cccc-cccc-cccc-cccccccccccc/file`
    );
    assert.equal(travResp.status, 403);
  });
});

test("asset streaming enforces document ownership, safe MIME headers, and blocks cross-doc/fs escape", async () => {
  await withMockedDocumentStore(async (baseUrl) => {
    const chartResp = await fetch(
      `${baseUrl}/api/documents/${LOCAL_DOC_ID}/assets/chart/p1_chart_1`
    );
    assert.equal(chartResp.status, 200);
    assert.equal(chartResp.headers.get("content-type"), "image/png");
    assert.equal(chartResp.headers.get("x-content-type-options"), "nosniff");
    const chartBuf = Buffer.from(await chartResp.arrayBuffer());
    assert.equal(chartBuf[0], 0x89);

    const badTypeResp = await fetch(
      `${baseUrl}/api/documents/${LOCAL_DOC_ID}/assets/script/p1_chart_1`
    );
    assert.equal(badTypeResp.status, 400);

    // Asset pointing to another document's directory must return 403
    const crossDocResp = await fetch(
      `${baseUrl}/api/documents/${LOCAL_DOC_ID}/assets/chart/p1_escape_other`
    );
    assert.equal(crossDocResp.status, 403);

    // Asset pointing outside extracted root must return 403
    const outsideResp = await fetch(
      `${baseUrl}/api/documents/${LOCAL_DOC_ID}/assets/chart/p1_escape_fs`
    );
    assert.equal(outsideResp.status, 403);

    // Path traversal key must be rejected (400 or 404 depending on URL normalization)
    const encodedTraversal = await fetch(
      `${baseUrl}/api/documents/${LOCAL_DOC_ID}/assets/chart/..%2Fsecret`
    );
    assert.equal(encodedTraversal.status, 400);
  });
});
