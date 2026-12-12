import "dotenv/config";
import assert from "node:assert/strict";
import http from "node:http";

import prisma from "../../src/config/database.js";
import app from "../../src/app.js";
import {
  processApprovedAttachmentDocument,
  processEmailEndToEnd,
} from "../../src/services/document/document-processing.service.js";
import { answerQuestion } from "../../src/services/ai/question-answering.service.js";
import { searchKeywordChunks } from "../../src/services/retrieval/keyword-search.service.js";
import { searchSimilarChunks } from "../../src/services/retrieval/vector-search.service.js";
import { hybridSearch } from "../../src/services/retrieval/hybrid-search.service.js";

const E2E_PAGES = "5,27,50,52,143,144,162,164,209";

async function runE2E() {
  try {
    console.log("1. Locate CLEAN incoming EML record...");
    const email = await prisma.email.findFirst({
      where: {
        originalName: "Financial_Review_Incoming_Email.eml",
        scanStatus: "CLEAN",
      },
    });
    assert.ok(email, "CLEAN Financial_Review_Incoming_Email.eml must exist in DB");

    console.log("2. Execute end-to-end EML -> ClamAV -> Approval -> PDF Extraction -> PGVector pipeline...");
    const pipelineOut = await processEmailEndToEnd(email.id, {
      pages: E2E_PAGES,
    });
    console.log("Pipeline result:", JSON.stringify(pipelineOut, null, 2));
    assert.equal(pipelineOut.status, "COMPLETED");
    assert.ok(pipelineOut.documents.length >= 1, "Expected at least one processed PDF document");

    const docSummary = pipelineOut.documents[0] as {
      documentId: string;
      attachmentId?: string;
      savedPages: number;
      savedTables: number;
      savedCharts: number;
      savedImages: number;
      upsertedChunks: number;
      embeddings: { generated: number; failed: number; skipped: number };
    };
    const docId = docSummary.documentId;
    assert.equal(docSummary.savedPages, 9);
    assert.equal(docSummary.savedTables, 5); // pages 143, 144, 162, 164, 209
    assert.equal(docSummary.savedCharts, 3); // Figure 3 (p50), Figures 5 & 6 (p52)
    assert.ok(docSummary.savedImages >= 2);
    assert.equal(docSummary.embeddings.failed, 0);

    console.log("3. Verify idempotency (second run skips unchanged chunk embeddings)...");
    const docRecord = await prisma.document.findUniqueOrThrow({ where: { id: docId } });
    const rerun = await processApprovedAttachmentDocument(docRecord.attachmentId, {
      pages: E2E_PAGES,
    });
    console.log("Idempotency rerun summary:", rerun);
    assert.equal(rerun.skippedExistingEmbeddings, docSummary.upsertedChunks);
    assert.equal(rerun.embeddings.generated, 0);

    console.log("4. Verify vector, keyword, and hybrid retrieval...");
    const vecHits = await searchSimilarChunks("Total assets at 31 March 2025", 5, { documentId: docId });
    const kwHits = await searchKeywordChunks("Property, plant and equipment", 5, { documentId: docId });
    const hybHits = await hybridSearch("Total taxpayers' equity 31 March 2025", 5, { documentId: docId });
    assert.ok(vecHits.length > 0, "Expected vector hits");
    assert.ok(kwHits.length > 0, "Expected keyword hits");
    assert.ok(hybHits.length > 0, "Expected hybrid RRF hits");

    console.log("5. Execute all 5 live QA test scenarios + API endpoint check...");
    const questions = [
      {
        label: "Narrative",
        q: "Who is the Financial Secretary to the Treasury mentioned in the Foreword, and what vision did the Invest 2035 Green Paper outline?",
        expectInsufficient: false,
      },
      {
        label: "Financial Table",
        q: "In the Consolidated Statement of Financial Position on page 144, what were Total assets and Total taxpayers' equity for Group as at 31 March 2025?",
        expectInsufficient: false,
      },
      {
        label: "Numerical Comparison",
        q: "How did Core Department & Agencies Total current assets compare between 31 March 2024 and 31 March 2025?",
        expectInsufficient: false,
      },
      {
        label: "Multi-Page (Chart + Note)",
        q: "What total liabilities figure is shown in Figure 3 on page 50, and what are Total Provisions Balances at 31 March in Note 19 on page 209?",
        expectInsufficient: false,
      },
      {
        label: "Insufficient Evidence",
        q: "What was HM Treasury's budget allocation for Mars colony habitats in 2029?",
        expectInsufficient: true,
      },
    ];

    for (const item of questions) {
      const qa = await answerQuestion(item.q, { filters: { documentId: docId } });
      console.log(`\n[${item.label}] Q: ${item.q}`);
      console.log(`  Answer: ${qa.answer}`);
      console.log(`  Verified=${qa.isVerified} Citations=${qa.isCitationValid} Insufficient=${qa.insufficientEvidence} Errors=${JSON.stringify(qa.verificationErrors)}`);
      console.log(`  Sources: ${qa.sources.map((s) => `${s.sourceId}(p.${s.pageNumber},${s.contentType})`).join(", ")}`);
      if (item.expectInsufficient) {
        assert.equal(qa.insufficientEvidence, true);
      } else {
        assert.ok(qa.sources.length > 0);
        assert.equal(qa.isCitationValid, true);
      }
    }

    // Quick live Express HTTP check on /api/documents/:id/extraction & /api/questions/ask.
    const server = http.createServer(app);
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const addr = server.address();
    const port = typeof addr === "object" && addr ? addr.port : 0;
    try {
      const extResp = await fetch(`http://127.0.0.1:${port}/api/documents/${docId}/extraction`);
      assert.equal(extResp.status, 200);
      const extData = (await extResp.json()) as {
        success: boolean;
        data: { pages: unknown[]; tables: unknown[]; charts: unknown[]; images: unknown[] };
      };
      assert.equal(extData.success, true);
      assert.equal(extData.data.pages.length, 9);
      assert.equal(extData.data.tables.length, 5);
      assert.equal(extData.data.charts.length, 3);
      console.log("\nAPI /extraction verified cleanly.");
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }

    console.log("\nE2E HM TREASURY WORKFLOW COMPLETED SUCCESSFULLY");
  } finally {
    await prisma.$disconnect();
  }
}

runE2E().catch((err) => {
  console.error("E2E TEST FAILED:", err);
  process.exit(1);
});
