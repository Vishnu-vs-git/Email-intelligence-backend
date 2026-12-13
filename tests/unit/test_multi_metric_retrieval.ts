import assert from "node:assert/strict";
import test from "node:test";

import {
  detectRequestedFinancialMetrics,
  hybridSearch,
  type TableChunkWithContext,
} from "../../src/services/retrieval/hybrid-search.service.js";
import type { VectorSearchResult } from "../../src/services/retrieval/vector-search.service.js";
import type { KeywordSearchResult } from "../../src/services/retrieval/keyword-search.service.js";

test("detectRequestedFinancialMetrics distinguishes single-metric vs multi-metric financial queries", () => {
  assert.deepEqual(
    detectRequestedFinancialMetrics(
      "What were the total assets of the Departmental Group as at 31 March 2025?"
    ).map((m) => m.id),
    ["total_assets"]
  );

  assert.deepEqual(
    detectRequestedFinancialMetrics(
      "What were the total current liabilities of the Departmental Group as at 31 March 2025?"
    ).map((m) => m.id),
    ["current_liabilities"]
  );

  assert.deepEqual(
    detectRequestedFinancialMetrics(
      "What was the total taxpayers' equity as at 31 March 2025?"
    ).map((m) => m.id),
    ["taxpayers_equity"]
  );

  assert.deepEqual(
    detectRequestedFinancialMetrics(
      "What were the total assets, total liabilities and total taxpayers' equity?"
    ).map((m) => m.id),
    ["total_assets", "total_liabilities", "taxpayers_equity"]
  );

  assert.deepEqual(
    detectRequestedFinancialMetrics(
      "Compare current assets and non-current liabilities."
    ).map((m) => m.id),
    ["current_assets", "non_current_liabilities"]
  );
});

test("hybridSearch expands complementary sibling table slices for multi-metric queries and preserves single-metric path", async () => {
  const assetsChunk: TableChunkWithContext = {
    id: "8dbea0a0-3964-46f3-ac08-7ee36d701809",
    documentPageId: "page-144-uuid",
    tableId: "p144_table_1",
    content:
      "[Financial Table | Page 144 | SoFP]\n- Total assets: 2025 Departmental Group=28,873",
    contentType: "FINANCIAL_TABLE",
    headingContext: "Consolidated Statement of Financial Position (SoFP) > as at 31 March 2025",
    confidence: 93.07,
    pageNumber: 144,
    documentId: "doc-fin",
    documentName: "Financial.pdf",
  };

  const liabEquityChunk: KeywordSearchResult = {
    id: "e26fd554-64b8-4a7c-a242-43d61a032397",
    content:
      "[Financial Table | Page 144 | SoFP]\n- Total current liabilities: 2025 Departmental Group=(181,784)\n- Total non-current liabilities: 2025 Departmental Group=(10,559)\n- Total taxpayers' equity: 2025 Departmental Group=(163,470)",
    contentType: "FINANCIAL_TABLE",
    headingContext: "Consolidated Statement of Financial Position (SoFP) > as at 31 March 2025",
    confidence: 95.41,
    rank: 0.9,
    pageNumber: 144,
    documentId: "doc-fin",
    documentName: "Financial.pdf",
  };

  const policyDistractor: VectorSearchResult = {
    id: "fd9a33ca-689f-4c06-812d-3006e447dd06",
    content:
      "[Section: Derecognition] Financial assets and financial liabilities are derecognised when contractual rights expire.",
    contentType: "NARRATIVE",
    headingContext: "Financial Assets and Liabilities > Derecognition",
    confidence: 98.0,
    distance: 0.25,
    pageNumber: 167,
    documentId: "doc-fin",
    documentName: "Financial.pdf",
  };

  let siblingCalls = 0;
  let keywordCalls = 0;

  // Multi-metric Q4: vector/keyword only returned liabEquityChunk + policyDistractor
  const multiResults = await hybridSearch(
    "What were the total assets, total liabilities and total taxpayers' equity?",
    5,
    { documentId: "doc-fin" },
    {
      vectorSearch: async () => [policyDistractor],
      keywordSearch: async () => {
        keywordCalls += 1;
        return [liabEquityChunk];
      },
      fetchSiblingTableChunks: async (seedIds) => {
        siblingCalls += 1;
        assert.deepEqual(seedIds, [liabEquityChunk.id]);
        return [assetsChunk];
      },
    }
  );

  assert.equal(siblingCalls, 1);
  assert.equal(keywordCalls, 1); // No extra per-metric keyword search needed once sibling covered total_assets!
  const topIds = multiResults.map((r) => r.id);
  assert.ok(topIds.includes(assetsChunk.id), "Expected Total assets sibling chunk in top 5");
  assert.ok(topIds.includes(liabEquityChunk.id), "Expected Liabilities/Equity chunk in top 5");
  // Both Page 144 financial table slices must outrank the generic Derecognition narrative
  assert.ok(
    topIds.indexOf(assetsChunk.id) < topIds.indexOf(policyDistractor.id) &&
      topIds.indexOf(liabEquityChunk.id) < topIds.indexOf(policyDistractor.id)
  );
  assert.equal(multiResults.find((r) => r.id === assetsChunk.id)?.expansionSource, "sibling_table");

  // Single-metric Q1: must NOT invoke sibling expansion
  siblingCalls = 0;
  const singleResults = await hybridSearch(
    "What were the total assets of the Departmental Group as at 31 March 2025?",
    5,
    { documentId: "doc-fin" },
    {
      vectorSearch: async () => [policyDistractor],
      keywordSearch: async () => [liabEquityChunk],
      fetchSiblingTableChunks: async () => {
        siblingCalls += 1;
        return [assetsChunk];
      },
    }
  );
  assert.equal(siblingCalls, 0);
  assert.equal(singleResults[0].id, liabEquityChunk.id);
});

test("hybridSearch falls back to per-metric keyword search if sibling expansion does not cover all metrics", async () => {
  const onlyEquity: KeywordSearchResult = {
    id: "eq-1",
    content: "[Financial Table | Page 146] - Total taxpayers' equity: 2025 Departmental Group=(163,470)",
    contentType: "FINANCIAL_TABLE",
    headingContext: "SoCTE",
    confidence: 95,
    rank: 0.8,
    pageNumber: 146,
    documentId: "doc-fin",
    documentName: "Financial.pdf",
  };

  const separateAssetsTable: KeywordSearchResult = {
    id: "ast-1",
    content: "[Financial Table | Page 144] - Total assets: 2025 Departmental Group=28,873",
    contentType: "FINANCIAL_TABLE",
    headingContext: "SoFP",
    confidence: 93,
    rank: 0.9,
    pageNumber: 144,
    documentId: "doc-fin",
    documentName: "Financial.pdf",
  };

  const results = await hybridSearch(
    "What were the total assets and total taxpayers' equity as at 31 March 2025?",
    5,
    { documentId: "doc-fin" },
    {
      vectorSearch: async () => [],
      keywordSearch: async (q) => {
        if (q === "total assets") return [separateAssetsTable];
        return [onlyEquity];
      },
      fetchSiblingTableChunks: async () => [],
    }
  );

  const ids = results.map((r) => r.id);
  assert.ok(ids.includes("eq-1"));
  assert.ok(ids.includes("ast-1"));
  assert.equal(results.find((r) => r.id === "ast-1")?.expansionSource, "metric_keyword");
});
