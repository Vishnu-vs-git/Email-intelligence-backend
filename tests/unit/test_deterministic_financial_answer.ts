import test from "node:test";
import assert from "node:assert/strict";
import { generateDeterministicFinancialAnswer } from "../../src/services/ai/deterministic-financial-answer.test-service.js";
import type { BuiltContext } from "../../src/services/ai/context-builder.service.js";
import { evaluateAndVerifyCalculations } from "../../src/services/ai/financial-calculator.service.js";
import { validateCitations } from "../../src/services/ai/answer-verification.service.js";

function makeSplitPage144Context(): BuiltContext {
  const s1Content = `Document: Financial.pdf | Page 144 (Rows 1..20)
Headers: Consolidated Statement of Financial Position (SoFP) as at 31 March 2025 In £m
Column Mapping: Col1: 31 March Core Department Departmental & Agencies | Col2: 2025 Department Departmental Group | Col3: 31 March Core Department Departmental & Agencies (2024) | Col4: 2024 Department Departmental Group
- Total non-current assets: 31 March Core Department Departmental & Agencies=19,100 | 2025 Department Departmental Group=19,252 | 31 March Core Department Departmental & Agencies (2024)=18,000 | 2024 Department Departmental Group=18,100
- Total current assets: 31 March Core Department Departmental & Agencies=9,500 | 2025 Department Departmental Group=9,621 | 31 March Core Department Departmental & Agencies (2024)=9,100 | 2024 Department Departmental Group=9,200
- Total assets: 31 March Core Department Departmental & Agencies=28,600 | 2025 Department Departmental Group=28,873 | 31 March Core Department Departmental & Agencies (2024)=27,100 | 2024 Department Departmental Group=27,300`;

  const s2Content = `Document: Financial.pdf | Page 144 (Rows 21..33)
Headers: Consolidated Statement of Financial Position (SoFP) as at 31 March 2025 In £m
Column Mapping: Col1: 31 March Core Department Departmental & Agencies | Col2: 2025 Department Departmental Group | Col3: 31 March Core Department Departmental & Agencies (2024) | Col4: 2024 Department Departmental Group
- Total current liabilities: 31 March Core Department Departmental & Agencies=(181,700) | 2025 Department Departmental Group=(181,784) | 31 March Core Department Departmental & Agencies (2024)=(170,000) | 2024 Department Departmental Group=(170,500)
- Total non-current liabilities: 31 March Core Department Departmental & Agencies=(10,500) | 2025 Department Departmental Group=(10,559) | 31 March Core Department Departmental & Agencies (2024)=(9,800) | 2024 Department Departmental Group=(9,900)
- Total assets less liabilities: 31 March Core Department Departmental & Agencies=(163,600) | 2025 Department Departmental Group=(163,470) | 31 March Core Department Departmental & Agencies (2024)=(152,700) | 2024 Department Departmental Group=(153,100)
- Total taxpayers' equity: 31 March Core Department Departmental & Agencies=(163,600) | 2025 Department Departmental Group=(163,470) | 31 March Core Department Departmental & Agencies (2024)=(152,700) | 2024 Department Departmental Group=(153,100)`;

  return {
    contextText: `
<source id="S1">
Document: Financial.pdf
Page: 144
Content Type: FINANCIAL_TABLE
Section/Reference: Consolidated Statement of Financial Position (SoFP)
Relevance Score: 100

Content:
${s1Content}
</source>

<source id="S2">
Document: Financial.pdf
Page: 144
Content Type: FINANCIAL_TABLE
Section/Reference: Consolidated Statement of Financial Position (SoFP)
Relevance Score: 100

Content:
${s2Content}
</source>
`,
    sources: [
      {
        sourceId: "S1",
        documentId: "f292a509-2189-4166-8320-660ba9e46a6d",
        documentName: "Financial.pdf",
        pageNumber: 144,
        relevanceScore: 100,
        contentType: "FINANCIAL_TABLE",
        headingContext: "Consolidated Statement of Financial Position (SoFP)",
        confidence: 95,
        snippet: s1Content.slice(0, 120),
      },
      {
        sourceId: "S2",
        documentId: "f292a509-2189-4166-8320-660ba9e46a6d",
        documentName: "Financial.pdf",
        pageNumber: 144,
        relevanceScore: 100,
        contentType: "FINANCIAL_TABLE",
        headingContext: "Consolidated Statement of Financial Position (SoFP)",
        confidence: 95,
        snippet: s2Content.slice(0, 120),
      },
    ],
    totalChunks: 2,
  };
}

test("Q1-Q4 deterministic financial answers match expected figures, parentheses, and verifications", async () => {
  const context = makeSplitPage144Context();
  const chunkMetadata = [
    {
      sourceId: "S1",
      chunkId: "8dbea0a0-3964-46f3-ac08-7ee36d701809",
      tableId: "p144_table_1",
      pageNumber: 144,
      documentId: "f292a509-2189-4166-8320-660ba9e46a6d",
    },
    {
      sourceId: "S2",
      chunkId: "e26fd554-64b8-4a7c-a242-43d61a032397",
      tableId: "p144_table_1",
      pageNumber: 144,
      documentId: "f292a509-2189-4166-8320-660ba9e46a6d",
    },
  ];

  // Q1
  const q1 = await generateDeterministicFinancialAnswer({
    question:
      "What were the total assets of the Departmental Group as at 31 March 2025?",
    context,
    chunkMetadata,
  });
  assert.equal(q1.supported, true);
  assert.equal(q1.isVerified, true);
  assert.equal(q1.isCitationValid, true);
  assert.equal(q1.directFigures[0]?.formattedValue, "£28,873m");
  assert.equal(q1.directFigures[0]?.chunkId, "8dbea0a0-3964-46f3-ac08-7ee36d701809");
  assert.equal(q1.directFigures[0]?.tableId, "p144_table_1");

  // Q2 (negative accounting value + parentheses)
  const q2 = await generateDeterministicFinancialAnswer({
    question:
      "What were the total current liabilities of the Departmental Group as at 31 March 2025?",
    context,
    chunkMetadata,
  });
  assert.equal(q2.supported, true);
  assert.equal(q2.isVerified, true);
  assert.equal(q2.directFigures[0]?.formattedValue, "£(181,784)m");
  assert.ok(q2.directFigures[0].decimal.coefficient < 0n);

  // Q3
  const q3 = await generateDeterministicFinancialAnswer({
    question:
      "What was the total taxpayers' equity of the Departmental Group as at 31 March 2025?",
    context,
    chunkMetadata,
  });
  assert.equal(q3.supported, true);
  assert.equal(q3.isVerified, true);
  assert.equal(q3.directFigures[0]?.formattedValue, "£(163,470)m");

  // Q4 (multi-metric + derived total liabilities with accounting parentheses)
  const q4 = await generateDeterministicFinancialAnswer({
    question:
      "What were the total assets, total liabilities and total taxpayers' equity of the Departmental Group as at 31 March 2025?",
    context,
    chunkMetadata,
  });
  assert.equal(q4.supported, true);
  assert.equal(q4.isVerified, true);
  assert.equal(q4.isCitationValid, true);
  assert.equal(q4.insufficientEvidence, false);
  assert.deepEqual(q4.citations, ["S1", "S2"]);
  assert.deepEqual(q4.pageReferences, [144]);
  assert.equal(q4.verifiedCalculations.length, 1);
  assert.equal(q4.derivedFigures[0]?.formattedValue, "£(192,343)m");
  assert.match(q4.answer, /£28,873m/);
  assert.match(q4.answer, /£\(192,343\)m/);
  assert.match(q4.answer, /£\(163,470\)m/);
  assert.deepEqual(q4.numericalGrounding.ungroundedFigures, []);
});

test("rejects currency mismatch and unit mismatch cleanly", async () => {
  const mismatchCurrencyCtx: BuiltContext = {
    contextText: `
<source id="S1">
Document: Test.pdf
Page: 10
Content Type: FINANCIAL_TABLE
Content:
Headers: Balance Sheet as at 31 March 2025
Column Mapping: Col1: 2025 Departmental Group
- Total current liabilities: 2025 Departmental Group=£(100)m
- Total non-current liabilities: 2025 Departmental Group=$(50)m
</source>
`,
    sources: [
      {
        sourceId: "S1",
        documentId: "doc-1",
        documentName: "Test.pdf",
        pageNumber: 10,
        relevanceScore: 100,
      },
    ],
    totalChunks: 1,
  };

  const currRes = await generateDeterministicFinancialAnswer({
    question: "What were total liabilities of the Departmental Group in 2025?",
    context: mismatchCurrencyCtx,
  });
  assert.equal(currRes.isVerified, false);
  assert.equal(currRes.insufficientEvidence, true);
  assert.ok(
    currRes.validationErrors.some((e) => /currency/i.test(e)),
    `Expected currency mismatch error, got ${JSON.stringify(currRes.validationErrors)}`
  );

  const mismatchUnitCtx: BuiltContext = {
    contextText: `
<source id="S1">
Document: Test.pdf
Page: 10
Content Type: FINANCIAL_TABLE
Content:
Headers: Balance Sheet as at 31 March 2025
Column Mapping: Col1: 2025 Departmental Group
- Total current liabilities: 2025 Departmental Group=£(100)m
- Total non-current liabilities: 2025 Departmental Group=£(5)bn
</source>
`,
    sources: mismatchCurrencyCtx.sources,
    totalChunks: 1,
  };

  const unitRes = await generateDeterministicFinancialAnswer({
    question: "What were total liabilities of the Departmental Group in 2025?",
    context: mismatchUnitCtx,
  });
  assert.equal(unitRes.isVerified, false);
  assert.equal(unitRes.insufficientEvidence, true);
  assert.ok(
    unitRes.validationErrors.some((e) => /unit/i.test(e)),
    `Expected unit mismatch error, got ${JSON.stringify(unitRes.validationErrors)}`
  );
});

test("rejects period mismatch and entity mismatch across operands", async () => {
  const periodMismatchCtx: BuiltContext = {
    contextText: `
<source id="S1">
Document: Test.pdf
Page: 10
Content Type: FINANCIAL_TABLE
Content:
Headers: Balance Sheet In £m
Column Mapping: Col1: 2025 Departmental Group | Col2: 2024 Departmental Group
- Total assets: 2025 Departmental Group=28,873
- Total taxpayers' equity: 2024 Departmental Group=(153,100)
</source>
`,
    sources: [
      {
        sourceId: "S1",
        documentId: "doc-1",
        documentName: "Test.pdf",
        pageNumber: 10,
        relevanceScore: 100,
      },
    ],
    totalChunks: 1,
  };

  const periodRes = await generateDeterministicFinancialAnswer({
    question:
      "What were total assets and total taxpayers' equity of the Departmental Group?",
    context: periodMismatchCtx,
  });
  assert.equal(periodRes.isVerified, false);
  assert.ok(
    periodRes.validationErrors.some((e) => /period/i.test(e)),
    `Expected period mismatch error, got ${JSON.stringify(periodRes.validationErrors)}`
  );

  const entityMismatchCtx: BuiltContext = {
    contextText: `
<source id="S1">
Document: Test.pdf
Page: 10
Content Type: FINANCIAL_TABLE
Content:
Headers: Balance Sheet In £m
Column Mapping: Col1: 2025 Departmental Group | Col2: 2025 Core Department & Agencies
- Total assets: 2025 Departmental Group=28,873
- Total taxpayers' equity: 2025 Core Department & Agencies=(163,600)
</source>
`,
    sources: periodMismatchCtx.sources,
    totalChunks: 1,
  };

  const entityRes = await generateDeterministicFinancialAnswer({
    question: "What were total assets and total taxpayers' equity in 2025?",
    context: entityMismatchCtx,
  });
  assert.equal(entityRes.isVerified, false);
  assert.ok(
    entityRes.validationErrors.some((e) => /entity/i.test(e)),
    `Expected entity mismatch error, got ${JSON.stringify(entityRes.validationErrors)}`
  );
});

test("rejects missing table rows, duplicate rows, and ambiguous column labels", async () => {
  const missingRowCtx: BuiltContext = {
    contextText: `
<source id="S1">
Document: Test.pdf
Page: 10
Content Type: FINANCIAL_TABLE
Content:
Headers: Balance Sheet In £m
Column Mapping: Col1: 2025 Departmental Group
- Total current liabilities: 2025 Departmental Group=(181,784)
- Total non-current liabilities: 2025 Departmental Group=[MISSING]
</source>
`,
    sources: [
      {
        sourceId: "S1",
        documentId: "doc-1",
        documentName: "Test.pdf",
        pageNumber: 10,
        relevanceScore: 100,
      },
    ],
    totalChunks: 1,
  };

  const missingRes = await generateDeterministicFinancialAnswer({
    question: "What were total liabilities of the Departmental Group in 2025?",
    context: missingRowCtx,
  });
  assert.equal(missingRes.isVerified, false);
  assert.equal(missingRes.insufficientEvidence, true);
  assert.ok(missingRes.validationErrors.some((e) => /missing/i.test(e)));

  const duplicateRowsCtx: BuiltContext = {
    contextText: `
<source id="S1">
Document: Test.pdf
Page: 10
Content Type: FINANCIAL_TABLE
Content:
Headers: Balance Sheet In £m
Column Mapping: Col1: 2025 Departmental Group
- Total assets: 2025 Departmental Group=28,873
- Total assets: 2025 Departmental Group=29,000
</source>
`,
    sources: missingRowCtx.sources,
    totalChunks: 1,
  };

  const dupRes = await generateDeterministicFinancialAnswer({
    question: "What were total assets of the Departmental Group in 2025?",
    context: duplicateRowsCtx,
  });
  assert.equal(dupRes.isVerified, false);
  assert.ok(dupRes.validationErrors.some((e) => /duplicate/i.test(e)));

  const ambiguousColCtx = makeSplitPage144Context();
  const ambigRes = await generateDeterministicFinancialAnswer({
    question: "What were total assets in 2025?",
    context: ambiguousColCtx,
  });
  assert.equal(ambigRes.isVerified, false);
  assert.ok(ambigRes.validationErrors.some((e) => /ambiguous column/i.test(e)));
});

test("verifies missing citations, invalid calculations, decimal precision, and unsupported questions", async () => {
  const emptyCtx: BuiltContext = { contextText: "", sources: [], totalChunks: 0 };
  const missingCitRes = await generateDeterministicFinancialAnswer({
    question: "What were total assets of the Departmental Group in 2025?",
    context: emptyCtx,
  });
  assert.equal(missingCitRes.isCitationValid, false);
  assert.equal(missingCitRes.isVerified, false);
  assert.equal(validateCitations(missingCitRes, makeSplitPage144Context()), false);

  const calcOutcome = evaluateAndVerifyCalculations(
    [
      {
        label: "Bad calculation",
        operation: "add",
        operands: [{ sourceId: "S99", rowLabel: "Nonexistent" }],
      },
    ],
    makeSplitPage144Context().contextText
  );
  assert.ok(calcOutcome.errors.length > 0);

  // BigInt ScaledDecimal precision check (no IEEE-754 0.1 + 0.2 drift)
  const decimalCtx: BuiltContext = {
    contextText: `
<source id="S1">
Document: Decimal.pdf
Page: 5
Content Type: FINANCIAL_TABLE
Content:
Headers: In £m
Column Mapping: Col1: 2025 Departmental Group
- Total current liabilities: 2025 Departmental Group=(0.1)
- Total non-current liabilities: 2025 Departmental Group=(0.2)
</source>
`,
    sources: [
      {
        sourceId: "S1",
        documentId: "doc-dec",
        documentName: "Decimal.pdf",
        pageNumber: 5,
        relevanceScore: 100,
      },
    ],
    totalChunks: 1,
  };

  const decRes = await generateDeterministicFinancialAnswer({
    question: "What were total liabilities of the Departmental Group in 2025?",
    context: decimalCtx,
  });
  assert.equal(decRes.isVerified, true);
  assert.equal(decRes.derivedFigures[0]?.formattedValue, "£(0.3)m");

  // Unsupported qualitative / out-of-scope question check
  const unsupportedRes = await generateDeterministicFinancialAnswer({
    question: "Why did staff costs increase and what is the accounting policy?",
    context: makeSplitPage144Context(),
  });
  assert.equal(unsupportedRes.supported, false);
  assert.equal(unsupportedRes.isVerified, false);
  assert.equal(unsupportedRes.insufficientEvidence, true);
});
