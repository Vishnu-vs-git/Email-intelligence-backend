import assert from "node:assert/strict";
import test from "node:test";

import geminiProxy from "../../src/config/gemini.js";
import { buildContext } from "../../src/services/ai/context-builder.service.js";
import { extractCalculationSpecsFromAnswer } from "../../src/services/ai/answer-generation.service.js";
import {
  analyzeNumericalGrounding,
  findUngroundedFinancialNumbers,
  verifyAnswer,
} from "../../src/services/ai/answer-verification.service.js";
import {
  addDecimals,
  calculateFromTableRows,
  calculatePercentageOfTotal,
  evaluateAndVerifyCalculations,
  extractFinancialNumbers,
  formatAccountingDecimal,
  multiplyDecimals,
  parseDecimalString,
  subtractDecimals,
} from "../../src/services/ai/financial-calculator.service.js";
import { fallbackRerankChunks } from "../../src/services/retrieval/fallback-reranking.service.js";

const PAGE_144_CHUNK_1_CONTENT = `[Financial Table | Page 144 | Consolidated Statement of Financial Position (SoFP) > as at 31 March 2025]
Headers: 31 March 2025 31 March 2024 / In £m
Column Mapping: Col1: 31 March Core Department Departmental &Agencies | Col2: 2025 Department Departmental Group | Col3: 31 March Core Department Departmental & Agencies (Restated) | Col4: 2024 Departmental Department Group (Restated)
Financial columns: 4
Rows 1..20:
- Property, plant and equipment: 31 March Core Department Departmental &Agencies=9 | 2025 Department Departmental Group=38 | 31 March Core Department Departmental & Agencies (Restated)=10 | 2024 Departmental Department Group (Restated)=[MISSING]
- Net pension asset [Note: 10]: 31 March Core Department Departmental &Agencies=— | 2025 Department Departmental Group=351 | 31 March Core Department Departmental & Agencies (Restated)=— | 2024 Departmental Department Group (Restated)=[MISSING]
- Total assets: 31 March Core Department Departmental &Agencies=20,714 | 2025 Department Departmental Group=28,873 | 31 March Core Department Departmental & Agencies (Restated)=22,222 | 2024 Departmental Department Group (Restated)=30,169`;

const PAGE_144_CHUNK_2_CONTENT = `[Financial Table | Page 144 | Consolidated Statement of Financial Position (SoFP) > as at 31 March 2025]
Headers: 31 March 2025 31 March 2024 / In £m
Column Mapping: Col1: 31 March Core Department Departmental &Agencies | Col2: 2025 Department Departmental Group | Col3: 31 March Core Department Departmental & Agencies (Restated) | Col4: 2024 Departmental Department Group (Restated)
Financial columns: 4
Rows 21..33:
- Financial guarantees [Note: 16]: 31 March Core Department Departmental &Agencies=(13) | 2025 Department Departmental Group=(10) | 31 March Core Department Departmental & Agencies (Restated)=(19) | 2024 Departmental Department Group (Restated)=(19)
- Total current liabilities: 31 March Core Department Departmental &Agencies=(181,114) | 2025 Department Departmental Group=(181,784) | 31 March Core Department Departmental & Agencies (Restated)=(179,217) | 2024 Departmental Department Group (Restated)=(179,934)
- Total non-current liabilities: 31 March Core Department Departmental &Agencies=(9,808) | 2025 Department Departmental Group=(10,559) | 31 March Core Department Departmental & Agencies (Restated)=(10,205) | 2024 Departmental Department Group (Restated)=(10,906)
- Total assets less liabilities: 31 March Core Department Departmental &Agencies=(170,208) | 2025 Department Departmental Group=(163,470) | 31 March Core Department Departmental & Agencies (Restated)=(167,200) | 2024 Departmental Department Group (Restated)=(160,671)
- Total taxpayers' equity: 31 March Core Department Departmental &Agencies=(170,208) | 2025 Department Departmental Group=(163,470) | 31 March Core Department Departmental & Agencies (Restated)=(167,200) | 2024 Departmental Department Group (Restated)=(160,671)`;

function makePage144Context() {
  const chunks = fallbackRerankChunks([
    {
      id: "e26fd554-64b8-4a7c-a242-43d61a032397",
      content: PAGE_144_CHUNK_2_CONTENT,
      contentType: "FINANCIAL_TABLE",
      headingContext: "Consolidated Statement of Financial Position (SoFP) > as at 31 March 2025",
      confidence: 95.41,
      pageNumber: 144,
      documentId: "f292a509-2189-4166-8320-660ba9e46a6d",
      documentName: "Financial.pdf",
      rrfScore: 0.032,
    },
    {
      id: "8dbea0a0-3964-46f3-ac08-7ee36d701809",
      content: PAGE_144_CHUNK_1_CONTENT,
      contentType: "FINANCIAL_TABLE",
      headingContext: "Consolidated Statement of Financial Position (SoFP) > as at 31 March 2025",
      confidence: 93.07,
      pageNumber: 144,
      documentId: "f292a509-2189-4166-8320-660ba9e46a6d",
      documentName: "Financial.pdf",
      rrfScore: 0.031,
    },
  ]);
  return buildContext(chunks, 5);
}

test("deterministic scaled-decimal arithmetic avoids IEEE-754 float drift and formats accounting parens", () => {
  // 0.1 + 0.2 === 0.3 exact
  const sum = addDecimals(parseDecimalString("0.1"), parseDecimalString("0.2"));
  assert.equal(sum.coefficient, 3n);
  assert.equal(sum.scale, 1);
  assert.equal(formatAccountingDecimal(sum), "0.3");

  // Subtraction into negative
  const diff = subtractDecimals(
    parseDecimalString("100.25"),
    parseDecimalString("250.75")
  );
  assert.equal(
    formatAccountingDecimal(diff, { currency: "£", unit: "m" }),
    "£(150.5)m"
  );

  // Multiplication
  const prod = multiplyDecimals(
    parseDecimalString("12.34"),
    parseDecimalString("-2.5")
  );
  assert.equal(
    formatAccountingDecimal(prod, { currency: "$", unit: "bn" }),
    "$(30.85)bn"
  );

  // Percentage
  const pct = calculatePercentageOfTotal(
    parseDecimalString("10559"),
    parseDecimalString("192343"),
    2
  );
  assert.equal(formatAccountingDecimal(pct, { unit: "%" }), "5.49%");
});

test("extractFinancialNumbers preserves negative signs, accounting parens, currency, units, and decimals", () => {
  const tokens = extractFinancialNumbers(
    "Total assets: £28,873m, guarantees: £(10)m, adjustment: -£12.50bn, delta: 4.25%"
  );
  assert.equal(tokens.length, 4);
  assert.equal(tokens[0].isNegative, false);
  assert.equal(tokens[0].decimal.coefficient, 28873n);
  assert.equal(tokens[0].currency, "£");
  assert.equal(tokens[0].unit, "m");

  assert.equal(tokens[1].isNegative, true);
  assert.equal(tokens[1].hasAccountingParens, true);
  assert.equal(tokens[1].decimal.coefficient, -10n);

  assert.equal(tokens[2].isNegative, true);
  assert.equal(tokens[2].decimal.coefficient, -125n);
  assert.equal(tokens[2].decimal.scale, 1);
  assert.equal(tokens[2].unit, "bn");

  assert.equal(tokens[3].decimal.coefficient, 425n);
  assert.equal(tokens[3].decimal.scale, 2);
  assert.equal(tokens[3].unit, "%");
});

test("calculates Page 144 Combined liabilities deterministically: -181784 + -10559 = -192343 -> £(192,343)m", () => {
  const ctx = makePage144Context();
  const outcome = evaluateAndVerifyCalculations(
    [
      {
        label: "Combined liabilities",
        operation: "add",
        operands: [
          {
            sourceId: "S1",
            rowLabel: "Total current liabilities",
            columnLabel: "2025 Department Departmental Group",
          },
          {
            sourceId: "S1",
            rowLabel: "Total non-current liabilities",
            columnLabel: "2025 Department Departmental Group",
          },
        ],
      },
    ],
    ctx.contextText
  );

  assert.deepEqual(outcome.errors, []);
  assert.equal(outcome.verified.length, 1);
  const calc = outcome.verified[0];
  assert.equal(calc.isDerived, true);
  assert.equal(calc.result.coefficient, -192343n);
  assert.equal(calc.result.scale, 0);
  assert.equal(calc.formattedResult, "£(192,343)m");
  assert.deepEqual(calc.sourceIds, ["S1"]);
  assert.equal(calc.operands.length, 2);
  assert.equal(calc.operands[0].rawSourceValue, "(181,784)");
  assert.equal(calc.operands[1].rawSourceValue, "(10,559)");

  // Grounding accepts £(192,343)m as derived, while REJECTING £192,343m without parentheses!
  const goodGrounding = analyzeNumericalGrounding(
    "Total assets: £28,873m [S2]. Combined liabilities: £(192,343)m [S1].",
    ctx.contextText,
    outcome.verified
  );
  assert.deepEqual(goodGrounding.directFigures, ["£28,873"]);
  assert.deepEqual(goodGrounding.derivedFigures, ["£(192,343)m"]);
  assert.deepEqual(goodGrounding.ungroundedFigures, []);

  const badPositiveSign = findUngroundedFinancialNumbers(
    "Combined liabilities: £192,343m [S1].",
    ctx.contextText,
    outcome.verified
  );
  assert.deepEqual(badPositiveSign, ["£192,343"]);
});

test("rejects sign inversions, mismatched periods, mismatched entities, missing operands, and unit mismatches", () => {
  const ctx = makePage144Context();

  // Direct sign flip: source has (181,784) negative, answer writes positive £181,784m -> REJECTED
  assert.deepEqual(
    findUngroundedFinancialNumbers(
      "Total current liabilities were £181,784m.",
      ctx.contextText
    ),
    ["£181,784"]
  );

  // Direct unit mismatch: source has In £m, answer writes £28,873bn -> REJECTED
  assert.deepEqual(
    findUngroundedFinancialNumbers(
      "Total assets were £28,873bn.",
      ctx.contextText
    ),
    ["£28,873"]
  );

  // Mismatched reporting periods (2025 vs 2024) -> REJECTED
  const periodMismatch = evaluateAndVerifyCalculations(
    [
      {
        label: "Bad cross-year sum",
        operation: "add",
        operands: [
          {
            sourceId: "S1",
            rowLabel: "Total current liabilities",
            columnLabel: "2025 Department Departmental Group",
          },
          {
            sourceId: "S1",
            rowLabel: "Total non-current liabilities",
            columnLabel: "2024 Departmental Department Group (Restated)",
          },
        ],
      },
    ],
    ctx.contextText
  );
  assert.equal(periodMismatch.verified.length, 0);
  assert.match(periodMismatch.errors[0], /Mismatched reporting periods/);

  // Mismatched entities (Core Department & Agencies vs Departmental Group) -> REJECTED
  const entityMismatch = evaluateAndVerifyCalculations(
    [
      {
        label: "Bad cross-entity sum",
        operation: "add",
        operands: [
          {
            sourceId: "S1",
            rowLabel: "Total current liabilities",
            columnLabel: "31 March Core Department Departmental &Agencies",
          },
          {
            sourceId: "S1",
            rowLabel: "Total non-current liabilities",
            columnLabel: "2025 Department Departmental Group",
          },
        ],
      },
    ],
    ctx.contextText
  );
  assert.equal(entityMismatch.verified.length, 0);
  assert.match(entityMismatch.errors[0], /Mismatched operand entities/);

  // Missing / dash operand ([MISSING] or —) -> REJECTED
  const missingOperand = evaluateAndVerifyCalculations(
    [
      {
        label: "Missing cell sum",
        operation: "add",
        operands: [
          {
            sourceId: "S2",
            rowLabel: "Property, plant and equipment",
            columnLabel: "2024 Departmental Department Group (Restated)",
          },
          {
            sourceId: "S2",
            rowLabel: "Total assets",
            columnLabel: "2024 Departmental Department Group (Restated)",
          },
        ],
      },
    ],
    ctx.contextText
  );
  assert.equal(missingOperand.verified.length, 0);
  assert.match(missingOperand.errors[0], /missing or non-numeric value/);

  // Reject LLM spoofed expectedValue when operand doesn't match source
  const spoofedSpec = evaluateAndVerifyCalculations(
    [
      {
        label: "Spoofed operand",
        operation: "add",
        operands: [
          {
            sourceId: "S1",
            rowLabel: "Total current liabilities",
            columnLabel: "2025 Department Departmental Group",
            expectedValue: "999,999",
          },
          {
            sourceId: "S1",
            rowLabel: "Total non-current liabilities",
            columnLabel: "2025 Department Departmental Group",
          },
        ],
      },
    ],
    ctx.contextText
  );
  assert.equal(spoofedSpec.verified.length, 0);
  assert.match(spoofedSpec.errors[0], /Operand value mismatch/);
});

test("calculateFromTableRows supports direct subtraction on ExtractedTableRow structures", () => {
  const res = calculateFromTableRows({
    label: "Net assets check",
    operation: "add",
    headerLines: ["In £m"],
    columnLabels: ["2025 Departmental Group", "2024 Departmental Group"],
    rows: [
      {
        rowNumber: 1,
        description: "Total assets",
        cells: {
          "1": { text: "28,873" },
          "2": { text: "30,169" },
        },
      },
      {
        rowNumber: 2,
        description: "Total current liabilities",
        cells: {
          "1": { text: "(181,784)" },
          "2": { text: "(179,934)" },
        },
      },
      {
        rowNumber: 3,
        description: "Total non-current liabilities",
        cells: {
          "1": { text: "(10,559)" },
          "2": { text: "(10,906)" },
        },
      },
    ],
    operandSpecs: [
      { rowDescription: "Total assets", columnIndex: 1 },
      { rowDescription: "Total current liabilities", columnIndex: 1 },
      { rowDescription: "Total non-current liabilities", columnIndex: 1 },
    ],
  });

  // 28873 + (-181784) + (-10559) = -163470 -> £(163,470)m
  assert.equal(res.result.coefficient, -163470n);
  assert.equal(res.formattedResult, "£(163,470)m");
});

test("verifyAnswer distinguishes verified derived values from unverified calculations and preserves citations", async () => {
  const ctx = makePage144Context();
  process.env.GEMINI_API_KEY ||= "mock-unit-test-key";
  const geminiModels = geminiProxy.models as unknown as {
    generateContent: (...args: unknown[]) => Promise<{ text: string }>;
  };
  const origGenerateContent = geminiModels.generateContent;
  geminiModels.generateContent = async () => ({
    text: JSON.stringify({
      isSupported: true,
      explanation: "Supported by sources and deterministic calculation.",
    }),
  });

  try {
    // Case 1: Answer includes <calculations> spec -> deterministic calculator proves £(192,343)m
    const rawWithSpec = `Total assets: £28,873m [S2]
Total current liabilities: £(181,784)m [S1]
Total non-current liabilities: £(10,559)m [S1]
Combined liabilities: £(192,343)m [S1]
Total taxpayers' equity: £(163,470)m [S1]

<calculations>
[
  {
    "label": "Combined liabilities",
    "operation": "add",
    "operands": [
      { "sourceId": "S1", "rowLabel": "Total current liabilities", "columnLabel": "2025 Department Departmental Group" },
      { "sourceId": "S1", "rowLabel": "Total non-current liabilities", "columnLabel": "2025 Department Departmental Group" }
    ]
  }
]
</calculations>`;

    const parsed = extractCalculationSpecsFromAnswer(rawWithSpec);
    assert.equal(parsed.parseErrors.length, 0);
    assert.equal(parsed.calculations.length, 1);

    const verifiedRes = await verifyAnswer(
      "What were total assets, total liabilities and total taxpayers' equity?",
      {
        answer: parsed.cleanAnswer,
        sources: ctx.sources,
        calculations: parsed.calculations,
        calculationParseErrors: parsed.parseErrors,
      },
      ctx,
      { provider: "gemini" }
    );

    assert.equal(verifiedRes.isVerified, true);
    assert.equal(verifiedRes.isCitationValid, true);
    assert.deepEqual(verifiedRes.verificationErrors, []);
    assert.equal(verifiedRes.verifiedCalculations.length, 1);
    assert.equal(verifiedRes.verifiedCalculations[0].formattedResult, "£(192,343)m");
    assert.deepEqual(verifiedRes.numericalGrounding.derivedFigures, ["£(192,343)m"]);
    assert.deepEqual(verifiedRes.numericalGrounding.ungroundedFigures, []);

    // Case 2: LLM omits <calculations> (unverified claim of £(192,343)m) -> MUST FAIL
    const unverifiedRes = await verifyAnswer(
      "What were total liabilities?",
      {
        answer: "Combined liabilities: £(192,343)m [S1].",
        sources: ctx.sources,
      },
      ctx,
      { provider: "gemini" }
    );
    assert.equal(unverifiedRes.isVerified, false);
    assert.equal(unverifiedRes.isCitationValid, true);
    assert.deepEqual(unverifiedRes.numericalGrounding.ungroundedFigures, ["£(192,343)m"]);

    // Case 3: Broken citations fail independently even if numbers are verified
    const badCitationRes = await verifyAnswer(
      "What were total assets?",
      {
        answer: "Total assets: £28,873m [S9].",
        sources: [{ ...ctx.sources[0], sourceId: "S9" }],
      },
      ctx
    );
    assert.equal(badCitationRes.isCitationValid, false);
    assert.equal(badCitationRes.isVerified, false);
  } finally {
    geminiModels.generateContent = origGenerateContent;
  }
});

test("extractFinancialNumbers and analyzeNumericalGrounding support table =0 while rejecting [EMPTY], [MISSING], and currency mismatches", () => {
  // Explicit =0 table assignment is recognized without matching arbitrary prose integers
  const zeroTokens = extractFinancialNumbers("Contingency cash reserve: 2025 Approved=0 | 2024 Prior=£12,000");
  assert.equal(zeroTokens.length, 2);
  assert.equal(zeroTokens[0].decimal.coefficient, 0n);
  assert.equal(zeroTokens[1].decimal.coefficient, 12000n);
  assert.deepEqual(extractFinancialNumbers("Section 0 Page 2025 Option 0"), []);

  const gbpZeroCtx = buildContext(
    fallbackRerankChunks([
      {
        id: "z1",
        content: `[Financial Table | Page 2 | Grant Budget (In £)]
Headers: Item | 2025 Approved (£)
Column Mapping: Col1: 2025 Approved
Financial columns: 1
Rows 1..4:
- Contingency cash reserve: 2025 Approved=0
- Deferred audit credit: 2025 Approved=[EMPTY]
- Unverified accrual: 2025 Approved=[MISSING]
- Intercompany offset: 2025 Approved=—`,
        contentType: "FINANCIAL_TABLE",
        tableId: "p2_z",
        tableType: "financial",
        pageNumber: 2,
        documentId: "doc-z",
        documentName: "budget.pdf",
        rrfScore: 0.05,
      },
    ]),
    5
  );

  const gbpZeroGrounding = analyzeNumericalGrounding(
    "Contingency cash reserve was £0 [S1].",
    gbpZeroCtx.contextText
  );
  assert.deepEqual(gbpZeroGrounding.directFigures, ["£0"]);
  assert.deepEqual(gbpZeroGrounding.ungroundedFigures, []);

  // Currency mismatch: source table in $ must reject £0
  const usdZeroCtx = buildContext(
    fallbackRerankChunks([
      {
        id: "z2",
        content: `[Financial Table | Page 2 | US Grant Budget (In $)]
Headers: Item | 2025 ($)
Column Mapping: Col1: 2025
Financial columns: 1
Rows 1..1:
- Contingency cash reserve: 2025=0`,
        contentType: "FINANCIAL_TABLE",
        tableId: "p2_usd",
        tableType: "financial",
        pageNumber: 2,
        documentId: "doc-usd",
        documentName: "us-budget.pdf",
        rrfScore: 0.05,
      },
    ]),
    5
  );
  const currencyMismatch = analyzeNumericalGrounding(
    "Contingency cash reserve was £0 [S1].",
    usdZeroCtx.contextText
  );
  assert.deepEqual(currencyMismatch.ungroundedFigures, ["£0"]);

  // [EMPTY], [MISSING], and dash cells only -> £0 MUST remain ungrounded
  const emptyOnlyCtx = buildContext(
    fallbackRerankChunks([
      {
        id: "z3",
        content: `[Financial Table | Page 2 | Sparse Table (In £)]
Headers: Item | 2025 (£)
Column Mapping: Col1: 2025
Financial columns: 1
Rows 1..3:
- Deferred audit credit: 2025=[EMPTY]
- Unverified accrual: 2025=[MISSING]
- Intercompany offset: 2025=—`,
        contentType: "FINANCIAL_TABLE",
        tableId: "p2_empty",
        tableType: "financial",
        pageNumber: 2,
        documentId: "doc-empty",
        documentName: "sparse.pdf",
        rrfScore: 0.05,
      },
    ]),
    5
  );
  const falseZero = analyzeNumericalGrounding(
    "Deferred audit credit was £0 [S1].",
    emptyOnlyCtx.contextText
  );
  assert.deepEqual(falseZero.ungroundedFigures, ["£0"]);
});
