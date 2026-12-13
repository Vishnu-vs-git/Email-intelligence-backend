/**
 * Standalone deterministic financial answer-generation test service.
 *
 * Answers structured financial questions from retrieved table evidence and
 * deterministic BigInt ScaledDecimal arithmetic without calling an LLM.
 * Experiment only — does NOT modify or replace production Gemini RAG.
 */

import { performance } from "node:perf_hooks";
import type { GeneratedAnswer } from "./answer-generation.service.js";
import {
  analyzeNumericalGrounding,
  validateCitations,
  type NumericalGroundingBreakdown,
} from "./answer-verification.service.js";
import {
  buildContext,
  type BuiltContext,
  type ContextSource,
} from "./context-builder.service.js";
import {
  decimalsEqual,
  evaluateAndVerifyCalculations,
  formatAccountingDecimal,
  parseRetrievedSourceBlocks,
  type CalculationSpec,
  type CurrencyCode,
  type EvidenceCellRecord,
  type ParsedSourceBlock,
  type ScaledDecimal,
  type ScaleUnit,
  type StructuredTableRowInput,
  type VerifiedCalculation,
} from "./financial-calculator.service.js";
import {
  detectRequestedFinancialMetrics,
  type FinancialMetricSpec,
  type HybridSearchResult,
} from "../retrieval/hybrid-search.service.js";
import type { RerankedResult } from "../retrieval/reranking.service.js";

export interface SourceChunkProvenanceInput {
  sourceId?: string;
  chunkId: string;
  tableId?: string | null;
  pageNumber?: number;
  documentId?: string;
  documentName?: string;
}

export interface StructuredTableEvidenceInput {
  sourceId?: string;
  documentId?: string;
  documentName?: string;
  pageNumber: number;
  tableId?: string;
  tableKey?: string;
  columnLabels: string[];
  headerLines?: string[];
  rows: StructuredTableRowInput[];
}

export interface DocumentMetadataInput {
  documentId?: string;
  documentName?: string;
}

export interface DeterministicFinancialAnswerInput {
  question: string;
  context?: BuiltContext;
  chunks?: Array<HybridSearchResult | RerankedResult>;
  chunkMetadata?: SourceChunkProvenanceInput[];
  structuredTables?: StructuredTableEvidenceInput[];
  documentMetadata?: DocumentMetadataInput;
  maxContextChunks?: number;
}

export interface ExtractedFinancialFigureProvenance {
  metricId: string;
  metricLabel: string;
  formattedValue: string;
  rawValue: string;
  decimal: ScaledDecimal;
  isDerived: boolean;
  documentId: string | null;
  documentName: string | null;
  pageNumber: number | null;
  chunkId: string | null;
  sourceId: string;
  tableId: string | null;
  rowLabel: string;
  columnLabel: string;
  reportingPeriod: string | null;
  entity: string | null;
  currency: CurrencyCode;
  unit: ScaleUnit;
}

export interface DeterministicAnswerTimings {
  evidenceExtractionMs: number;
  calculationMs: number;
  verificationMs: number;
  totalServiceMs: number;
}

export interface DeterministicFinancialAnswerResult extends GeneratedAnswer {
  supported: boolean;
  question: string;
  directFigures: ExtractedFinancialFigureProvenance[];
  derivedFigures: ExtractedFinancialFigureProvenance[];
  verifiedCalculations: VerifiedCalculation[];
  citations: string[];
  pageReferences: number[];
  isVerified: boolean;
  isCitationValid: boolean;
  insufficientEvidence: boolean;
  numericalGrounding: NumericalGroundingBreakdown;
  validationErrors: string[];
  timings: DeterministicAnswerTimings;
}

interface MetricRowConfig {
  id: string;
  label: string;
  exactRowPatterns: RegExp[];
  fallbackRowPatterns: RegExp[];
  excludeRowPatterns?: RegExp[];
}

interface QueryConstraints {
  periodYear: string | null;
  periodFull: string | null;
  entity: "Departmental Group" | "Core Department & Agencies" | null;
  explicitCurrency: CurrencyCode;
  explicitUnit: ScaleUnit;
}

interface CandidateCellMatch {
  block: ParsedSourceBlock;
  cell: EvidenceCellRecord;
  sourceOrder: number;
  exactRowMatch: boolean;
  periodMatchScore: number;
  entityMatchScore: number;
  nonRestatedScore: number;
}

const SUPPORTED_METRIC_CONFIGS: Record<string, MetricRowConfig> = {
  total_assets: {
    id: "total_assets",
    label: "Total assets",
    exactRowPatterns: [/^total\s+assets$/i],
    fallbackRowPatterns: [/^total\s+assets\b(?!\s+less)/i],
    excludeRowPatterns: [/less\s+liabilities/i, /current\s+assets/i],
  },
  current_assets: {
    id: "current_assets",
    label: "Total current assets",
    exactRowPatterns: [
      /^total\s+current\s+assets$/i,
      /^current\s+assets$/i,
    ],
    fallbackRowPatterns: [/\btotal\s+current\s+assets\b/i],
    excludeRowPatterns: [/non[-\s]?current/i],
  },
  non_current_assets: {
    id: "non_current_assets",
    label: "Total non-current assets",
    exactRowPatterns: [
      /^total\s+non[-\s]?current\s+assets$/i,
      /^non[-\s]?current\s+assets$/i,
    ],
    fallbackRowPatterns: [/\bnon[-\s]?current\s+assets\b/i],
  },
  current_liabilities: {
    id: "current_liabilities",
    label: "Total current liabilities",
    exactRowPatterns: [/^total\s+current\s+liabilities$/i],
    fallbackRowPatterns: [
      /\btotal\s+current\s+liabilities\b/i,
      /^current\s+liabilities$/i,
    ],
    excludeRowPatterns: [/non[-\s]?current/i],
  },
  non_current_liabilities: {
    id: "non_current_liabilities",
    label: "Total non-current liabilities",
    exactRowPatterns: [/^total\s+non[-\s]?current\s+liabilities$/i],
    fallbackRowPatterns: [
      /\btotal\s+non[-\s]?current\s+liabilities\b/i,
      /^non[-\s]?current\s+liabilities$/i,
    ],
  },
  total_liabilities: {
    id: "total_liabilities",
    label: "Total liabilities",
    exactRowPatterns: [/^total\s+liabilities$/i],
    fallbackRowPatterns: [/^total\s+liabilities\b/i],
    excludeRowPatterns: [/less\s+liabilities/i, /current\s+liabilities/i],
  },
  taxpayers_equity: {
    id: "taxpayers_equity",
    label: "Total taxpayers' equity",
    exactRowPatterns: [
      /^total\s+taxpayers['’]?\s*equity$/i,
      /^taxpayers['’]?\s*equity$/i,
    ],
    fallbackRowPatterns: [/\btotal\s+taxpayers['’]?\s*equity\b/i],
  },
};

const UNSUPPORTED_QUERY_PATTERNS: Array<{ pattern: RegExp; reason: string }> = [
  {
    pattern: /^\s*(?:why|how\s+did|explain\s+why)\b/i,
    reason: "Causal or qualitative explanation questions are unsupported",
  },
  {
    pattern: /\b(?:accounting\s+policy|derecognition|judgements?|estimates?)\b/i,
    reason: "Narrative policy/judgement questions are unsupported",
  },
  {
    pattern:
      /\b(?:staff\s+costs|operating\s+costs|operating\s+income|net\s+expenditure|revenue|depreciation|amortisation|provisions?)\b/i,
    reason:
      "Requested financial line item is outside the supported balance-sheet metric set",
  },
];

function roundMs(value: number): number {
  return Math.round(value * 100) / 100;
}

function normalizeLabel(text: string): string {
  return text.toLowerCase().replace(/\s+/g, " ").trim();
}

function extractQueryConstraints(question: string): QueryConstraints {
  const fullDateMatch = question.match(
    /\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+20\d{2}\b/i
  );
  const yearMatch = question.match(/\b(20\d{2}(?:-\d{2})?)\b/);

  let entity: QueryConstraints["entity"] = null;
  if (
    /core\s+department/i.test(question) ||
    /department\s*&\s*agencies/i.test(question)
  ) {
    entity = "Core Department & Agencies";
  } else if (/departmental\s+group|\bgroup\b/i.test(question)) {
    entity = "Departmental Group";
  }

  let explicitCurrency: CurrencyCode = null;
  if (question.includes("£") || /\bgbp\b/i.test(question)) explicitCurrency = "£";
  else if (question.includes("$") || /\busd\b/i.test(question))
    explicitCurrency = "$";
  else if (question.includes("€") || /\beur\b/i.test(question))
    explicitCurrency = "€";

  let explicitUnit: ScaleUnit = null;
  if (/\bbn\b|billion/i.test(question)) explicitUnit = "bn";
  else if (/\b'000\b|\bthousands?\b/i.test(question)) explicitUnit = "'000";
  else if (/£m\b|\bmillion/i.test(question)) explicitUnit = "m";

  return {
    periodYear: yearMatch ? yearMatch[1] : null,
    periodFull: fullDateMatch ? fullDateMatch[0] : null,
    entity,
    explicitCurrency,
    explicitUnit,
  };
}

function toRerankedResults(
  chunks: Array<HybridSearchResult | RerankedResult>
): RerankedResult[] {
  return chunks.map((chunk) => {
    if ("relevanceScore" in chunk && typeof chunk.relevanceScore === "number") {
      return chunk;
    }
    return {
      ...chunk,
      relevanceScore: Math.min(100, Math.round(chunk.rrfScore * 10000)),
    };
  });
}

function convertStructuredTablesToContext(
  tables: StructuredTableEvidenceInput[],
  startingSourceNumber: number,
  fallbackMetadata?: DocumentMetadataInput
): {
  contextText: string;
  sources: ContextSource[];
  provenanceBySourceId: Map<string, SourceChunkProvenanceInput>;
} {
  const sources: ContextSource[] = [];
  const provenanceBySourceId = new Map<string, SourceChunkProvenanceInput>();
  const blocks: string[] = [];

  tables.forEach((table, idx) => {
    const sourceId = `S${startingSourceNumber + idx}`;
    const docId =
      table.documentId ?? fallbackMetadata?.documentId ?? "structured-doc";
    const docName =
      table.documentName ?? fallbackMetadata?.documentName ?? "Financial.pdf";
    const headerLine = (table.headerLines ?? []).join(" ").trim();
    const rowLines = table.rows.map((r) => {
      const cellsStr = table.columnLabels
        .map((lbl, cIdx) => {
          const cell = r.cells[String(cIdx + 1)];
          const val =
            cell?.is_missing || cell?.text === null || cell?.text === undefined
              ? "[MISSING]"
              : cell.is_dash
                ? "—"
                : cell.text;
          return `${lbl}=${val}`;
        })
        .join(" | ");
      return `- ${r.description}: ${cellsStr}`;
    });

    const content = [
      headerLine ? `Headers: ${headerLine}` : "",
      `Column Mapping: ${table.columnLabels
        .map((l, i) => `Col${i + 1}: ${l}`)
        .join(" | ")}`,
      ...rowLines,
    ]
      .filter(Boolean)
      .join("\n");

    sources.push({
      sourceId,
      documentId: docId,
      documentName: docName,
      pageNumber: table.pageNumber,
      relevanceScore: 100,
      contentType: "FINANCIAL_TABLE",
      headingContext: headerLine || table.tableKey || null,
      confidence: null,
      snippet: content.slice(0, 260).replace(/\s+/g, " ").trim(),
    });

    provenanceBySourceId.set(sourceId, {
      sourceId,
      chunkId: `structured_${table.tableId ?? table.tableKey ?? idx}`,
      tableId: table.tableId ?? table.tableKey ?? null,
      pageNumber: table.pageNumber,
      documentId: docId,
      documentName: docName,
    });

    blocks.push(`
<source id="${sourceId}">
Document: ${docName}
Page: ${table.pageNumber}
Content Type: FINANCIAL_TABLE${headerLine ? `\nSection/Reference: ${headerLine}` : ""}
Relevance Score: 100

Content:
${content}
</source>
`);
  });

  return {
    contextText: blocks.join("\n"),
    sources,
    provenanceBySourceId,
  };
}

function buildEffectiveContext(
  input: DeterministicFinancialAnswerInput
): {
  context: BuiltContext;
  provenanceBySourceId: Map<string, SourceChunkProvenanceInput>;
} {
  const provenanceBySourceId = new Map<string, SourceChunkProvenanceInput>();

  let baseContext: BuiltContext;
  if (input.context) {
    baseContext = {
      contextText: input.context.contextText,
      sources: [...input.context.sources],
      totalChunks: input.context.totalChunks,
    };
  } else if (input.chunks && input.chunks.length > 0) {
    const reranked = toRerankedResults(input.chunks);
    const maxChunks = input.maxContextChunks ?? 5;
    const ordered = reranked
      .slice()
      .sort((a, b) => b.relevanceScore - a.relevanceScore)
      .slice(0, maxChunks);
    baseContext = buildContext(reranked, maxChunks);

    ordered.forEach((chunk, idx) => {
      const sourceId = `S${idx + 1}`;
      provenanceBySourceId.set(sourceId, {
        sourceId,
        chunkId: chunk.id,
        tableId: "tableId" in chunk ? chunk.tableId ?? null : null,
        pageNumber: chunk.pageNumber,
        documentId: chunk.documentId,
        documentName: chunk.documentName,
      });
    });
  } else {
    baseContext = { contextText: "", sources: [], totalChunks: 0 };
  }

  for (const meta of input.chunkMetadata ?? []) {
    let targetSourceId = meta.sourceId;
    if (!targetSourceId) {
      const found = baseContext.sources.find(
        (s) =>
          (meta.pageNumber === undefined || s.pageNumber === meta.pageNumber) &&
          (meta.documentId === undefined || s.documentId === meta.documentId)
      );
      targetSourceId = found?.sourceId;
    }
    if (targetSourceId) {
      const prev = provenanceBySourceId.get(targetSourceId);
      provenanceBySourceId.set(targetSourceId, {
        sourceId: targetSourceId,
        chunkId: meta.chunkId || prev?.chunkId || "",
        tableId: meta.tableId ?? prev?.tableId ?? null,
        pageNumber: meta.pageNumber ?? prev?.pageNumber,
        documentId: meta.documentId ?? prev?.documentId,
        documentName: meta.documentName ?? prev?.documentName,
      });
    }
  }

  if (input.structuredTables && input.structuredTables.length > 0) {
    const structured = convertStructuredTablesToContext(
      input.structuredTables,
      baseContext.sources.length + 1,
      input.documentMetadata
    );
    baseContext = {
      contextText: [baseContext.contextText, structured.contextText]
        .filter((s) => s.trim().length > 0)
        .join("\n"),
      sources: [...baseContext.sources, ...structured.sources],
      totalChunks: baseContext.totalChunks + structured.sources.length,
    };
    for (const [k, v] of structured.provenanceBySourceId.entries()) {
      provenanceBySourceId.set(k, v);
    }
  }

  return { context: baseContext, provenanceBySourceId };
}

function rowMatchesConfig(
  rowLabel: string,
  config: MetricRowConfig
): "exact" | "fallback" | null {
  const normalized = normalizeLabel(rowLabel);
  if (
    config.excludeRowPatterns &&
    config.excludeRowPatterns.some((re) => re.test(normalized))
  ) {
    return null;
  }
  if (config.exactRowPatterns.some((re) => re.test(normalized))) {
    return "exact";
  }
  if (config.fallbackRowPatterns.some((re) => re.test(normalized))) {
    return "fallback";
  }
  return null;
}

function evaluateColumnMatch(
  cell: EvidenceCellRecord,
  constraints: QueryConstraints
): {
  periodMatchScore: number;
  entityMatchScore: number;
  nonRestatedScore: number;
  periodConflict: boolean;
  entityConflict: boolean;
} {
  let periodMatchScore = 0;
  let periodConflict = false;
  if (constraints.periodYear) {
    const colPeriod = cell.period ?? "";
    const hasYear =
      colPeriod.includes(constraints.periodYear) ||
      cell.columnLabel.includes(constraints.periodYear);
    const otherYearMatch = (colPeriod || cell.columnLabel).match(/\b20\d{2}\b/);
    if (hasYear) {
      periodMatchScore =
        constraints.periodFull &&
        colPeriod.toLowerCase().includes(constraints.periodFull.toLowerCase())
          ? 2
          : 1;
    } else if (otherYearMatch && otherYearMatch[0] !== constraints.periodYear) {
      periodConflict = true;
    }
  }

  let entityMatchScore = 0;
  let entityConflict = false;
  if (constraints.entity) {
    if (cell.entity === constraints.entity) {
      entityMatchScore = 2;
    } else if (
      normalizeLabel(cell.columnLabel).includes(normalizeLabel(constraints.entity))
    ) {
      entityMatchScore = 1;
    } else if (cell.entity && cell.entity !== constraints.entity) {
      entityConflict = true;
    }
  }

  const nonRestatedScore = /restated/i.test(cell.columnLabel) ? 0 : 1;

  return {
    periodMatchScore,
    entityMatchScore,
    nonRestatedScore,
    periodConflict,
    entityConflict,
  };
}

function findMetricCandidates(
  config: MetricRowConfig,
  blocks: ParsedSourceBlock[],
  constraints: QueryConstraints
): {
  selected: CandidateCellMatch | null;
  error: string | null;
} {
  const candidates: CandidateCellMatch[] = [];

  blocks.forEach((block, sourceOrder) => {
    for (const cell of block.tableCells) {
      const rowKind = rowMatchesConfig(cell.rowLabel, config);
      if (!rowKind) continue;

      const evalCol = evaluateColumnMatch(cell, constraints);
      if (evalCol.periodConflict || evalCol.entityConflict) {
        continue;
      }
      if (constraints.periodYear && evalCol.periodMatchScore === 0) {
        continue;
      }
      if (constraints.entity && evalCol.entityMatchScore === 0) {
        continue;
      }

      candidates.push({
        block,
        cell,
        sourceOrder,
        exactRowMatch: rowKind === "exact",
        periodMatchScore: evalCol.periodMatchScore,
        entityMatchScore: evalCol.entityMatchScore,
        nonRestatedScore: evalCol.nonRestatedScore,
      });
    }
  });

  if (candidates.length === 0) {
    return {
      selected: null,
      error: `Missing evidence: no verified table row found for "${config.label}" matching the requested entity and period.`,
    };
  }

  // Prefer exact row matches over fallback matches, and higher-ranked sources.
  const exactOnly = candidates.some((c) => c.exactRowMatch)
    ? candidates.filter((c) => c.exactRowMatch)
    : candidates;

  exactOnly.sort((a, b) => {
    if (a.sourceOrder !== b.sourceOrder) return a.sourceOrder - b.sourceOrder;
    if (a.periodMatchScore !== b.periodMatchScore)
      return b.periodMatchScore - a.periodMatchScore;
    if (a.entityMatchScore !== b.entityMatchScore)
      return b.entityMatchScore - a.entityMatchScore;
    return b.nonRestatedScore - a.nonRestatedScore;
  });

  const topSourceOrder = exactOnly[0].sourceOrder;
  const topBlockCandidates = exactOnly.filter(
    (c) => c.sourceOrder === topSourceOrder
  );

  // Check for duplicate or conflicting rows inside the same source block & column.
  const distinctRowLabels = new Set(
    topBlockCandidates.map((c) => normalizeLabel(c.cell.rowLabel))
  );
  if (distinctRowLabels.size > 1) {
    const hasExactSameLabelDuplicates =
      topBlockCandidates.length > distinctRowLabels.size;
    if (hasExactSameLabelDuplicates || topBlockCandidates.length > 1) {
      return {
        selected: null,
        error: `Ambiguous/duplicate rows found for "${config.label}" in ${exactOnly[0].block.sourceId}.`,
      };
    }
  }

  // Check for duplicate rows with identical normalized label and column inside same block.
  const sameRowSameColGroups = new Map<string, CandidateCellMatch[]>();
  for (const c of topBlockCandidates) {
    const key = `${normalizeLabel(c.cell.rowLabel)}||${normalizeLabel(c.cell.columnLabel)}`;
    const arr = sameRowSameColGroups.get(key) ?? [];
    arr.push(c);
    sameRowSameColGroups.set(key, arr);
  }
  for (const [, group] of sameRowSameColGroups) {
    if (group.length > 1) {
      return {
        selected: null,
        error: `Duplicate rows found for "${group[0].cell.rowLabel}" (${group[0].cell.columnLabel}) in ${group[0].block.sourceId}.`,
      };
    }
  }

  // Check if multiple columns in the top block satisfy constraints equally (ambiguous column labels).
  const topScore = exactOnly[0];
  const equallyScoredInTopBlock = topBlockCandidates.filter(
    (c) =>
      c.periodMatchScore === topScore.periodMatchScore &&
      c.entityMatchScore === topScore.entityMatchScore &&
      c.nonRestatedScore === topScore.nonRestatedScore
  );

  if (equallyScoredInTopBlock.length > 1) {
    return {
      selected: null,
      error: `Ambiguous column match (${equallyScoredInTopBlock.length} columns) for "${config.label}" in ${topScore.block.sourceId}: [${equallyScoredInTopBlock
        .map((c) => c.cell.columnLabel)
        .join("; ")}].`,
    };
  }

  const chosen = topScore;
  if (chosen.cell.isMissing || chosen.cell.isDash || !chosen.cell.parsed) {
    return {
      selected: null,
      error: `Missing or non-numeric cell value "${chosen.cell.rawValue}" for "${chosen.cell.rowLabel}" in ${chosen.block.sourceId}.`,
    };
  }

  if (
    constraints.explicitCurrency &&
    chosen.cell.currency &&
    constraints.explicitCurrency !== chosen.cell.currency
  ) {
    return {
      selected: null,
      error: `Currency mismatch for "${chosen.cell.rowLabel}": question requested "${constraints.explicitCurrency}", source has "${chosen.cell.currency}".`,
    };
  }

  if (
    constraints.explicitUnit &&
    chosen.cell.unit &&
    constraints.explicitUnit !== chosen.cell.unit
  ) {
    return {
      selected: null,
      error: `Unit mismatch for "${chosen.cell.rowLabel}": question requested "${constraints.explicitUnit}", source has "${chosen.cell.unit}".`,
    };
  }

  return { selected: chosen, error: null };
}

function buildProvenanceRecord(params: {
  metricId: string;
  metricLabel: string;
  cell: EvidenceCellRecord;
  block: ParsedSourceBlock;
  source?: ContextSource;
  chunkMeta?: SourceChunkProvenanceInput;
  fallbackMetadata?: DocumentMetadataInput;
  defaultCurrency?: CurrencyCode;
  defaultUnit?: ScaleUnit;
}): ExtractedFinancialFigureProvenance {
  const currency = params.cell.currency ?? params.defaultCurrency ?? null;
  const unit = params.cell.unit ?? params.defaultUnit ?? null;
  const decimal = params.cell.parsed!.decimal;

  return {
    metricId: params.metricId,
    metricLabel: params.metricLabel,
    formattedValue: formatAccountingDecimal(decimal, {
      currency,
      unit,
      useAccountingParens: true,
    }),
    rawValue: params.cell.rawValue,
    decimal,
    isDerived: false,
    documentId:
      params.chunkMeta?.documentId ??
      params.source?.documentId ??
      params.fallbackMetadata?.documentId ??
      null,
    documentName:
      params.chunkMeta?.documentName ??
      params.source?.documentName ??
      params.block.documentName ??
      params.fallbackMetadata?.documentName ??
      null,
    pageNumber:
      params.cell.pageNumber ??
      params.block.pageNumber ??
      params.source?.pageNumber ??
      params.chunkMeta?.pageNumber ??
      null,
    chunkId: params.chunkMeta?.chunkId ?? null,
    sourceId: params.block.sourceId,
    tableId:
      params.chunkMeta?.tableId ??
      (params.block.section ? params.block.section : null),
    rowLabel: params.cell.rowLabel,
    columnLabel: params.cell.columnLabel,
    reportingPeriod: params.cell.period,
    entity: params.cell.entity,
    currency,
    unit,
  };
}

function normalizePeriodKey(period: string | null): string | null {
  if (!period) return null;
  const year = period.match(/\b(?:19|20)\d{2}(?:-\d{2})?\b/);
  return year ? year[0] : period.toLowerCase().trim();
}

function checkCrossFigureCompatibility(
  figures: ExtractedFinancialFigureProvenance[]
): string[] {
  if (figures.length <= 1) return [];
  const errors: string[] = [];
  const baseline = figures[0];

  for (let i = 1; i < figures.length; i++) {
    const curr = figures[i];
    if (baseline.currency && curr.currency && baseline.currency !== curr.currency) {
      errors.push(
        `Currency mismatch between ${baseline.metricLabel} (${baseline.currency}) and ${curr.metricLabel} (${curr.currency}).`
      );
    }
    if (baseline.unit && curr.unit && baseline.unit !== curr.unit) {
      errors.push(
        `Unit mismatch between ${baseline.metricLabel} (${baseline.unit}) and ${curr.metricLabel} (${curr.unit}).`
      );
    }
    if (baseline.entity && curr.entity && baseline.entity !== curr.entity) {
      errors.push(
        `Entity mismatch between ${baseline.metricLabel} (${baseline.entity}) and ${curr.metricLabel} (${curr.entity}).`
      );
    }
    const baseP = normalizePeriodKey(baseline.reportingPeriod);
    const currP = normalizePeriodKey(curr.reportingPeriod);
    if (baseP && currP && baseP !== currP) {
      errors.push(
        `Period mismatch between ${baseline.metricLabel} (${baseline.reportingPeriod}) and ${curr.metricLabel} (${curr.reportingPeriod}).`
      );
    }
  }

  return errors;
}

function inferSharedCurrencyAndUnit(
  blocks: ParsedSourceBlock[],
  constraints: QueryConstraints
): { currency: CurrencyCode; unit: ScaleUnit } {
  let currency: CurrencyCode = constraints.explicitCurrency;
  let unit: ScaleUnit = constraints.explicitUnit;

  for (const b of blocks) {
    if (!currency && b.headerCurrency) currency = b.headerCurrency;
    if (!unit && b.headerUnit) unit = b.headerUnit;
  }

  return { currency, unit };
}

function checkQuestionSupport(
  question: string,
  metrics: FinancialMetricSpec[]
): { supported: boolean; reason: string | null } {
  for (const rule of UNSUPPORTED_QUERY_PATTERNS) {
    if (rule.pattern.test(question)) {
      return { supported: false, reason: rule.reason };
    }
  }

  const supportedMetrics = metrics.filter((m) =>
    Boolean(SUPPORTED_METRIC_CONFIGS[m.id])
  );
  if (supportedMetrics.length === 0) {
    return {
      supported: false,
      reason:
        "No supported structured financial metrics detected in the question (supported: total assets, current assets, non-current assets, total current liabilities, total non-current liabilities, total liabilities, total taxpayers' equity).",
    };
  }

  return { supported: true, reason: null };
}

function createInsufficientResult(params: {
  question: string;
  supported: boolean;
  answer: string;
  errors: string[];
  sources?: ContextSource[];
  timings: DeterministicAnswerTimings;
}): DeterministicFinancialAnswerResult {
  return {
    supported: params.supported,
    question: params.question,
    answer: params.answer,
    directFigures: [],
    derivedFigures: [],
    verifiedCalculations: [],
    calculations: [],
    calculationParseErrors: [],
    sources: params.sources ?? [],
    citations: [],
    pageReferences: [],
    isVerified: false,
    isCitationValid: false,
    insufficientEvidence: true,
    numericalGrounding: {
      directFigures: [],
      derivedFigures: [],
      ungroundedFigures: [],
    },
    validationErrors: params.errors,
    timings: params.timings,
  };
}

function formatDeterministicAnswerText(params: {
  orderedItems: ExtractedFinancialFigureProvenance[];
  derivedLiabilitiesDetail?: {
    current: ExtractedFinancialFigureProvenance;
    nonCurrent: ExtractedFinancialFigureProvenance;
    derived: ExtractedFinancialFigureProvenance;
  } | null;
  constraints: QueryConstraints;
}): string {
  const { orderedItems, derivedLiabilitiesDetail, constraints } = params;
  const first = orderedItems[0];
  const periodLabel =
    constraints.periodFull || first?.reportingPeriod || "the reported period";
  const entityLabel =
    constraints.entity || first?.entity || "the reporting entity";
  const prefixPeriod = /^\d{1,2}\s+/.test(periodLabel)
    ? `As at ${periodLabel}`
    : `For ${periodLabel}`;

  const citeSuffix = (fig: ExtractedFinancialFigureProvenance) =>
    fig.pageNumber !== null
      ? `[${fig.sourceId}] (Page ${fig.pageNumber})`
      : `[${fig.sourceId}]`;

  if (orderedItems.length === 1 && !derivedLiabilitiesDetail) {
    const item = orderedItems[0];
    return `${prefixPeriod}, ${entityLabel} reported ${item.metricLabel.toLowerCase()} of ${item.formattedValue} ${citeSuffix(item)}.`;
  }

  const lines = [
    `${prefixPeriod}, ${entityLabel} reported:`,
    "",
    ...orderedItems.map(
      (item) => `- ${item.metricLabel}: ${item.formattedValue} ${citeSuffix(item)}`
    ),
  ];

  if (derivedLiabilitiesDetail) {
    const { current, nonCurrent } = derivedLiabilitiesDetail;
    lines.push(
      "",
      `Total liabilities were calculated deterministically by adding ${current.metricLabel} (${current.formattedValue}) and ${nonCurrent.metricLabel} (${nonCurrent.formattedValue}) from ${citeSuffix(current)}.`
    );
  }

  return lines.join("\n");
}

export async function generateDeterministicFinancialAnswer(
  input: DeterministicFinancialAnswerInput
): Promise<DeterministicFinancialAnswerResult> {
  const serviceStart = performance.now();

  if (!input.question || !input.question.trim()) {
    throw new Error("Question cannot be empty");
  }

  const extractionStart = performance.now();
  const { context, provenanceBySourceId } = buildEffectiveContext(input);
  const requestedMetrics = detectRequestedFinancialMetrics(input.question);
  const supportCheck = checkQuestionSupport(input.question, requestedMetrics);

  if (!supportCheck.supported) {
    const extractionMs = roundMs(performance.now() - extractionStart);
    return createInsufficientResult({
      question: input.question,
      supported: false,
      answer: `Unsupported structured financial question: ${supportCheck.reason}`,
      errors: [supportCheck.reason ?? "Unsupported question"],
      sources: [],
      timings: {
        evidenceExtractionMs: extractionMs,
        calculationMs: 0,
        verificationMs: 0,
        totalServiceMs: roundMs(performance.now() - serviceStart),
      },
    });
  }

  if (!context.contextText.trim() || context.sources.length === 0) {
    const extractionMs = roundMs(performance.now() - extractionStart);
    return createInsufficientResult({
      question: input.question,
      supported: true,
      answer:
        "Insufficient evidence: no retrieved financial table sources were provided.",
      errors: ["No relevant evidence found in retrieved sources."],
      sources: [],
      timings: {
        evidenceExtractionMs: extractionMs,
        calculationMs: 0,
        verificationMs: 0,
        totalServiceMs: roundMs(performance.now() - serviceStart),
      },
    });
  }

  const constraints = extractQueryConstraints(input.question);
  const sourceBlocks = parseRetrievedSourceBlocks(context.contextText);
  const sourceMap = new Map(context.sources.map((s) => [s.sourceId, s]));
  const sharedDisplay = inferSharedCurrencyAndUnit(sourceBlocks, constraints);

  const directFigures: ExtractedFinancialFigureProvenance[] = [];
  const derivedFigures: ExtractedFinancialFigureProvenance[] = [];
  const orderedOutputFigures: ExtractedFinancialFigureProvenance[] = [];
  const calculationSpecs: CalculationSpec[] = [];
  const extractionErrors: string[] = [];

  let pendingTotalLiabilitiesDerivation: {
    currentProv: ExtractedFinancialFigureProvenance;
    nonCurrentProv: ExtractedFinancialFigureProvenance;
    specIndex: number;
  } | null = null;

  for (const metric of requestedMetrics) {
    const config = SUPPORTED_METRIC_CONFIGS[metric.id];
    if (!config) continue;

    if (metric.id === "total_liabilities") {
      // Check first whether an explicit Total liabilities row exists directly.
      const directMatch = findMetricCandidates(
        config,
        sourceBlocks,
        constraints
      );
      if (directMatch.selected) {
        const { block, cell } = directMatch.selected;
        const prov = buildProvenanceRecord({
          metricId: metric.id,
          metricLabel: config.label,
          cell,
          block,
          source: sourceMap.get(block.sourceId),
          chunkMeta: provenanceBySourceId.get(block.sourceId),
          fallbackMetadata: input.documentMetadata,
          defaultCurrency: sharedDisplay.currency,
          defaultUnit: sharedDisplay.unit,
        });
        directFigures.push(prov);
        orderedOutputFigures.push(prov);
        continue;
      }

      // Otherwise derive deterministically as Total current liabilities + Total non-current liabilities.
      const currMatch = findMetricCandidates(
        SUPPORTED_METRIC_CONFIGS.current_liabilities,
        sourceBlocks,
        constraints
      );
      if (!currMatch.selected) {
        extractionErrors.push(
          currMatch.error ??
            "Missing Total current liabilities required to derive Total liabilities."
        );
        continue;
      }

      const nonCurrMatch = findMetricCandidates(
        SUPPORTED_METRIC_CONFIGS.non_current_liabilities,
        sourceBlocks,
        constraints
      );
      if (!nonCurrMatch.selected) {
        extractionErrors.push(
          nonCurrMatch.error ??
            "Missing Total non-current liabilities required to derive Total liabilities."
        );
        continue;
      }

      const currentProv = buildProvenanceRecord({
        metricId: "current_liabilities",
        metricLabel: "Total current liabilities",
        cell: currMatch.selected.cell,
        block: currMatch.selected.block,
        source: sourceMap.get(currMatch.selected.block.sourceId),
        chunkMeta: provenanceBySourceId.get(currMatch.selected.block.sourceId),
        fallbackMetadata: input.documentMetadata,
        defaultCurrency: sharedDisplay.currency,
        defaultUnit: sharedDisplay.unit,
      });

      const nonCurrentProv = buildProvenanceRecord({
        metricId: "non_current_liabilities",
        metricLabel: "Total non-current liabilities",
        cell: nonCurrMatch.selected.cell,
        block: nonCurrMatch.selected.block,
        source: sourceMap.get(nonCurrMatch.selected.block.sourceId),
        chunkMeta: provenanceBySourceId.get(
          nonCurrMatch.selected.block.sourceId
        ),
        fallbackMetadata: input.documentMetadata,
        defaultCurrency: sharedDisplay.currency,
        defaultUnit: sharedDisplay.unit,
      });

      // Only preserve component operands cleanly when compatible.
      directFigures.push(currentProv, nonCurrentProv);

      const specIndex = calculationSpecs.length;
      calculationSpecs.push({
        label: "Total liabilities",
        operation: "add",
        operands: [
          {
            sourceId: currentProv.sourceId,
            rowLabel: currentProv.rowLabel,
            columnLabel: currentProv.columnLabel,
          },
          {
            sourceId: nonCurrentProv.sourceId,
            rowLabel: nonCurrentProv.rowLabel,
            columnLabel: nonCurrentProv.columnLabel,
          },
        ],
      });

      pendingTotalLiabilitiesDerivation = {
        currentProv,
        nonCurrentProv,
        specIndex,
      };
      // Placeholder slot replaced after deterministic calculation runs.
      orderedOutputFigures.push({
        ...currentProv,
        metricId: "total_liabilities",
        metricLabel: "Total liabilities",
        isDerived: true,
      });
      continue;
    }

    const found = findMetricCandidates(config, sourceBlocks, constraints);
    if (!found.selected) {
      extractionErrors.push(
        found.error ?? `Unable to extract verified value for "${config.label}".`
      );
      continue;
    }

    const prov = buildProvenanceRecord({
      metricId: metric.id,
      metricLabel: config.label,
      cell: found.selected.cell,
      block: found.selected.block,
      source: sourceMap.get(found.selected.block.sourceId),
      chunkMeta: provenanceBySourceId.get(found.selected.block.sourceId),
      fallbackMetadata: input.documentMetadata,
      defaultCurrency: sharedDisplay.currency,
      defaultUnit: sharedDisplay.unit,
    });

    directFigures.push(prov);
    orderedOutputFigures.push(prov);
  }

  const evidenceExtractionMs = roundMs(performance.now() - extractionStart);

  // Check cross-figure compatibility (entity, period, currency, unit).
  const compatibilityErrors = checkCrossFigureCompatibility(directFigures);
  extractionErrors.push(...compatibilityErrors);

  if (extractionErrors.length > 0) {
    return createInsufficientResult({
      question: input.question,
      supported: true,
      answer: `Insufficient or ambiguous financial evidence: ${extractionErrors.join(" ")}`,
      errors: extractionErrors,
      sources: [],
      timings: {
        evidenceExtractionMs,
        calculationMs: 0,
        verificationMs: 0,
        totalServiceMs: roundMs(performance.now() - serviceStart),
      },
    });
  }

  // Deterministic BigInt arithmetic via existing financial-calculator.service.ts
  const calcStart = performance.now();
  const calcOutcome = evaluateAndVerifyCalculations(
    calculationSpecs,
    context.contextText
  );
  const calculationMs = roundMs(performance.now() - calcStart);

  if (calcOutcome.errors.length > 0) {
    return createInsufficientResult({
      question: input.question,
      supported: true,
      answer: `Calculation verification failed: ${calcOutcome.errors.join(" ")}`,
      errors: calcOutcome.errors,
      sources: [],
      timings: {
        evidenceExtractionMs,
        calculationMs,
        verificationMs: 0,
        totalServiceMs: roundMs(performance.now() - serviceStart),
      },
    });
  }

  let derivedLiabilitiesDetail: {
    current: ExtractedFinancialFigureProvenance;
    nonCurrent: ExtractedFinancialFigureProvenance;
    derived: ExtractedFinancialFigureProvenance;
  } | null = null;

  if (pendingTotalLiabilitiesDerivation) {
    const verifiedCalc =
      calcOutcome.verified[pendingTotalLiabilitiesDerivation.specIndex];
    const { currentProv, nonCurrentProv } = pendingTotalLiabilitiesDerivation;

    const resultCurrency = verifiedCalc.currency ?? sharedDisplay.currency;
    const resultUnit = verifiedCalc.unit ?? sharedDisplay.unit;
    const formattedResult = formatAccountingDecimal(verifiedCalc.result, {
      currency: resultCurrency,
      unit: resultUnit,
      useAccountingParens: true,
    });

    const derivedProv: ExtractedFinancialFigureProvenance = {
      metricId: "total_liabilities",
      metricLabel: "Total liabilities",
      formattedValue: formattedResult,
      rawValue: verifiedCalc.formattedResult,
      decimal: verifiedCalc.result,
      isDerived: true,
      documentId: currentProv.documentId,
      documentName: currentProv.documentName,
      pageNumber: currentProv.pageNumber,
      chunkId: currentProv.chunkId,
      sourceId: currentProv.sourceId,
      tableId: currentProv.tableId,
      rowLabel: `${currentProv.rowLabel} + ${nonCurrentProv.rowLabel}`,
      columnLabel: currentProv.columnLabel,
      reportingPeriod: currentProv.reportingPeriod,
      entity: currentProv.entity,
      currency: resultCurrency,
      unit: resultUnit,
    };

    derivedFigures.push(derivedProv);
    const replaceIdx = orderedOutputFigures.findIndex(
      (f) => f.metricId === "total_liabilities" && f.isDerived
    );
    if (replaceIdx >= 0) {
      orderedOutputFigures[replaceIdx] = derivedProv;
    }

    derivedLiabilitiesDetail = {
      current: currentProv,
      nonCurrent: nonCurrentProv,
      derived: derivedProv,
    };
  }

  const answerText = formatDeterministicAnswerText({
    orderedItems: orderedOutputFigures,
    derivedLiabilitiesDetail,
    constraints,
  });

  // Collect deduplicated cited sources strictly from trusted context.sources
  const verificationStart = performance.now();
  const citedSourceIds = Array.from(
    new Set(
      [...directFigures, ...derivedFigures].map((fig) => fig.sourceId)
    )
  );
  const citedSources = citedSourceIds
    .map((id) => sourceMap.get(id))
    .filter((s): s is ContextSource => Boolean(s));
  const pageReferences = Array.from(
    new Set(
      [...directFigures, ...derivedFigures]
        .map((f) => f.pageNumber)
        .filter((p): p is number => typeof p === "number")
    )
  );

  const generatedPayload: GeneratedAnswer = {
    answer: answerText,
    sources: citedSources,
    calculations: calculationSpecs,
    calculationParseErrors: [],
  };

  const isCitationValid = validateCitations(generatedPayload, context);
  const numericalGrounding = analyzeNumericalGrounding(
    answerText,
    context.contextText,
    calcOutcome.verified
  );

  const verificationErrors: string[] = [];
  if (!isCitationValid) {
    verificationErrors.push(
      "Answer contains missing, invalid, or duplicate citations."
    );
  }
  if (numericalGrounding.ungroundedFigures.length > 0) {
    verificationErrors.push(
      `Numerical figures not directly matched in retrieved context: ${numericalGrounding.ungroundedFigures.join(", ")}`
    );
  }

  // Also ensure every derived figure strictly matches its verified calculation decimal
  for (let i = 0; i < derivedFigures.length; i++) {
    const df = derivedFigures[i];
    const vc = calcOutcome.verified[i];
    if (!vc || !decimalsEqual(df.decimal, vc.result)) {
      verificationErrors.push(
        `Derived figure mismatch for ${df.metricLabel}`
      );
    }
  }

  const verificationMs = roundMs(performance.now() - verificationStart);
  const totalServiceMs = roundMs(performance.now() - serviceStart);

  return {
    supported: true,
    question: input.question,
    answer: answerText,
    directFigures,
    derivedFigures,
    verifiedCalculations: calcOutcome.verified,
    calculations: calculationSpecs,
    calculationParseErrors: [],
    sources: citedSources,
    citations: citedSourceIds,
    pageReferences,
    isVerified: isCitationValid && verificationErrors.length === 0,
    isCitationValid,
    insufficientEvidence: false,
    numericalGrounding,
    validationErrors: verificationErrors,
    timings: {
      evidenceExtractionMs,
      calculationMs,
      verificationMs,
      totalServiceMs,
    },
  };
}
