/**
 * Deterministic scaled-decimal financial calculator and evidence-bound
 * calculation verifier. Uses BigInt fixed-point arithmetic (never IEEE-754
 * floats) and validates every operand against retrieved evidence.
 */

export type ArithmeticOperation =
  | "add"
  | "subtract"
  | "multiply"
  | "percentage"
  | "percentage_change";

export interface ScaledDecimal {
  coefficient: bigint;
  scale: number;
}

export type CurrencyCode = "£" | "$" | "€" | null;
export type ScaleUnit = "m" | "bn" | "k" | "'000" | "%" | null;

export interface ParsedFinancialNumber {
  rawToken: string;
  reportToken: string;
  decimal: ScaledDecimal;
  isNegative: boolean;
  hasAccountingParens: boolean;
  currency: CurrencyCode;
  unit: ScaleUnit;
  startIndex: number;
  endIndex: number;
}

export interface EvidenceCellRecord {
  sourceId: string;
  pageNumber?: number;
  rowLabel: string;
  columnLabel: string;
  rawValue: string;
  parsed: ParsedFinancialNumber | null;
  isEmpty: boolean;
  isMissing: boolean;
  isDash: boolean;
  period: string | null;
  entity: string | null;
  currency: CurrencyCode;
  unit: ScaleUnit;
}

export interface ParsedSourceBlock {
  sourceId: string;
  documentName?: string;
  pageNumber?: number;
  contentType?: string;
  section?: string;
  headerCurrency: CurrencyCode;
  headerUnit: ScaleUnit;
  rawContent: string;
  tableCells: EvidenceCellRecord[];
  directNumbers: ParsedFinancialNumber[];
}

export interface CalculationOperandSpec {
  sourceId: string;
  rowLabel: string;
  columnLabel?: string;
  period?: string;
  entity?: string;
  currency?: string;
  unit?: string;
  expectedValue?: string;
}

export interface CalculationSpec {
  label: string;
  operation: ArithmeticOperation;
  operands: CalculationOperandSpec[];
  precision?: number;
}

export interface VerifiedOperandRecord {
  sourceId: string;
  rowLabel: string;
  columnLabel: string;
  rawSourceValue: string;
  decimal: ScaledDecimal;
  period: string | null;
  entity: string | null;
  currency: CurrencyCode;
  unit: ScaleUnit;
}

export interface VerifiedCalculation {
  label: string;
  operation: ArithmeticOperation;
  operands: VerifiedOperandRecord[];
  sourceIds: string[];
  result: ScaledDecimal;
  formattedResult: string;
  currency: CurrencyCode;
  unit: ScaleUnit;
  period: string | null;
  entity: string | null;
  isDerived: true;
}

export interface CalculationEvaluationOutcome {
  verified: VerifiedCalculation[];
  errors: string[];
}

function pow10(exp: number): bigint {
  return 10n ** BigInt(exp);
}

export function normalizeDecimal(dec: ScaledDecimal): ScaledDecimal {
  let { coefficient, scale } = dec;
  if (coefficient === 0n) {
    return { coefficient: 0n, scale: 0 };
  }
  while (scale > 0 && coefficient % 10n === 0n) {
    coefficient /= 10n;
    scale -= 1;
  }
  return { coefficient, scale };
}

export function decimalsEqual(a: ScaledDecimal, b: ScaledDecimal): boolean {
  const na = normalizeDecimal(a);
  const nb = normalizeDecimal(b);
  return na.coefficient === nb.coefficient && na.scale === nb.scale;
}

export function parseDecimalString(input: string): ScaledDecimal {
  const cleaned = input.trim().replace(/,/g, "");
  const match = cleaned.match(/^([+-])?(\d+)(?:\.(\d+))?$/);
  if (!match) {
    throw new Error(`Invalid decimal string: "${input}"`);
  }
  const sign = match[1] === "-" ? -1n : 1n;
  const intPart = match[2];
  const fracPart = match[3] ?? "";
  const scale = fracPart.length;
  const digits = BigInt(`${intPart}${fracPart}`);
  return normalizeDecimal({ coefficient: digits * sign, scale });
}

export function addDecimals(a: ScaledDecimal, b: ScaledDecimal): ScaledDecimal {
  const maxScale = Math.max(a.scale, b.scale);
  const scaledA = a.coefficient * pow10(maxScale - a.scale);
  const scaledB = b.coefficient * pow10(maxScale - b.scale);
  return normalizeDecimal({
    coefficient: scaledA + scaledB,
    scale: maxScale,
  });
}

export function subtractDecimals(
  a: ScaledDecimal,
  b: ScaledDecimal
): ScaledDecimal {
  return addDecimals(a, { coefficient: -b.coefficient, scale: b.scale });
}

export function multiplyDecimals(
  a: ScaledDecimal,
  b: ScaledDecimal
): ScaledDecimal {
  return normalizeDecimal({
    coefficient: a.coefficient * b.coefficient,
    scale: a.scale + b.scale,
  });
}

export function divideAndRoundDecimal(
  numerator: ScaledDecimal,
  denominator: ScaledDecimal,
  targetScale: number = 2
): ScaledDecimal {
  if (denominator.coefficient === 0n) {
    throw new Error("Division by zero in financial calculation");
  }
  if (!Number.isInteger(targetScale) || targetScale < 0 || targetScale > 10) {
    throw new Error(`Invalid targetScale: ${targetScale}`);
  }

  const absNum =
    numerator.coefficient < 0n ? -numerator.coefficient : numerator.coefficient;
  const absDen =
    denominator.coefficient < 0n
      ? -denominator.coefficient
      : denominator.coefficient;
  const resultNegative =
    (numerator.coefficient < 0n) !== (denominator.coefficient < 0n);

  // Value = (absNum / absDen) * 10^(denominator.scale - numerator.scale)
  // Scale to targetScale -> multiply numerator by 10^(targetScale + denominator.scale - numerator.scale)
  const shift = targetScale + denominator.scale - numerator.scale;
  const scaledNum = shift >= 0 ? absNum * pow10(shift) : absNum;
  const scaledDen = shift >= 0 ? absDen : absDen * pow10(-shift);

  const quotient = scaledNum / scaledDen;
  const remainder = scaledNum % scaledDen;
  // Half-up rounding
  const roundedAbs =
    remainder * 2n >= scaledDen ? quotient + 1n : quotient;

  const signedCoeff =
    roundedAbs === 0n ? 0n : resultNegative ? -roundedAbs : roundedAbs;
  return normalizeDecimal({ coefficient: signedCoeff, scale: targetScale });
}

export function calculatePercentageOfTotal(
  part: ScaledDecimal,
  whole: ScaledDecimal,
  targetScale: number = 2
): ScaledDecimal {
  const scaledPart: ScaledDecimal = {
    coefficient: part.coefficient * 100n,
    scale: part.scale,
  };
  return divideAndRoundDecimal(scaledPart, whole, targetScale);
}

export function calculatePercentageChange(
  previous: ScaledDecimal,
  current: ScaledDecimal,
  targetScale: number = 2
): ScaledDecimal {
  const diff = subtractDecimals(current, previous);
  return calculatePercentageOfTotal(diff, previous, targetScale);
}

export function formatAccountingDecimal(
  dec: ScaledDecimal,
  options: {
    currency?: CurrencyCode;
    unit?: ScaleUnit;
    minFractionDigits?: number;
    useAccountingParens?: boolean;
  } = {}
): string {
  const normalized = normalizeDecimal(dec);
  const minFrac = options.minFractionDigits ?? 0;
  const displayScale = Math.max(normalized.scale, minFrac);
  const coeff =
    displayScale > normalized.scale
      ? normalized.coefficient * pow10(displayScale - normalized.scale)
      : normalized.coefficient;

  const isNegative = coeff < 0n;
  const absCoeff = isNegative ? -coeff : coeff;
  const rawDigits = absCoeff.toString().padStart(displayScale + 1, "0");

  const splitIdx = rawDigits.length - displayScale;
  const intDigits = rawDigits.slice(0, splitIdx);
  const fracDigits = displayScale > 0 ? rawDigits.slice(splitIdx) : "";

  const groupedInt = intDigits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  const unsignedNum = fracDigits ? `${groupedInt}.${fracDigits}` : groupedInt;

  const curr = options.currency ?? "";
  const unit = options.unit ?? "";
  const useParens = options.useAccountingParens ?? true;

  if (isNegative) {
    if (useParens) {
      return `${curr}(${unsignedNum})${unit}`;
    }
    return `-${curr}${unsignedNum}${unit}`;
  }
  return `${curr}${unsignedNum}${unit}`;
}

function normalizeCurrency(raw?: string | null): CurrencyCode {
  if (!raw) return null;
  const t = raw.trim();
  if (t.includes("£") || /^gbp$/i.test(t)) return "£";
  if (t.includes("$") || /^usd$/i.test(t)) return "$";
  if (t.includes("€") || /^eur$/i.test(t)) return "€";
  return null;
}

function normalizeUnit(raw?: string | null): ScaleUnit {
  if (!raw) return null;
  const t = raw.trim().toLowerCase();
  if (t === "m" || t === "£m" || t === "million") return "m";
  if (t === "bn" || t === "£bn" || t === "billion") return "bn";
  if (t === "k") return "k";
  if (t === "'000" || t === "’000" || t === "000") return "'000";
  if (t === "%") return "%";
  return null;
}

function detectHeaderCurrencyAndUnit(text: string): {
  currency: CurrencyCode;
  unit: ScaleUnit;
} {
  const headerMatch = text.match(
    /(?:In\s+([£$€])(?:(m|bn|k|'000|’000)\b|(?=$|\s|[\)\r\n|/,]))|In\s+(m|bn|k|'000|’000)\b)/i
  );
  if (headerMatch) {
    return {
      currency: normalizeCurrency(headerMatch[1] ?? null),
      unit: normalizeUnit(headerMatch[2] ?? headerMatch[3] ?? null),
    };
  }
  return { currency: null, unit: null };
}

/**
 * Masks structural tags / dates / note references with equal-length spaces so
 * character offsets stay aligned while avoiding false financial number hits.
 */
function maskNonFinancialSpans(text: string): string {
  const patterns = [
    /\[S\d+\]/g,
    /\[Note:\s*[^\]]+\]/gi,
    /\bNote\s+\d+(?:\.\d+)?\b/gi,
    /\[Row\s*\d+[^\]]*\]/gi,
    /\bPage:\s*\d+\b/gi,
    /\bPage\s+\d+\b/gi,
    /\bCol\d+\b/g,
    /\bRows?\s+\d+(?:\.\.\d+)?/gi,
    /\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b/gi,
    /\b\d{4}-\d{2}\b/g,
    /\b(?:19|20)\d{2}\b/g,
  ];

  let masked = text;
  for (const re of patterns) {
    masked = masked.replace(re, (m) => " ".repeat(m.length));
  }
  return masked;
}

const FINANCIAL_TOKEN_RE =
  /(?:([£$€])\s*\(\s*([+-]?\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:\.\d+)?\s*\)|([+-]?)\s*([£$€])\s*([+-]?\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?|(?<=^|[\s=:;\[,])\(\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*\)|([+-])\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)|(\d{1,3}(?:,\d{3})+(?:\.\d+)?))(?:(bn|m|k|'000|%)(?![A-Za-z0-9_]))?/gi;

export function extractFinancialNumbers(text: string): ParsedFinancialNumber[] {
  const masked = maskNonFinancialSpans(text);
  const results: ParsedFinancialNumber[] = [];

  // Match explicit financial forms cleanly in priority order:
  // 1) Currency + parens: £(181,784)m or £(10.50)bn
  // 2) Signed/unsigned currency: -£181,784m, £-181,784m, £28,873m, £38m
  // 3) Bare accounting parens: (181,784), (10), (12.50) when preceded by whitespace/=/etc.
  // 4) Explicit signed number: -181,784, -10.5, +28,873
  // 5) Comma-grouped number: 28,873, 1,234.56
  // 6) Percentage or bare decimal number: 12.5%, 69.12
  // 7) Explicit table-assignment zero: =0 or =0.0 (never bare integer 0 in prose)
  const re =
    /(?:([+-]?)\s*([£$€])\s*\(\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*\)|([+-]?)\s*([£$€])\s*([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)|(?:(?<=^|[\s=:;\[,(]))\(\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*\)(?=(?:\s*(?:bn|m|k|'000|%))?(?:$|[\s|.,;:)\]\r\n]))|([+-])\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)|(\d{1,3}(?:,\d{3})+(?:\.\d+)?)|(\d+\.\d+)|(\d+)(?=%)|(?<==\s*)([+-]?0(?:\.0+)?)(?=(?:\s*(?:bn|m|k|'000|%))?(?:$|[\s|,;\r\n]|\.(?!\d))))(bn|m|k|'000|%)?/gi;

  let m: RegExpExecArray | null;
  while ((m = re.exec(masked)) !== null) {
    const rawToken = text.slice(m.index, m.index + m[0].length);
    const trailingUnit = normalizeUnit(m[14] ?? null);

    let currency: CurrencyCode = null;
    let unsignedStr = "";
    let isNegative = false;
    let hasAccountingParens = false;
    let reportToken = rawToken.trim();

    if (m[3] !== undefined) {
      // Currency + accounting parens: £(181,784)m
      currency = normalizeCurrency(m[2]);
      unsignedStr = m[3];
      isNegative = m[1] !== "-"; // standard accounting parens -> negative
      hasAccountingParens = true;
      reportToken = `${currency ?? ""}(${unsignedStr})${trailingUnit ?? ""}`;
    } else if (m[6] !== undefined) {
      // Currency + number: £28,873m, -£181,784m, £-181,784m
      currency = normalizeCurrency(m[5]);
      const rawNum = m[6];
      isNegative = m[4] === "-" || rawNum.startsWith("-");
      unsignedStr = rawNum.replace(/^[+-]/, "");
      reportToken = `${isNegative ? "-" : ""}${currency ?? ""}${unsignedStr}`;
    } else if (m[7] !== undefined) {
      // Bare accounting parens: (181,784), (10), (12.50)
      const inner = m[7];
      // Skip bare small integer in prose like "(1)" or "(2025)" unless comma-separated, decimal, or has unit/table assignment
      const precededByEquals = m.index > 0 && text[m.index - 1] === "=";
      const isSignificantBareParen =
        inner.includes(",") ||
        inner.includes(".") ||
        trailingUnit !== null ||
        precededByEquals ||
        (inner.length >= 5 && !/^(?:19|20)\d{2}$/.test(inner));
      if (!isSignificantBareParen) {
        continue;
      }
      unsignedStr = inner;
      isNegative = true;
      hasAccountingParens = true;
      reportToken = `(${unsignedStr})${trailingUnit ?? ""}`;
    } else if (m[9] !== undefined) {
      // Explicit signed number: -181,784 or -10.5
      unsignedStr = m[9];
      isNegative = m[8] === "-";
      reportToken = `${isNegative ? "-" : ""}${unsignedStr}${trailingUnit ?? ""}`;
    } else if (m[10] !== undefined) {
      // Comma-grouped number: 28,873 or 1,234.56
      unsignedStr = m[10];
      isNegative = false;
      reportToken = unsignedStr;
    } else if (m[11] !== undefined) {
      // Bare decimal: 69.12 or 12.5%
      unsignedStr = m[11];
      isNegative = false;
      reportToken = `${unsignedStr}${trailingUnit ?? ""}`;
    } else if (m[12] !== undefined) {
      // Integer percentage: 12%
      unsignedStr = m[12];
      isNegative = false;
      reportToken = `${unsignedStr}%`;
    } else if (m[13] !== undefined) {
      // Explicit table-assignment zero: =0 or =0.0
      unsignedStr = m[13].replace(/^[+-]/, "");
      isNegative = false;
      reportToken = `${unsignedStr}${trailingUnit ?? ""}`;
    } else {
      continue;
    }

    const signedStr = isNegative ? `-${unsignedStr}` : unsignedStr;
    const decimal = parseDecimalString(signedStr);

    results.push({
      rawToken,
      reportToken,
      decimal,
      isNegative: decimal.coefficient < 0n,
      hasAccountingParens,
      currency,
      unit: trailingUnit,
      startIndex: m.index,
      endIndex: m.index + m[0].length,
    });
  }

  return results;
}

// Keep unused pattern ref clean for static checks
void FINANCIAL_TOKEN_RE;

export function parseFinancialLiteral(raw: string): ParsedFinancialNumber {
  const trimmed = raw.trim();
  const parsed = extractFinancialNumbers(trimmed);
  if (parsed.length !== 1) {
    throw new Error(`Expected single financial literal, got "${raw}"`);
  }
  return parsed[0];
}

export function inferColumnMetadata(columnLabel: string): {
  period: string | null;
  entity: string | null;
} {
  const trimmed = columnLabel.trim();
  if (!trimmed) {
    return { period: null, entity: null };
  }

  // Extract reporting year / full date
  const fullDate = trimmed.match(
    /\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b/i
  );
  const yearOnly = trimmed.match(/\b(?:19|20)\d{2}(?:-\d{2})?\b/);
  let period: string | null = null;
  if (fullDate) {
    period = fullDate[0];
  } else if (yearOnly) {
    period = yearOnly[0];
  } else if (/31\s+March/i.test(trimmed)) {
    // Handle multi-line PDF split where Col1 carries "31 March ..." and belongs to latest 2025 pair
    period = "31 March";
  }

  let entity: string | null = null;
  if (/Core\s+Department/i.test(trimmed) || /Department\s*&\s*Agencies/i.test(trimmed) || /&Agencies/i.test(trimmed)) {
    entity = "Core Department & Agencies";
  } else if (/Departmental\s+Group/i.test(trimmed) || /\bGroup\b/i.test(trimmed)) {
    entity = "Departmental Group";
  }

  return { period, entity };
}

export function parseRetrievedSourceBlocks(contextText: string): ParsedSourceBlock[] {
  const blocks: ParsedSourceBlock[] = [];
  const sourceRe = /<source id="(S\d+)">([\s\S]*?)<\/source>/g;

  let match: RegExpExecArray | null;
  while ((match = sourceRe.exec(contextText)) !== null) {
    const sourceId = match[1];
    const body = match[2];

    const docMatch = body.match(/^Document:\s*(.+)$/m);
    const pageMatch = body.match(/^Page:\s*(\d+)$/m);
    const typeMatch = body.match(/^Content Type:\s*(.+)$/m);
    const sectionMatch = body.match(/^Section\/Reference:\s*(.+)$/m);
    const contentSplit = body.split(/^Content:\s*\r?\n/m);
    const rawContent = contentSplit.length > 1 ? contentSplit.slice(1).join("Content:\n") : body;

    const { currency: headerCurrency, unit: headerUnit } =
      detectHeaderCurrencyAndUnit(rawContent);

    const tableCells: EvidenceCellRecord[] = [];
    const lines = rawContent.split(/\r?\n/);

    // First pass: check if Column Mapping gives period context across adjacent split columns
    const columnLabelsInOrder: string[] = [];
    for (const line of lines) {
      if (line.startsWith("Column Mapping:")) {
        const parts = line.replace(/^Column Mapping:\s*/, "").split("|");
        for (const p of parts) {
          const clean = p.replace(/^Col\d+:\s*/i, "").trim();
          if (clean) columnLabelsInOrder.push(clean);
        }
      }
    }

    // Track paired periods across split multi-line headers (e.g. Col1 "31 March ..." paired with Col2 "2025 ... Group")
    const inferredPeriodForCol = new Map<string, string | null>();
    for (let idx = 0; idx < columnLabelsInOrder.length; idx++) {
      const col = columnLabelsInOrder[idx];
      const own = inferColumnMetadata(col);
      let resolvedPeriod = own.period;
      if (resolvedPeriod === "31 March" && idx + 1 < columnLabelsInOrder.length) {
        const nextMeta = inferColumnMetadata(columnLabelsInOrder[idx + 1]);
        if (nextMeta.period && /\b20\d{2}\b/.test(nextMeta.period)) {
          resolvedPeriod = `31 March ${nextMeta.period.match(/\b20\d{2}\b/)![0]}`;
        }
      } else if (
        resolvedPeriod &&
        /^\d{4}$/.test(resolvedPeriod) &&
        idx > 0 &&
        /31\s+March/i.test(columnLabelsInOrder[idx - 1])
      ) {
        resolvedPeriod = `31 March ${resolvedPeriod}`;
      }
      inferredPeriodForCol.set(col, resolvedPeriod);
    }

    for (const line of lines) {
      const rowMatch = line.match(/^-\s+([^:]+):\s*(.+)$/);
      if (!rowMatch) continue;
      const rowLabelRaw = rowMatch[1].replace(/\s*\[Note:[^\]]+\]\s*$/i, "").trim();
      const cellSegments = rowMatch[2].split(/\s+\|\s+/);

      for (const seg of cellSegments) {
        const eqIdx = seg.lastIndexOf("=");
        if (eqIdx === -1) continue;
        const columnLabel = seg.slice(0, eqIdx).trim();
        const rawValue = seg.slice(eqIdx + 1).trim();

        const isEmpty = rawValue === "[EMPTY]";
        const isMissing = rawValue === "[MISSING]" || rawValue === "";
        const isDash = rawValue === "—" || rawValue === "-" || rawValue === "--";

        let parsed: ParsedFinancialNumber | null = null;
        if (!isEmpty && !isMissing && !isDash) {
          const extracted = extractFinancialNumbers(rawValue);
          if (extracted.length === 1) {
            parsed = {
              ...extracted[0],
              currency: extracted[0].currency ?? headerCurrency,
              unit: extracted[0].unit ?? headerUnit,
            };
          } else if (/^[+-]?0(?:\.0+)?$/.test(rawValue)) {
            parsed = {
              rawToken: rawValue,
              reportToken: rawValue,
              decimal: { coefficient: 0n, scale: 0 },
              isNegative: false,
              hasAccountingParens: false,
              currency: headerCurrency,
              unit: headerUnit,
              startIndex: 0,
              endIndex: rawValue.length,
            };
          }
        }

        const colMeta = inferColumnMetadata(columnLabel);
        const period =
          inferredPeriodForCol.get(columnLabel) ?? colMeta.period ?? null;

        tableCells.push({
          sourceId,
          pageNumber: pageMatch ? Number(pageMatch[1]) : undefined,
          rowLabel: rowLabelRaw,
          columnLabel,
          rawValue,
          parsed,
          isEmpty,
          isMissing,
          isDash,
          period,
          entity: colMeta.entity,
          currency: parsed?.currency ?? headerCurrency,
          unit: parsed?.unit ?? headerUnit,
        });
      }
    }

    const directNumbers = extractFinancialNumbers(rawContent).map((n) => ({
      ...n,
      currency: n.currency ?? headerCurrency,
      unit: n.unit ?? headerUnit,
    }));

    blocks.push({
      sourceId,
      documentName: docMatch?.[1]?.trim(),
      pageNumber: pageMatch ? Number(pageMatch[1]) : undefined,
      contentType: typeMatch?.[1]?.trim(),
      section: sectionMatch?.[1]?.trim(),
      headerCurrency,
      headerUnit,
      rawContent,
      tableCells,
      directNumbers,
    });
  }

  return blocks;
}

function normalizeTextForMatch(input: string): string {
  return input.toLowerCase().replace(/\s+/g, " ").trim();
}

function matchCellInSourceBlock(
  block: ParsedSourceBlock,
  spec: CalculationOperandSpec
): EvidenceCellRecord {
  const targetRow = normalizeTextForMatch(spec.rowLabel);
  const rowMatches = block.tableCells.filter(
    (c) => normalizeTextForMatch(c.rowLabel) === targetRow
  );

  const candidateRows =
    rowMatches.length > 0
      ? rowMatches
      : block.tableCells.filter((c) =>
          normalizeTextForMatch(c.rowLabel).includes(targetRow)
        );

  if (candidateRows.length === 0) {
    throw new Error(
      `Operand row "${spec.rowLabel}" not found in source ${spec.sourceId}`
    );
  }

  let filtered = candidateRows;
  if (spec.columnLabel) {
    const targetCol = normalizeTextForMatch(spec.columnLabel);
    const exactCol = filtered.filter(
      (c) => normalizeTextForMatch(c.columnLabel) === targetCol
    );
    filtered =
      exactCol.length > 0
        ? exactCol
        : filtered.filter((c) =>
            normalizeTextForMatch(c.columnLabel).includes(targetCol)
          );
  }

  if (spec.entity) {
    const targetEntity = normalizeTextForMatch(spec.entity);
    filtered = filtered.filter(
      (c) =>
        (c.entity && normalizeTextForMatch(c.entity).includes(targetEntity)) ||
        normalizeTextForMatch(c.columnLabel).includes(targetEntity)
    );
  }

  if (spec.period) {
    const targetPeriod = normalizeTextForMatch(spec.period);
    const periodYear = targetPeriod.match(/\b(?:19|20)\d{2}\b/)?.[0];
    filtered = filtered.filter((c) => {
      const colPeriod = c.period ? normalizeTextForMatch(c.period) : "";
      const colRaw = normalizeTextForMatch(c.columnLabel);
      if (colPeriod && (colPeriod.includes(targetPeriod) || targetPeriod.includes(colPeriod))) {
        return true;
      }
      if (periodYear && (colPeriod.includes(periodYear) || colRaw.includes(periodYear))) {
        return true;
      }
      return colRaw.includes(targetPeriod);
    });
  }

  if (filtered.length === 0) {
    throw new Error(
      `No matching column cell for row "${spec.rowLabel}" (column=${spec.columnLabel ?? "*"}, period=${spec.period ?? "*"}, entity=${spec.entity ?? "*"}) in ${spec.sourceId}`
    );
  }

  if (filtered.length > 1) {
    throw new Error(
      `Ambiguous operand match (${filtered.length} cells) for row "${spec.rowLabel}" in ${spec.sourceId}`
    );
  }

  const cell = filtered[0];
  if (cell.isEmpty) {
    throw new Error(
      `Operand "${spec.rowLabel}" in ${spec.sourceId} (${cell.columnLabel}) is an empty cell "[EMPTY]" and cannot be treated as zero or numeric`
    );
  }
  if (cell.isMissing || cell.isDash || !cell.parsed) {
    throw new Error(
      `Operand "${spec.rowLabel}" in ${spec.sourceId} (${cell.columnLabel}) has missing or non-numeric value "${cell.rawValue}"`
    );
  }

  if (spec.expectedValue !== undefined) {
    const claimed = parseFinancialLiteral(spec.expectedValue);
    if (!decimalsEqual(claimed.decimal, cell.parsed.decimal)) {
      throw new Error(
        `Operand value mismatch for "${spec.rowLabel}" in ${spec.sourceId}: claimed "${spec.expectedValue}" does not match source "${cell.rawValue}"`
      );
    }
  }

  return cell;
}

function normalizePeriodToken(period: string | null): string | null {
  if (!period) return null;
  const trimmed = period.trim();
  const year = trimmed.match(/\b(?:19|20)\d{2}(?:-\d{2})?\b/);
  return year ? year[0] : trimmed.toLowerCase();
}

export function verifyAndCalculateDerivation(
  spec: CalculationSpec,
  sourceBlocks: ParsedSourceBlock[]
): VerifiedCalculation {
  if (!spec.label || !spec.label.trim()) {
    throw new Error("Calculation label cannot be empty");
  }
  if (!Array.isArray(spec.operands) || spec.operands.length < 2) {
    throw new Error(
      `Calculation "${spec.label}" requires at least 2 verified operands`
    );
  }
  if (
    (spec.operation === "subtract" ||
      spec.operation === "percentage" ||
      spec.operation === "percentage_change") &&
    spec.operands.length !== 2
  ) {
    throw new Error(
      `Operation "${spec.operation}" requires exactly 2 operands`
    );
  }

  const blockMap = new Map(sourceBlocks.map((b) => [b.sourceId, b]));
  const verifiedOperands: VerifiedOperandRecord[] = [];

  for (const opSpec of spec.operands) {
    const block = blockMap.get(opSpec.sourceId);
    if (!block) {
      throw new Error(
        `Referenced sourceId "${opSpec.sourceId}" is not in retrieved context`
      );
    }

    const cell = matchCellInSourceBlock(block, opSpec);
    const requestedCurrency = normalizeCurrency(opSpec.currency);
    if (requestedCurrency && cell.currency && requestedCurrency !== cell.currency) {
      throw new Error(
        `Operand currency mismatch for "${opSpec.rowLabel}": requested "${requestedCurrency}", source has "${cell.currency}"`
      );
    }
    const requestedUnit = normalizeUnit(opSpec.unit);
    if (requestedUnit && cell.unit && requestedUnit !== cell.unit) {
      throw new Error(
        `Operand unit mismatch for "${opSpec.rowLabel}": requested "${requestedUnit}", source has "${cell.unit}"`
      );
    }

    verifiedOperands.push({
      sourceId: opSpec.sourceId,
      rowLabel: cell.rowLabel,
      columnLabel: cell.columnLabel,
      rawSourceValue: cell.rawValue,
      decimal: cell.parsed!.decimal,
      period: cell.period,
      entity: cell.entity,
      currency: cell.currency,
      unit: cell.unit,
    });
  }

  // Validate dimensional compatibility across operands
  const baseline = verifiedOperands[0];
  for (let i = 1; i < verifiedOperands.length; i++) {
    const curr = verifiedOperands[i];
    if (baseline.currency && curr.currency && baseline.currency !== curr.currency) {
      throw new Error(
        `Mismatched operand currencies (${baseline.currency} vs ${curr.currency}) in calculation "${spec.label}"`
      );
    }
    if (baseline.entity && curr.entity && baseline.entity !== curr.entity) {
      throw new Error(
        `Mismatched operand entities ("${baseline.entity}" vs "${curr.entity}") in calculation "${spec.label}"`
      );
    }

    const sameScaleRequired =
      spec.operation === "add" ||
      spec.operation === "subtract" ||
      spec.operation === "percentage" ||
      spec.operation === "percentage_change";

    if (
      sameScaleRequired &&
      baseline.unit &&
      curr.unit &&
      baseline.unit !== curr.unit
    ) {
      throw new Error(
        `Mismatched operand units ("${baseline.unit}" vs "${curr.unit}") in calculation "${spec.label}"`
      );
    }

    if (spec.operation === "add" || spec.operation === "subtract") {
      const baseP = normalizePeriodToken(baseline.period);
      const currP = normalizePeriodToken(curr.period);
      if (baseP && currP && baseP !== currP) {
        throw new Error(
          `Mismatched reporting periods ("${baseline.period}" vs "${curr.period}") in calculation "${spec.label}"`
        );
      }
      if (
        normalizeTextForMatch(baseline.columnLabel) !==
        normalizeTextForMatch(curr.columnLabel)
      ) {
        throw new Error(
          `Mismatched table columns ("${baseline.columnLabel}" vs "${curr.columnLabel}") in calculation "${spec.label}"`
        );
      }
    }
  }

  let result: ScaledDecimal;
  const precision = spec.precision ?? 2;
  let resultCurrency: CurrencyCode = baseline.currency;
  let resultUnit: ScaleUnit = baseline.unit;

  switch (spec.operation) {
    case "add": {
      result = verifiedOperands.reduce(
        (acc, op, idx) => (idx === 0 ? op.decimal : addDecimals(acc, op.decimal)),
        verifiedOperands[0].decimal
      );
      break;
    }
    case "subtract": {
      result = subtractDecimals(
        verifiedOperands[0].decimal,
        verifiedOperands[1].decimal
      );
      break;
    }
    case "multiply": {
      const second = verifiedOperands[1];
      if (second.unit === "%") {
        // value * (pct / 100)
        const factor = {
          coefficient: second.decimal.coefficient,
          scale: second.decimal.scale + 2,
        };
        result = multiplyDecimals(verifiedOperands[0].decimal, factor);
      } else {
        result = multiplyDecimals(verifiedOperands[0].decimal, second.decimal);
      }
      break;
    }
    case "percentage": {
      result = calculatePercentageOfTotal(
        verifiedOperands[0].decimal,
        verifiedOperands[1].decimal,
        precision
      );
      resultCurrency = null;
      resultUnit = "%";
      break;
    }
    case "percentage_change": {
      result = calculatePercentageChange(
        verifiedOperands[0].decimal,
        verifiedOperands[1].decimal,
        precision
      );
      resultCurrency = null;
      resultUnit = "%";
      break;
    }
  }

  const formattedResult = formatAccountingDecimal(result, {
    currency: resultCurrency,
    unit: resultUnit,
    useAccountingParens: true,
  });

  return {
    label: spec.label,
    operation: spec.operation,
    operands: verifiedOperands,
    sourceIds: Array.from(new Set(verifiedOperands.map((o) => o.sourceId))),
    result,
    formattedResult,
    currency: resultCurrency,
    unit: resultUnit,
    period: baseline.period,
    entity: baseline.entity,
    isDerived: true,
  };
}

export function evaluateAndVerifyCalculations(
  specs: CalculationSpec[],
  contextText: string
): CalculationEvaluationOutcome {
  if (!Array.isArray(specs) || specs.length === 0) {
    return { verified: [], errors: [] };
  }

  const sourceBlocks = parseRetrievedSourceBlocks(contextText);
  const verified: VerifiedCalculation[] = [];
  const errors: string[] = [];

  for (const spec of specs) {
    try {
      verified.push(verifyAndCalculateDerivation(spec, sourceBlocks));
    } catch (error) {
      errors.push(
        error instanceof Error ? error.message : String(error)
      );
    }
  }

  return { verified, errors };
}

/**
 * Helper to execute deterministic arithmetic directly over Prisma ExtractedTable /
 * ExtractedTableRow cell structures without relying on text-parsed chunks.
 */
export interface StructuredTableCellValue {
  text: string | null;
  status?: string;
  is_empty?: boolean;
  is_missing?: boolean;
  is_dash?: boolean;
}

export interface StructuredTableRowInput {
  rowNumber: number;
  description: string;
  cells: Record<string, StructuredTableCellValue>;
}

export function calculateFromTableRows(params: {
  label: string;
  operation: ArithmeticOperation;
  columnLabels: string[];
  headerLines?: string[];
  rows: StructuredTableRowInput[];
  operandSpecs: Array<{
    rowDescription: string;
    columnIndex: number;
  }>;
  sourceId?: string;
  precision?: number;
}): VerifiedCalculation {
  const sourceId = params.sourceId ?? "S1";
  const headerText = (params.headerLines ?? []).join(" ");

  const syntheticLines = [
    `<source id="${sourceId}">`,
    `Document: StructuredTable`,
    `Page: 1`,
    `Content Type: FINANCIAL_TABLE`,
    `Content:`,
    headerText ? `Headers: ${headerText}` : "",
    `Column Mapping: ${params.columnLabels
      .map((l, i) => `Col${i + 1}: ${l}`)
      .join(" | ")}`,
    ...params.rows.map((r) => {
      const cellsStr = params.columnLabels
        .map((lbl, idx) => {
          const cell = r.cells[String(idx + 1)];
          const val =
            cell?.is_empty || cell?.status === "EMPTY" || cell?.text === "[EMPTY]"
              ? "[EMPTY]"
              : cell?.is_missing || cell?.text === null || cell?.text === undefined
                ? "[MISSING]"
                : cell.is_dash
                  ? "—"
                  : cell.text;
          return `${lbl}=${val}`;
        })
        .join(" | ");
      return `- ${r.description}: ${cellsStr}`;
    }),
    `</source>`,
  ]
    .filter(Boolean)
    .join("\n");

  const blocks = parseRetrievedSourceBlocks(syntheticLines);
  const spec: CalculationSpec = {
    label: params.label,
    operation: params.operation,
    precision: params.precision,
    operands: params.operandSpecs.map((o) => {
      const colLabel = params.columnLabels[o.columnIndex - 1];
      if (!colLabel) {
        throw new Error(`Invalid columnIndex ${o.columnIndex}`);
      }
      return {
        sourceId,
        rowLabel: o.rowDescription,
        columnLabel: colLabel,
      };
    }),
  };

  return verifyAndCalculateDerivation(spec, blocks);
}
