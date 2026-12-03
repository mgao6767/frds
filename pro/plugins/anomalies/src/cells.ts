// Unusual values, cell by cell.
//
// Each value is measured against its column, and in a panel also against its
// own entity (a firm's other months, say), as a robust distance: from the
// median, in units of the median absolute deviation. A distance counts by
// how far it goes beyond the column's own extremes (its 99.9th percentile of
// such distances), so a fat-tailed column's ordinary extremes score about 1
// and only values well past them score more. A sign the column almost never
// has, such as a negative price, counts by how rare it is.
//
// Only values scoring above 3, three times as far out as the column's own
// extremes, are listed. On five synthetic firm-month panels of 120,000 rows
// with 200 planted errors each (bench/cells.ts), that lists 171 to 176 of
// them, each with the planted variable, and 43 to 108 values in the same
// panels without errors: real extremes of fat-tailed columns, unusual but
// not mistakes. An Isolation Forest found 27 of 200 among its 200 highest.

export interface Input {
  name: string;
  values: Float64Array;
}

export type Reason =
  /** Far from the column's usual values. */
  | { kind: "column"; median: number; low: number; high: number }
  /** Far from its own entity's usual values; `ratio` when it is about a power of ten off. */
  | { kind: "group"; median: number; low: number; high: number; ratio: number | null }
  /** A sign the column almost never has; `share` of the column has it. */
  | { kind: "sign"; share: number };

export interface Finding {
  row: number;
  column: string;
  value: number;
  /** How unusual: about 1 is the column's own extremes. */
  score: number;
  reason: Reason;
}

export interface Result {
  findings: Finding[];
  /** The columns checked. */
  checked: string[];
}

function median(sorted: Float64Array): number {
  return sorted.length ? sorted[Math.floor(sorted.length / 2)] : NaN;
}

function quantile(sorted: Float64Array, q: number): number {
  return sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))] : NaN;
}

/**
 * The distance a column's own extremes reach: its 99.9th percentile, or on a
 * short column, where that would be its largest value, the distance below
 * its few largest; never under 3.5 robust deviations.
 */
function extremes(distances: Float64Array): number {
  const d = finite(distances).sort();
  const p = d.length >= 5000 ? 0.999 : Math.max(0.5, 1 - 5 / d.length);
  return Math.max(quantile(d, p), 3.5);
}

function finite(v: Float64Array): Float64Array {
  return v.filter((x) => Number.isFinite(x));
}

/** A ratio near a power of ten (x10, x100, x1000, /100, ...), else null. */
function decimalShift(value: number, typical: number): number | null {
  if (!(typical !== 0 && Math.sign(value) === Math.sign(typical))) return null;
  const r = value / typical;
  const p = Math.round(Math.log10(Math.abs(r)));
  if (Math.abs(p) < 1 || Math.abs(Math.log10(Math.abs(r)) - p) > 0.15) return null;
  return 10 ** p;
}

/** Scores above this are listed (see the top of the file). */
export const CUT = 3;

/**
 * The most unusual cells scoring above `cut`, at most `limit`, one per row
 * (the most unusual of the row's cells). `group`, when given, holds each
 * row's entity as a number; rows of an entity are compared with each other.
 */
export function unusualCells(columns: Input[], group: Float64Array | null, limit = 200, cut = CUT): Result {
  const n = columns[0]?.values.length ?? 0;
  const best = new Float64Array(n);
  const why: (Finding | undefined)[] = new Array(n);
  const consider = (f: Finding) => {
    if (f.score > best[f.row]) {
      best[f.row] = f.score;
      why[f.row] = f;
    }
  };
  // Rows of each entity, once.
  let groups: Int32Array[] = [];
  if (group) {
    const byKey = new Map<number, number[]>();
    for (let i = 0; i < n; i++) {
      const k = group[i];
      if (Number.isNaN(k)) continue;
      let list = byKey.get(k);
      if (!list) byKey.set(k, (list = []));
      list.push(i);
    }
    groups = [...byKey.values()].filter((g) => g.length >= 3).map((g) => Int32Array.from(g));
  }
  const checked: string[] = [];
  for (const { name, values: v } of columns) {
    const sorted = finite(v).sort();
    if (sorted.length < 10 || sorted[0] === sorted[sorted.length - 1]) continue;
    checked.push(name);
    const med = median(sorted);
    const dev = Float64Array.from(sorted, (x) => Math.abs(x - med)).sort();
    const scale = median(dev) * 1.4826 || (quantile(sorted, 0.95) - quantile(sorted, 0.05)) / 3.29 || 1;
    const low = quantile(sorted, 0.01);
    const high = quantile(sorted, 0.99);

    // Against the whole column.
    const d = new Float64Array(n);
    for (let i = 0; i < n; i++) d[i] = Math.abs(v[i] - med) / scale;
    const q = extremes(d);
    for (let i = 0; i < n; i++) {
      if (!(d[i] > q)) continue;
      consider({ row: i, column: name, value: v[i], score: d[i] / q, reason: { kind: "column", median: med, low, high } });
    }

    // Against its own entity.
    if (groups.length) {
      const w = new Float64Array(n).fill(NaN);
      const ref = new Map<number, [number, number, number]>();
      for (const g of groups) {
        const xs = finite(Float64Array.from(g, (i) => v[i])).sort();
        if (xs.length < 3) continue;
        const m = median(xs);
        const dd = Float64Array.from(xs, (x) => Math.abs(x - m)).sort();
        // An entity's own spread, but never far below the column's: one whose
        // values barely move should not make every small change look odd.
        const sc = Math.max(median(dd) * 1.4826, scale * 0.05);
        const range: [number, number, number] = [m, quantile(xs, 0.1), quantile(xs, 0.9)];
        for (const i of g) {
          w[i] = Math.abs(v[i] - m) / sc;
          ref.set(i, range);
        }
      }
      const qg = extremes(w);
      for (let i = 0; i < n; i++) {
        if (!(w[i] > qg)) continue;
        const [m, lo, hi] = ref.get(i)!;
        consider({ row: i, column: name, value: v[i], score: w[i] / qg, reason: { kind: "group", median: m, low: lo, high: hi, ratio: decimalShift(v[i], m) } });
      }
    }

    // A sign the column almost never has.
    const negatives = sorted.findIndex((x) => x >= 0);
    const share = (negatives < 0 ? sorted.length : negatives) / sorted.length;
    if (share > 0 && share < 0.001) {
      for (let i = 0; i < n; i++) {
        if (v[i] < 0) consider({ row: i, column: name, value: v[i], score: 1 - Math.log10(share), reason: { kind: "sign", share } });
      }
    }
  }
  const rows = Array.from(best.keys()).filter((i) => best[i] > cut).sort((a, b) => best[b] - best[a]).slice(0, limit);
  return { findings: rows.map((i) => why[i]!), checked };
}

/** Identifier-like names: entity keys and codes, not measurements. */
const ID_NAME = /^(permno|permco|gvkey|cusip\d*|ncusip|ticker|tic|cik|isin|sedol|ric|iid|lpermno|lpermco|id|.*_id|.*id$|firm|firmid|company|code|sic\w*|naics\w*|exchcd|shrcd|siccd|hsiccd|exch\w*)$/i;

/**
 * Whether a column looks like an identifier or a code rather than a
 * measurement. `dtype` is DuckDB's name for its type: dates and times are
 * never codes, however few distinct values a monthly panel has.
 */
export function looksLikeIdentifier(name: string, dtype: string, values: Float64Array | null, rows: number): boolean {
  if (ID_NAME.test(name)) return true;
  if (!values || /DATE|TIME/i.test(dtype)) return false;
  // Whole numbers taking only a handful of values, such as exchange or
  // share codes, are categories. Not many more: a fiscal year takes a few
  // dozen values, and a mistyped year is just what to find.
  const seen = new Set<number>();
  for (let i = 0; i < values.length && seen.size <= 12; i += Math.max(1, Math.floor(values.length / 20_000))) {
    const x = values[i];
    if (Number.isNaN(x)) continue;
    if (!Number.isInteger(x)) return false;
    seen.add(x);
  }
  return seen.size <= 12 && rows > 500;
}

/**
 * A panel's entity column among `candidates`: one whose values repeat, each
 * on several rows but on fewer than half of them, preferring a name such as
 * permno or gvkey. Null when none fits.
 */
export function guessGroup(candidates: { name: string; keys: Float64Array }[]): string | null {
  let best: { name: string; points: number } | null = null;
  for (const c of candidates) {
    const counts = new Map<number, number>();
    for (const k of c.keys) if (!Number.isNaN(k)) counts.set(k, (counts.get(k) ?? 0) + 1);
    const distinct = counts.size;
    const rows = c.keys.length;
    if (distinct < 2 || distinct > rows / 3) continue;
    const perEntity = rows / distinct;
    let points = Math.min(perEntity, 60) / 60;
    if (/^(permno|gvkey|permco|cusip|ticker|cik|isin|firm|firmid|company|id|.*_id)$/i.test(c.name)) points += 2;
    if (!best || points > best.points) best = { name: c.name, points };
  }
  return best && best.points >= 1 ? best.name : null;
}
