// Unusual values, cell by cell.
//
// Each value is measured against its column, and in a panel also against its
// own entity (a firm's other months, say), as a robust distance: from the
// median, in units of the median absolute deviation. A distance counts by
// how far it goes beyond the column's own extremes (its 99.9th percentile of
// such distances, held in by the tail's shape so that a cluster of errors
// cannot hide itself), so a fat-tailed column's ordinary extremes score
// about 1. A sign the column almost never has, such as a negative price,
// counts by how rare it is; and with rows in time order, a jump away for one
// period that comes straight back counts against the entity's usual change.
//
// analyse.ts puts these together with the other checks; bench/analyse.ts
// measures them on panels with and without planted errors.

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
  | { kind: "sign"; share: number }
  /**
   * A jump away from the values just before and after it (in time order
   * within its entity) that comes straight back: `before` and `after` are
   * those neighbours; `ratio` when it is about a power of ten off them.
   */
  | { kind: "spike"; before: number; after: number; ratio: number | null }
  /**
   * Out of line with `other`, a column it usually moves with (within its
   * entity, when rows are grouped): given `other`, about `expected` would be
   * usual.
   */
  | { kind: "pair"; other: string; expected: number };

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

export function median(sorted: Float64Array): number {
  return sorted.length ? sorted[Math.floor(sorted.length / 2)] : NaN;
}

export function quantile(sorted: Float64Array, q: number): number {
  return sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))] : NaN;
}

/**
 * The distance a column's own extremes reach: its 99.9th percentile, or on a
 * short column, where that would be its largest value, the distance below
 * its few largest; never under 3.5 robust deviations.
 */
export function extremes(distances: Float64Array): number {
  // Percentiles from an even sample of at most 400,000: as good, and a
  // long column is not sorted whole once per check.
  const step = Math.max(1, Math.floor(distances.length / 400_000));
  const d = finite(step > 1 ? distances.filter((_, i) => i % step === 0) : distances).sort();
  if (d.length < 5000) return Math.max(quantile(d, Math.max(0.5, 1 - 5 / d.length)), 3.5);
  // The 99.9th percentile, but no further out than the tail's shape between
  // the 99th and 99.5th says it should be: errors, when there are more than
  // one in a thousand, would otherwise push it out and hide themselves.
  const q99 = quantile(d, 0.99);
  const q995 = quantile(d, 0.995);
  const q999 = quantile(d, 0.999);
  const shaped = q99 > 0 ? q995 * (q995 / q99) ** (Math.log(5) / Math.log(2)) : q999;
  return Math.max(Math.min(q999, shaped), 3.5);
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

/** Rows of each entity with at least `min` of them, from per-row entity codes (NaN for none). */
export function groupRows(group: Float64Array, min = 3): Int32Array[] {
  const byKey = new Map<number, number[]>();
  for (let i = 0; i < group.length; i++) {
    const k = group[i];
    if (Number.isNaN(k)) continue;
    let list = byKey.get(k);
    if (!list) byKey.set(k, (list = []));
    list.push(i);
  }
  return [...byKey.values()].filter((g) => g.length >= min).map((g) => Int32Array.from(g));
}

export interface ScoreOptions {
  /** Cells scoring above this are returned (default 1: past the column's own extremes). */
  floor?: number;
  /** Each entity's rows in time order, to look for one-period spikes. */
  order?: Int32Array[] | null;
}

/**
 * Every cell scoring above `floor`, each with its strongest reason, and the
 * columns checked. `group`, when given, holds each row's entity as a number
 * (NaN for none); rows of an entity are compared with each other.
 */
export function scoreCells(columns: Input[], group: Float64Array | null, opts: ScoreOptions = {}): { cells: Finding[]; checked: string[] } {
  const floor = opts.floor ?? 1;
  const n = columns[0]?.values.length ?? 0;
  const groups = group ? groupRows(group) : [];
  const cells: Finding[] = [];
  const checked: string[] = [];
  for (const { name, values: v } of columns) {
    const sorted = finite(v).sort();
    if (sorted.length < 10 || sorted[0] === sorted[sorted.length - 1]) continue;
    checked.push(name);
    const best = new Map<number, Finding>();
    const consider = (f: Finding) => {
      if (!(f.score > floor)) return;
      const had = best.get(f.row);
      if (!had || f.score > had.score) best.set(f.row, f);
    };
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
      if (d[i] / q > floor) consider({ row: i, column: name, value: v[i], score: d[i] / q, reason: { kind: "column", median: med, low, high } });
    }

    // Against its own entity.
    if (groups.length) {
      const w = new Float64Array(n).fill(NaN);
      // Each row's entity median and usual range.
      const gm = new Float64Array(n);
      const glo = new Float64Array(n);
      const ghi = new Float64Array(n);
      for (const g of groups) {
        const xs = finite(Float64Array.from(g, (i) => v[i])).sort();
        if (xs.length < 3) continue;
        const m = median(xs);
        const dd = Float64Array.from(xs, (x) => Math.abs(x - m)).sort();
        // An entity's own spread, but never far below the column's: one whose
        // values barely move should not make every small change look odd.
        const sc = Math.max(median(dd) * 1.4826, scale * 0.05);
        const lo = quantile(xs, 0.1);
        const hi = quantile(xs, 0.9);
        for (const i of g) {
          w[i] = Math.abs(v[i] - m) / sc;
          gm[i] = m;
          glo[i] = lo;
          ghi[i] = hi;
        }
      }
      const qg = extremes(w);
      for (let i = 0; i < n; i++) {
        if (!(w[i] / qg > floor)) continue;
        consider({ row: i, column: name, value: v[i], score: w[i] / qg, reason: { kind: "group", median: gm[i], low: glo[i], high: ghi[i], ratio: decimalShift(v[i], gm[i]) } });
      }
    }

    // A jump that comes straight back, in time order within each entity:
    // how far the value is from its neighbours beyond how far apart they
    // are, in units of the entity's usual change from one period to the next.
    // A column of positive amounts (prices, sizes) is read on a log scale,
    // where tripling is the same step for a small firm as for a large one.
    if (opts.order?.length) {
      const positive = sorted[Math.floor(sorted.length * 0.001)] > 0;
      const u = positive ? Float64Array.from(v, (x) => (x > 0 ? Math.log(x) : NaN)) : v;
      const s = new Float64Array(n).fill(NaN);
      const before = new Float64Array(n);
      const after = new Float64Array(n);
      for (const g of opts.order) {
        const idx = g.filter((i) => Number.isFinite(u[i]));
        if (idx.length < 5) continue;
        const steps = new Float64Array(idx.length - 1);
        for (let k = 1; k < idx.length; k++) steps[k - 1] = Math.abs(u[idx[k]] - u[idx[k - 1]]);
        const typical = Math.max(median(steps.sort()) * 1.4826, positive ? 0.005 : scale * 0.01);
        for (let k = 1; k < idx.length - 1; k++) {
          const p = u[idx[k - 1]];
          const x = u[idx[k]];
          const q2 = u[idx[k + 1]];
          s[idx[k]] = Math.max(0, Math.abs(x - (p + q2) / 2) - Math.abs(p - q2)) / typical;
          before[idx[k]] = v[idx[k - 1]];
          after[idx[k]] = v[idx[k + 1]];
        }
      }
      const qs = extremes(s);
      for (let i = 0; i < n; i++) {
        if (!(s[i] / qs > floor)) continue;
        consider({ row: i, column: name, value: v[i], score: s[i] / qs, reason: { kind: "spike", before: before[i], after: after[i], ratio: decimalShift(v[i], (before[i] + after[i]) / 2) } });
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
    for (const f of best.values()) cells.push(f);
  }
  return { cells, checked };
}

/**
 * The most unusual cells scoring above `cut`, at most `limit`, one per row
 * (the most unusual of the row's cells). `group`, when given, holds each
 * row's entity as a number; rows of an entity are compared with each other.
 */
export function unusualCells(columns: Input[], group: Float64Array | null, limit = 200, cut = CUT, order: Int32Array[] | null = null): Result {
  const { cells, checked } = scoreCells(columns, group, { floor: cut, order });
  const top = new Map<number, Finding>();
  for (const f of cells) {
    const had = top.get(f.row);
    if (!had || f.score > had.score) top.set(f.row, f);
  }
  const findings = [...top.values()].sort((a, b) => b.score - a.score).slice(0, limit);
  return { findings, checked };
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
