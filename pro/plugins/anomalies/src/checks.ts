// Checks of whole columns, beside the value-by-value ones: codes standing for
// "missing", answers off their scale, text written several ways, columns
// that repeat another, placeholder dates, stretches of missing values, thin
// periods, and a level that changes for good from some date.
//
// Each returns issues: what was found, how many rows, a few example rows,
// and, where it can be put as one, a condition that picks out those rows.

import type { Frequency, Shape } from "./plan.ts";
import { SENTINELS } from "./plan.ts";

export type IssueKind =
  | "missing-code"
  | "at-bound"
  | "off-scale"
  | "text-variants"
  | "misspelt"
  | "numbers-as-text"
  | "identical"
  | "constant"
  | "placeholder-date"
  | "missing-stretch"
  | "mostly-missing"
  | "thin-periods"
  | "gaps"
  | "level-shift"
  | "values"
  | "rows"
  | "repeated-keys"
  | "repeated-rows";

export interface Issue {
  kind: IssueKind;
  /** 3: likely an error; 2: worth checking; 1: for context. */
  weight: 1 | 2 | 3;
  column?: string;
  /** Rows affected. */
  count: number;
  /** A few rows to show, in the order read. */
  rows: number[];
  /** What the words need. */
  p: Record<string, unknown>;
  /** A condition picking out the rows, for the grid's filter (DuckDB SQL). */
  condition?: string;
  /** Where the full list is, for issues made of findings. */
  drill?: { tab: "values" | "observations" | "repeats"; filter?: Record<string, unknown> };
}

export const q = (name: string) => `"${name.replace(/"/g, '""')}"`;
const lit = (s: string) => `'${s.replace(/'/g, "''")}'`;
const iso = (days: number) => new Date(days * 86_400_000).toISOString().slice(0, 10);
const isoTime = (secs: number) => new Date(secs * 1000).toISOString().replace("T", " ").replace(/\.000Z$|Z$/, "");

/** A time value as a SQL literal, for a column of `dtype`. */
export function timeLiteral(v: number, dtype: string): string {
  if (/^DATE$/i.test(dtype)) return `DATE '${iso(v)}'`;
  if (/^TIMESTAMP/i.test(dtype)) return `TIMESTAMP '${isoTime(v)}'`;
  return String(v);
}

function firstRows(mask: (i: number) => boolean, n: number, most = 50): number[] {
  const out: number[] = [];
  for (let i = 0; i < n && out.length < most; i++) if (mask(i)) out.push(i);
  return out;
}

function quantile(sorted: ArrayLike<number>, p: number): number {
  return sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))] : NaN;
}

/**
 * Codes standing for "missing" (-99, 999 and the like): a value of that form,
 * on at least 3 rows, well outside the range of the column's other values.
 * Returns the issues, and the rows to treat as missing in other checks.
 */
export function missingCodes(name: string, v: Float64Array): { issues: Issue[]; masked: Set<number> } {
  const n = v.length;
  const counts = new Map<number, number>();
  let whole = true;
  for (let i = 0; i < n; i++) {
    const x = v[i];
    if (!Number.isFinite(x)) continue;
    if (whole && !Number.isInteger(x)) whole = false;
    if (SENTINELS.has(x)) counts.set(x, (counts.get(x) ?? 0) + 1);
  }
  const issues: Issue[] = [];
  const masked = new Set<number>();
  if (!counts.size) return { issues, masked };
  const others = v.filter((x) => Number.isFinite(x) && !counts.has(x)).sort();
  if (others.length < 10) return { issues, masked };
  const lo = quantile(others, 0.001);
  const hi = quantile(others, 0.999);
  const range = Math.max(hi - lo, 1e-9);
  for (const [s, k] of counts) {
    if (k < 3) continue;
    // Small codes (-1, 98, 99) only in columns of whole numbers.
    if (!whole && Math.abs(s) < 999) continue;
    const outside = s < lo - 0.1 * range || s > hi + 0.1 * range || (s < 0 && lo >= 0);
    if (!outside) continue;
    // A negative code only where nothing else is negative: -1 among -2 and -3 is a sign, not a code.
    if (s < 0 && v.some((x) => x < 0 && !counts.has(x))) continue;
    const rows = firstRows((i) => v[i] === s, n);
    for (let i = 0; i < n; i++) if (v[i] === s) masked.add(i);
    issues.push({ kind: "missing-code", weight: 3, column: name, count: k, rows, p: { value: s, low: lo, high: hi }, condition: `${q(name)} = ${s}` });
  }
  return { issues, masked };
}

/** Whether `x` is at the bound `edge`: equal but for how floats store decimals, or an optimizer stopping just short. */
export function atEdge(x: number, edge: number): boolean {
  return Math.abs(x - edge) <= Math.abs(edge) * 1e-5;
}

/**
 * Values at a bound: a continuous measure, where values seldom repeat, whose
 * lowest or highest value recurs on several rows. A column winsorized or
 * capped, or an estimate stopped at the edge of the range it was allowed (a
 * fitted spread held at its floor), holds values a method imposed, not ones
 * it found. A round bound (-1 for a total loss, 100 for a share) is more often
 * the nature of the measure, and is told for context.
 */
export function atBound(name: string, v: Float64Array): { issues: Issue[] } {
  const n = v.length;
  const issues: Issue[] = [];
  const xs = v.filter((x) => Number.isFinite(x));
  if (xs.length < 200) return { issues };
  // Rounded to 7 significant digits, to judge how often values repeat.
  const key = (x: number) => (x === 0 ? 0 : Number(x.toPrecision(7)));
  const distinct = new Set<number>();
  let lo = Infinity;
  let hi = -Infinity;
  for (const x of xs) (distinct.add(key(x)), (lo = Math.min(lo, x)), (hi = Math.max(hi, x)));
  // Continuous: nearly every value distinct.
  if (distinct.size < xs.length * 0.9) return { issues };
  for (const [raw, side] of [[lo, "low"], [hi, "high"]] as const) {
    const edge = key(raw);
    // Zero is a value of its own (nothing traded, no change), not a bound.
    if (edge === 0) continue;
    let k = 0;
    for (const x of xs) if (atEdge(x, edge)) k++;
    if (k < 3) continue;
    const rows = firstRows((i) => atEdge(v[i], edge), n);
    issues.push({
      kind: "at-bound",
      weight: Number.isInteger(edge) ? 1 : 2,
      column: name,
      count: k,
      rows,
      p: { value: edge, side },
      condition: `abs(${q(name)} - (${edge})) <= ${Math.abs(edge) * 1e-5}`,
    });
  }
  return { issues };
}

/** Bounds in many columns, as a winsorized dataset has: one issue naming them. */
export function boundsTogether(issues: Issue[]): Issue[] {
  const bounds = issues.filter((i) => i.kind === "at-bound");
  const columns = [...new Set(bounds.map((i) => i.column!))];
  if (columns.length < 3) return issues;
  const rest = issues.filter((i) => i.kind !== "at-bound");
  return [
    ...rest,
    {
      kind: "at-bound",
      weight: 1,
      column: columns[0],
      count: bounds.reduce((s, i) => s + i.count, 0),
      rows: bounds.flatMap((i) => i.rows).slice(0, 50),
      p: { columns, bounds: bounds.map((i) => [i.column, i.p.value]) },
    },
  ];
}

/** Answers outside a column's scale: values on few rows beyond the range of the common ones. */
export function offScale(name: string, v: Float64Array): Issue[] {
  const n = v.length;
  const counts = new Map<number, number>();
  for (const x of v) if (Number.isFinite(x)) counts.set(x, (counts.get(x) ?? 0) + 1);
  return offScaleFrom(name, counts, (values) => firstRows((i) => values.includes(v[i]), n));
}

/** Answers off their scale, from how often each value occurs; `rowsOf` gives the first rows holding some values. */
export function offScaleFrom(name: string, counts: Map<number, number>, rowsOf: (values: number[]) => number[]): Issue[] {
  let finite = 0;
  for (const k of counts.values()) finite += k;
  const common = [...counts].filter(([, k]) => k >= finite * 0.005).map(([x]) => x);
  if (common.length < 3) return [];
  const lo = Math.min(...common);
  const hi = Math.max(...common);
  // A scale has both its ends in common use (answers 1 to 5); a count tapers
  // off (dealers quoting: many 1s, few 12s), and a rare 13 is its tail.
  if ((counts.get(lo) ?? 0) < finite * 0.02 || (counts.get(hi) ?? 0) < finite * 0.02) return [];
  const off = [...counts].filter(([x, k]) => (x < lo || x > hi) && k < finite * 0.005);
  if (!off.length) return [];
  const values = off.map(([x]) => x).sort((a, b) => a - b);
  const count = off.reduce((t, [, k]) => t + k, 0);
  return [
    {
      kind: "off-scale",
      weight: 3,
      column: name,
      count,
      rows: rowsOf(values),
      p: { values, low: lo, high: hi },
      condition: `${q(name)} IN (${values.join(", ")})`,
    },
  ];
}

/** Text that reads as a number: 1,234.5, (12), $3, 45%. */
export const NUMBER_TEXT = /^[\s$€£¥(+-]*\d[\d,]*\.?\d*\s*%?\)?\s*$/;

const normal = (s: string) => s.trim().toLowerCase().replace(/\s+/g, " ").replace(/[.,\-_'"]/g, "");

function distance(a: string, b: string, most: number): number {
  if (Math.abs(a.length - b.length) > most) return most + 1;
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    let low = i;
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      low = Math.min(low, cur[j]);
    }
    if (low > most) return most + 1;
    prev = cur;
  }
  return prev[b.length];
}

/** Text written several ways, rare spellings close to a common value, and numbers kept as text. */
export function textChecks(name: string, texts: (string | null)[]): Issue[] {
  const n = texts.length;
  const counts = new Map<string, number>();
  for (const s of texts) if (s !== null && s !== "") counts.set(s, (counts.get(s) ?? 0) + 1);
  return textChecksFrom(name, counts, (keep) => firstRows((i) => texts[i] !== null && keep(texts[i]!), n));
}

/** The text checks, from how often each value occurs; `rowsOf` gives the first rows holding values it keeps. */
export function textChecksFrom(name: string, counts: Map<string, number>, rowsOf: (keep: (s: string) => boolean) => number[]): Issue[] {
  const issues: Issue[] = [];
  if (counts.size === 0) return issues;
  const total = [...counts.values()].reduce((a, b) => a + b, 0);

  // Numbers kept as text: nearly every value reads as a number.
  const numeric = [...counts].filter(([s]) => NUMBER_TEXT.test(s)).reduce((t, [, k]) => t + k, 0);
  if (numeric >= total * 0.95 && counts.size > 12) {
    const bad = [...counts].filter(([s]) => !NUMBER_TEXT.test(s));
    issues.push({
      kind: "numbers-as-text",
      weight: bad.length ? 2 : 1,
      column: name,
      count: bad.reduce((t, [, k]) => t + k, 0),
      rows: rowsOf((x) => bad.some(([s]) => s === x)),
      p: { others: bad.slice(0, 5).map(([s]) => s) },
    });
    return issues;
  }
  if (counts.size > 2000) return issues;

  // The same value written several ways.
  const byForm = new Map<string, [string, number][]>();
  for (const [s, k] of counts) {
    const f = normal(s);
    if (!f) continue;
    let l = byForm.get(f);
    if (!l) byForm.set(f, (l = []));
    l.push([s, k]);
  }
  const groups = [...byForm.values()].filter((l) => l.length > 1).map((l) => l.sort((a, b) => b[1] - a[1]));
  if (groups.length) {
    const odd = new Set(groups.flatMap((l) => l.slice(1).map(([s]) => s)));
    const count = groups.reduce((t, l) => t + l.slice(1).reduce((u, [, k]) => u + k, 0), 0);
    issues.push({
      kind: "text-variants",
      weight: 3,
      column: name,
      count,
      rows: rowsOf((x) => odd.has(x)),
      p: { groups: groups.sort((a, b) => b.slice(1).reduce((t, [, k]) => t + k, 0) - a.slice(1).reduce((t, [, k]) => t + k, 0)).slice(0, 5) },
      condition: `${q(name)} IN (${[...odd].slice(0, 50).map(lit).join(", ")})`,
    });
  }

  // Rare spellings near a common value: in columns of categories.
  if (counts.size <= 300) {
    const forms = [...byForm].map(([f, l]) => [f, l.reduce((t, [, k]) => t + k, 0), l[0][0]] as [string, number, string]);
    const rare = forms.filter(([f, k]) => k <= Math.max(3, total * 0.0005) && f.length >= 4);
    const found: [string, number, string, number][] = [];
    for (const [f, k, raw] of rare) {
      const near = forms
        .filter(([g, m]) => m >= k * 20 && g !== f && distance(f, g, 2) <= (f.length >= 8 ? 2 : 1))
        .sort((a, b) => b[1] - a[1])[0];
      if (near) found.push([raw, k, near[2], near[1]]);
    }
    if (found.length) {
      const set = new Set(found.map(([s]) => s));
      issues.push({
        kind: "misspelt",
        weight: 3,
        column: name,
        count: found.reduce((t, [, k]) => t + k, 0),
        rows: rowsOf((x) => set.has(x)),
        p: { pairs: found.slice(0, 5) },
        condition: `${q(name)} IN (${found.map(([s]) => lit(s)).join(", ")})`,
      });
    }
  }
  return issues;
}

/** Columns equal to another in every row, and columns with one value throughout. */
export function sameColumns(columns: { name: string; values: Float64Array }[]): Issue[] {
  const copies = new Map<string, string[]>();
  const issues: Issue[] = [];
  const hash = (v: Float64Array) => {
    let h = 0x811c9dc5;
    const step = Math.max(1, Math.floor(v.length / 5000));
    for (let i = 0; i < v.length; i += step) h = Math.imul(h ^ (Number.isNaN(v[i]) ? 7 : Math.round(v[i] * 1e6) | 0), 16777619);
    return h;
  };
  const seen = new Map<number, { name: string; values: Float64Array }[]>();
  for (const c of columns) {
    const v = c.values;
    let first = NaN;
    let one = true;
    let finite = 0;
    for (const x of v) {
      if (!Number.isFinite(x)) continue;
      finite++;
      if (Number.isNaN(first)) first = x;
      else if (x !== first) {
        one = false;
        break;
      }
    }
    if (one && finite >= v.length * 0.5 && finite > 0) {
      issues.push({ kind: "constant", weight: 1, column: c.name, count: finite, rows: [], p: { value: first } });
      continue;
    }
    // Columns mostly missing match each other in their missing values; they say nothing here.
    let filled = 0;
    for (const x of v) if (Number.isFinite(x)) filled++;
    if (filled < v.length * 0.5) continue;
    const h = hash(v);
    const same = (seen.get(h) ?? []).find((o) => o.values.every((x, i) => x === v[i] || (Number.isNaN(x) && Number.isNaN(v[i]))));
    if (same) copies.set(same.name, [...(copies.get(same.name) ?? []), c.name]);
    else seen.set(h, [...(seen.get(h) ?? []), c]);
  }
  // One issue per set of copies.
  for (const [first, others] of copies) {
    issues.push({ kind: "identical", weight: 2, column: others[0], count: columns[0]?.values.length ?? 0, rows: [], p: { other: first, others } });
  }
  return issues;
}

/** Dates often used for "unknown": 1900-01-01, 9999-12-31 and the like, far from the others. */
const PLACEHOLDERS = ["1800-01-01", "1899-12-30", "1899-12-31", "1900-01-01", "1901-01-01", "1970-01-01", "2099-12-31", "2100-01-01", "2999-12-31", "9999-12-31"].map(
  (d) => Date.parse(d) / 86_400_000,
);

export function placeholderDates(name: string, dtype: string, v: Float64Array, span: [number, number] | null): { issues: Issue[]; masked: Set<number> } {
  const masked = new Set<number>();
  const day = placeholderOf(dtype, span);
  if (!day) return { issues: [], masked };
  const counts = new Map<number, number>();
  const rows = new Map<number, number[]>();
  for (let i = 0; i < v.length; i++) {
    const d = day(v[i]);
    if (d === null) continue;
    counts.set(d, (counts.get(d) ?? 0) + 1);
    const r = rows.get(d) ?? [];
    if (r.length < 50) rows.set(d, [...r, i]);
    masked.add(i);
  }
  return { issues: [...counts].map(([d, k]) => placeholderIssue(name, dtype, d, k, rows.get(d) ?? [])), masked };
}

/** For a column of dates or times: the placeholder day a value stands for (far outside `span`), else null. */
export function placeholderOf(dtype: string, span: [number, number] | null): ((x: number) => number | null) | null {
  if (!/^DATE|^TIMESTAMP/i.test(dtype)) return null;
  const toDay = /^TIMESTAMP/i.test(dtype) ? (x: number) => Math.floor(x / 86_400) : (x: number) => x;
  const lo = span ? toDay(span[0]) : -Infinity;
  const hi = span ? toDay(span[1]) : Infinity;
  return (x) => {
    const d = toDay(x);
    return PLACEHOLDERS.includes(d) && (d < lo - 366 || d > hi + 366) ? d : null;
  };
}

export function placeholderIssue(name: string, dtype: string, d: number, count: number, rows: number[]): Issue {
  return {
    kind: "placeholder-date",
    weight: 3,
    column: name,
    count,
    rows,
    p: { date: iso(d) },
    condition: /^TIMESTAMP/i.test(dtype) ? `CAST(${q(name)} AS DATE) = DATE '${iso(d)}'` : `${q(name)} = DATE '${iso(d)}'`,
  };
}

/** Rows in time order, grouped into periods: each distinct time, or equal runs of rows when there are many. */
function periodsOf(t: Float64Array, span: [number, number] | null): { order: Int32Array; bins: [number, number][]; starts: number[] } {
  const idx: number[] = [];
  for (let i = 0; i < t.length; i++) if (Number.isFinite(t[i]) && (!span || (t[i] >= span[0] && t[i] <= span[1]))) idx.push(i);
  const order = Int32Array.from(idx).sort((a, b) => t[a] - t[b]);
  const bins: [number, number][] = [];
  const starts: number[] = [];
  const distinct: number[] = [];
  for (let k = 0; k < order.length; k++) if (k === 0 || t[order[k]] !== t[order[k - 1]]) distinct.push(k);
  if (distinct.length <= 600) {
    for (let j = 0; j < distinct.length; j++) {
      bins.push([distinct[j], j + 1 < distinct.length ? distinct[j + 1] : order.length]);
      starts.push(t[order[distinct[j]]]);
    }
  } else {
    // About 300 runs of rows, each starting at a new time.
    const per = Math.ceil(order.length / 300);
    let a = 0;
    while (a < order.length) {
      let b = Math.min(order.length, a + per);
      while (b < order.length && t[order[b]] === t[order[b - 1]]) b++;
      bins.push([a, b]);
      starts.push(t[order[a]]);
      a = b;
    }
  }
  return { order, bins, starts };
}

/** A column missing in every row for a stretch of time, while filled elsewhere; or missing nearly everywhere. */
export function missingStretches(columns: { name: string; values: Float64Array }[], time: { name: string; dtype: string; values: Float64Array } | null, span: [number, number] | null): Issue[] {
  const issues: Issue[] = [];
  const mostly: [string, number][] = [];
  const n = columns[0]?.values.length ?? 0;
  const p = time ? periodsOf(time.values, span) : null;
  for (const { name, values: v } of columns) {
    let missing = 0;
    for (const x of v) if (Number.isNaN(x)) missing++;
    if (!missing) continue;
    if (p && p.bins.length >= 10) {
      const share = p.bins.map(([a, b]) => {
        let m = 0;
        for (let k = a; k < b; k++) if (Number.isNaN(v[p.order[k]])) m++;
        return m / (b - a);
      });
      // The longest run of periods missing in every row.
      let best: [number, number] | null = null;
      for (let j = 0; j < share.length; ) {
        if (share[j] < 0.98) {
          j++;
          continue;
        }
        let e = j;
        while (e < share.length && share[e] >= 0.98) e++;
        if (!best || e - j > best[1] - best[0]) best = [j, e];
        j = e;
      }
      if (best) {
        const [a, b] = best;
        const outside = share.filter((_, j) => j < a || j >= b);
        const filled = outside.length ? 1 - outside.reduce((s, x) => s + x, 0) / outside.length : 0;
        if (b - a >= Math.max(3, share.length * 0.01) && filled >= 0.5) {
          const from = p.starts[a];
          const last = b < p.starts.length ? p.starts[b] : null;
          let rows = 0;
          for (let j = a; j < b; j++) rows += p.bins[j][1] - p.bins[j][0];
          const lit2 = (x: number) => timeLiteral(x, time!.dtype);
          issues.push({
            kind: "missing-stretch",
            weight: 2,
            column: name,
            count: rows,
            rows: Array.from(p.order.slice(p.bins[a][0], Math.min(p.bins[a][0] + 50, p.bins[b - 1][1]))),
            p: { from, to: p.starts[b - 1], time: time!.name, dtype: time!.dtype, before: a === 0, after: b === share.length },
            condition: `${q(name)} IS NULL AND ${q(time!.name)} >= ${lit2(from)}${last !== null ? ` AND ${q(time!.name)} < ${lit2(last)}` : ""}`,
          });
          continue;
        }
      }
    }
    if (missing >= n * 0.9) mostly.push([name, missing / n]);
  }
  // Mostly missing columns: one issue for them all.
  if (mostly.length === 1) {
    const [name, share] = mostly[0];
    issues.push({ kind: "mostly-missing", weight: 1, column: name, count: Math.round(share * n), rows: [], p: { share, columns: [name] }, condition: `${q(name)} IS NULL` });
  } else if (mostly.length > 1) {
    issues.push({ kind: "mostly-missing", weight: 1, count: mostly.length, rows: [], p: { columns: mostly.map(([c]) => c), share: Math.min(...mostly.map(([, s]) => s)) } });
  }
  return issues;
}

/** A panel's periods with far fewer rows than usual, and entities with periods missing inside their span. */
export function coverage(shape: Shape, entity: Float64Array | null, time: { name: string; dtype: string; values: Float64Array } | null): Issue[] {
  if (shape.kind !== "panel" || !time || !entity || !shape.frequency || shape.frequency === "irregular") return [];
  const t = time.values;
  const span = shape.span;
  // Only a panel that mostly fills its grid of entities by periods: where each
  // entity is seen on some periods only (options on their expiry dates, say),
  // a period without it is not a gap.
  if (shape.balanced !== null && shape.balanced < 0.2 && shape.frequency === "regular") return [];
  const per = new Map<number, number>();
  for (let i = 0; i < t.length; i++) if (Number.isFinite(t[i]) && (!span || (t[i] >= span[0] && t[i] <= span[1]))) per.set(t[i], (per.get(t[i]) ?? 0) + 1);
  const times = [...per.keys()].sort((a, b) => a - b);
  const issues: Issue[] = [];
  // Periods missing inside entities' spans, counted first: when they outnumber a
  // quarter of the rows, the grid is sparse by design, and neither check applies.
  const index = new Map(times.map((x, j) => [x, j]));
  const seen = new Map<number, Set<number>>();
  for (let i = 0; i < t.length; i++) {
    const j = index.get(t[i]);
    if (j === undefined || Number.isNaN(entity[i])) continue;
    let s = seen.get(entity[i]);
    if (!s) seen.set(entity[i], (s = new Set()));
    s.add(j);
  }
  let holes = 0;
  let withHoles = 0;
  // How many entities are present at each period: between their first and last.
  const alive = new Float64Array(times.length + 1);
  for (const s of seen.values()) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const j of s) (lo = Math.min(lo, j), hi = Math.max(hi, j));
    if (hi - lo + 1 > s.size) (holes += hi - lo + 1 - s.size, withHoles++);
    alive[lo]++;
    alive[hi + 1]--;
  }
  for (let j = 1; j < times.length; j++) alive[j] += alive[j - 1];
  if (holes > t.length * 0.25) return [];
  // Thin periods: far fewer rows than the entities present then, so a panel
  // that grows or shrinks over time is not thin at its small end. Not counting
  // the first and last few periods, where panels often start and end.
  const edge = Math.max(1, Math.floor(times.length * 0.02));
  const thin = times.filter((x, j) => j >= edge && j < times.length - edge && alive[j] >= 20 && per.get(x)! < alive[j] * 0.5);
  if (thin.length && thin.length <= times.length * 0.2) {
    const set = new Set(thin);
    const expected = new Map(times.map((x, j) => [x, alive[j]]));
    issues.push({
      kind: "thin-periods",
      weight: 2,
      column: time.name,
      count: thin.reduce((s, x) => s + per.get(x)!, 0),
      rows: firstRows((i) => set.has(t[i]), t.length),
      p: { periods: thin.slice(0, 6).map((x) => [x, per.get(x)!, expected.get(x)!]), more: Math.max(0, thin.length - 6), entity: shape.entity, frequency: shape.frequency, dtype: time.dtype },
      condition: `${q(time.name)} IN (${thin.slice(0, 50).map((x) => timeLiteral(x, time.dtype)).join(", ")})`,
    });
  }
  if (withHoles) issues.push({ kind: "gaps", weight: 1, column: shape.entity!, count: holes, rows: [], p: { entities: withHoles, of: seen.size, frequency: shape.frequency } });
  return issues;
}

/**
 * A level that changes for good from some time: in time order, the column's
 * typical value (on a log scale for positive amounts) steps up or down
 * between neighbouring stretches far more than it moves from one stretch to
 * the next anywhere else, and stays there.
 */
export function levelShifts(columns: { name: string; values: Float64Array }[], time: { name: string; dtype: string; values: Float64Array }, span: [number, number] | null, entity: Float64Array | null): Issue[] {
  const p = periodsOf(time.values, span);
  if (p.bins.length < 20) return [];
  const issues: Issue[] = [];
  for (const { name, values: v } of columns) {
    let pos = 0;
    let fin = 0;
    for (let i = 0; i < v.length; i += Math.max(1, Math.floor(v.length / 5000))) if (Number.isFinite(v[i])) (fin++, v[i] > 0 && pos++);
    if (!fin || pos / fin < 0.99) continue;
    // Each period's median of log values, as a change from each entity's own median when rows are grouped.
    const centre = new Map<number, number>();
    if (entity) {
      const byE = new Map<number, number[]>();
      for (let i = 0; i < v.length; i++) if (v[i] > 0 && !Number.isNaN(entity[i])) (byE.get(entity[i]) ?? byE.set(entity[i], []).get(entity[i])!).push(Math.log(v[i]));
      for (const [e, l] of byE) centre.set(e, l.sort((a, b) => a - b)[Math.floor(l.length / 2)]);
    }
    const med = p.bins.map(([a, b]) => {
      const xs: number[] = [];
      for (let k = a; k < b; k++) {
        const i = p.order[k];
        if (v[i] > 0) xs.push(Math.log(v[i]) - (entity ? (centre.get(entity[i]) ?? 0) : 0));
      }
      xs.sort((x, y) => x - y);
      return xs.length ? xs[Math.floor(xs.length / 2)] : NaN;
    });
    const ok = med.map((x, j) => [x, j] as [number, number]).filter(([x]) => Number.isFinite(x));
    if (ok.length < 20) continue;
    const m = ok.map(([x]) => x);
    const steps = m.slice(1).map((x, j) => Math.abs(x - m[j])).sort((a, b) => a - b);
    const noise = Math.max(steps[Math.floor(steps.length / 2)] * 1.4826, 0.01);
    const w = Math.max(3, Math.min(8, Math.floor(m.length / 8)));
    const window = (a: number, b: number) => [...m.slice(a, b)].sort((x, y) => x - y)[Math.floor((b - a) / 2)];
    let best = { k: -1, jump: 0, score: 0 };
    for (let k = w; k <= m.length - w; k++) {
      const jump = window(k, k + w) - window(k - w, k);
      const score = Math.abs(jump) / noise;
      if (score > best.score) best = { k, jump, score };
    }
    if (best.k < 0 || best.score < 15 || Math.abs(best.jump) < Math.log(3)) continue;
    // It lasts: the whole stretch after differs from the whole stretch before by most of the jump.
    const before = window(0, best.k);
    const after = window(best.k, m.length);
    if (Math.abs(after - before) < Math.abs(best.jump) * 0.6) continue;
    const ratio = Math.exp(after - before);
    const p10 = Math.round(Math.log10(ratio));
    const shift = p10 !== 0 && Math.abs(Math.log10(ratio) - p10) < 0.15 ? 10 ** p10 : null;
    const bin = ok[best.k][1];
    const from = p.starts[bin];
    const rows: number[] = [];
    for (let k = p.bins[bin][0]; k < p.bins[bin][1] && rows.length < 50; k++) rows.push(p.order[k]);
    // Rows from that time on, as the condition picks them out.
    let count = 0;
    for (const x of time.values) if (x >= from) count++;
    issues.push({
      kind: "level-shift",
      weight: shift ? 3 : 2,
      column: name,
      count,
      rows,
      p: { from, ratio, shift, time: time.name, dtype: time.dtype },
      condition: `${q(time.name)} >= ${timeLiteral(from, time.dtype)}`,
    });
  }
  return issues;
}

export type { Frequency };
