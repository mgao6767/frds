// The whole analysis of a dataset: unusual values, unusual observations,
// repeated keys and repeated rows, and where they gather (which columns,
// which entities).
//
// Values are compared with their column, or within groups of rows that share
// a key: one column such as a firm identifier, or a combination such as firm
// and year. Groups too small to compare with (under MIN_GROUP rows) fall
// back to the column. With a time column, each group's rows are also read in
// time order, for one-period spikes.
//
// An observation is unusual when several of its values are past their
// columns' own extremes together (each perhaps not enough alone), or when an
// Isolation Forest isolates it far faster than the dataset's other rows. Both
// have cut-offs measured on synthetic panels with and without planted errors
// (bench/analyse.ts), so a clean dataset can come back with little or
// nothing.

import { forestScores } from "./atypical.ts";
import { extremes, groupRows, median, prefer, scoreCells, type ColumnCalib, type Finding, type Input } from "./cells.ts";

export type Level = "fewer" | "balanced" | "more";

/** Value scores above this are listed, by level (1 is a column's own extremes). */
export const VALUE_CUT: Record<Level, number> = { fewer: 5, balanced: 3, more: 2 };
/** A row's summed evidence above this lists it, by level. */
export const ROW_CUT: Record<Level, number> = { fewer: 6, balanced: 4, more: 3 };
/** A forest lift above this lists a row, by level (see `lift`). */
export const FOREST_CUT: Record<Level, number> = { fewer: 3, balanced: 2.6, more: 2.2 };

/** Groups with fewer rows than this are compared with the whole column. */
export const MIN_GROUP = 5;

/** A column that may group rows or order them: an identifier, a code, a date. */
export interface KeyColumn {
  name: string;
  dtype: string;
  /** Numbers, or codes for text (see `labels`); NaN where missing. */
  values: Float64Array;
  /** For text columns, the text of each code. */
  labels?: string[];
}

export interface Options {
  /** Key columns whose combined values group rows; empty for the whole column. */
  within: string[];
  /** A column putting each group's rows in order, for spikes and repeated keys. */
  time: string | null;
  level: Level;
  /**
   * Whether every column of the dataset is among those given, so rows equal
   * in them are equal in full (default true). Repeated rows are not looked
   * for otherwise.
   */
  wholeRows?: boolean;
  /** Columns that should pick out one row when rows are not grouped, such as a firm's identifier. */
  key?: string[];
  /** Whether rows in time order form series, for spikes (default true): not for events at irregular times. */
  spikes?: boolean;
  /** Columns scored against a calibration from rows looked at before (see `ScoreOptions.calib`). */
  calib?: Map<string, ColumnCalib>;
  /** Filled with each column's calibration from these rows. */
  calibOut?: Map<string, ColumnCalib>;
  /** Whether to look for values out of line with the columns they move with (default true). */
  pairs?: boolean;
}

export interface ValueFinding extends Finding {
  /** The row's group, as an index into `groups`, or -1. */
  group: number;
}

export interface Observation {
  row: number;
  /** How strongly it stands out: 1 is the cut-off; larger is stronger. */
  strength: number;
  /** Its values past their columns' own extremes, most unusual first. */
  cells: { column: string; value: number; score: number }[];
  /** The forest's lift, when the forest sets it apart. */
  lift: number | null;
  /** The variables the forest says set it apart, with their shares. */
  because: { column: string; value: number; share: number }[];
  group: number;
}

export interface Repeats {
  /** The columns whose values repeat; empty for whole rows. */
  key: string[];
  /** How many distinct values (or rows) occur more than once. */
  sets: number;
  /** Rows involved. */
  rows: number;
  /** A few sets of rows that repeat, as row numbers. */
  examples: number[][];
}

export interface Analysis {
  rows: number;
  checked: string[];
  /** How the rows were grouped. */
  grouping: { within: string[]; groups: number; typical: number; ungrouped: number } | null;
  values: ValueFinding[];
  /** Unusual values in all (`values` may be cut short). */
  valuesTotal: number;
  /** Observations, once the forest has run (null before). */
  observations: Observation[] | null;
  /** Rows scored by the forest, from the start. */
  forestRows: number;
  repeatedKeys: Repeats | null;
  repeatedRows: Repeats | null;
  /** Unusual values per column, most first. */
  byColumn: { column: string; values: number; worst: number }[];
  /** Groups with the most findings, with their labels. */
  byGroup: { group: number; label: string; values: number; observations: number; rows: number }[];
  /** Each group's label, by index (only those referred to). */
  groupLabels: Record<number, string>;
}

/** Group codes from one or more key columns: NaN where a key is missing or the group is too small. */
export function groupCodes(keys: KeyColumn[], n: number): { codes: Float64Array; firstRow: number[]; sizes: number[] } {
  const codes = new Float64Array(n).fill(NaN);
  const firstRow: number[] = [];
  const sizes: number[] = [];
  if (keys.length === 0) return { codes, firstRow, sizes };
  const ids = new Map<string | number, number>();
  for (let i = 0; i < n; i++) {
    let k: string | number;
    if (keys.length === 1) {
      k = keys[0].values[i];
      if (Number.isNaN(k)) continue;
    } else {
      let parts = "";
      let missing = false;
      for (const c of keys) {
        const x = c.values[i];
        if (Number.isNaN(x)) {
          missing = true;
          break;
        }
        parts += x + "|";
      }
      if (missing) continue;
      k = parts;
    }
    let id = ids.get(k);
    if (id === undefined) {
      id = sizes.length;
      ids.set(k, id);
      sizes.push(0);
      firstRow.push(i);
    }
    sizes[id]++;
    codes[i] = id;
  }
  return { codes, firstRow, sizes };
}

/** A key's value as people read it. */
export function keyText(k: KeyColumn, row: number): string {
  const x = k.values[row];
  if (Number.isNaN(x)) return "—";
  if (k.labels) return k.labels[x] ?? "—";
  if (/^DATE$/i.test(k.dtype)) return new Date(x * 86_400_000).toISOString().slice(0, 10);
  if (/^TIMESTAMP/i.test(k.dtype)) return new Date(x * 1000).toISOString().replace("T", " ").replace(/\.000Z$|Z$/, "");
  return String(x);
}

/** Sets of rows whose values in `cols` are all equal, by a hash checked value by value. */
export function repeats(cols: Float64Array[], n: number, limit: number): Repeats & { member: Uint8Array } {
  const member = new Uint8Array(n);
  const buckets = new Map<number, number[]>();
  const bits = cols.map((c) => new Uint32Array(c.buffer, c.byteOffset, c.length * 2));
  for (let i = 0; i < n; i++) {
    let h = 0x811c9dc5;
    let any = false;
    for (const b of bits) {
      const lo = b[2 * i];
      const hi = b[2 * i + 1];
      // NaN is stored many ways: treat every NaN alike.
      const nan = (hi & 0x7ff00000) === 0x7ff00000 && ((hi & 0xfffff) !== 0 || lo !== 0);
      h = Math.imul(h ^ (nan ? 0x7ff80000 : lo), 16777619);
      h = Math.imul(h ^ (nan ? 0 : hi), 16777619);
      if (!nan) any = true;
    }
    if (!any) continue;
    let list = buckets.get(h);
    if (!list) buckets.set(h, (list = []));
    list.push(i);
  }
  const same = (a: number, b: number) => cols.every((c) => c[a] === c[b] || (Number.isNaN(c[a]) && Number.isNaN(c[b])));
  let sets = 0;
  let rows = 0;
  const examples: number[][] = [];
  for (const list of buckets.values()) {
    if (list.length < 2) continue;
    // Usually one set per bucket; split it if the hash collided.
    const left = [...list];
    while (left.length > 1) {
      const head = left.shift()!;
      const set = [head];
      for (let j = left.length - 1; j >= 0; j--) if (same(head, left[j])) set.push(...left.splice(j, 1));
      if (set.length < 2) continue;
      set.sort((a, b) => a - b);
      sets++;
      rows += set.length;
      for (const r of set) member[r] = 1;
      if (examples.length < limit) examples.push(set.slice(0, 5));
    }
  }
  return { key: [], sets, rows, examples, member };
}

/** The first part: values, repeats and where they gather. Fast. */
type Internal = Analysis & {
  groupCodes: Float64Array | null;
  rowCells: Map<number, Finding[]>;
  /** Each checked column's group of related columns. */
  cluster: Map<string, number>;
  firstRow: number[];
  within: KeyColumn[];
};

export function analyseValues(columns: Input[], keys: KeyColumn[], opts: Options): Internal {
  const n = columns[0]?.values.length ?? keys[0]?.values.length ?? 0;
  const byName = new Map(keys.map((k) => [k.name, k]));
  const within = opts.within.map((w) => byName.get(w)).filter((k): k is KeyColumn => !!k);
  const time = opts.time ? (byName.get(opts.time) ?? columns.find((c) => c.name === opts.time) ?? null) : null;

  // Groups, keeping those large enough to compare with.
  let codes: Float64Array | null = null;
  let grouping: Analysis["grouping"] = null;
  let firstRow: number[] = [];
  if (within.length) {
    const g = groupCodes(within, n);
    firstRow = g.firstRow;
    let ungrouped = 0;
    for (let i = 0; i < n; i++) {
      const id = g.codes[i];
      if (Number.isNaN(id) || g.sizes[id] < MIN_GROUP) {
        g.codes[i] = NaN;
        ungrouped++;
      }
    }
    const big = g.sizes.filter((s) => s >= MIN_GROUP).sort((a, b) => a - b);
    grouping = { within: within.map((k) => k.name), groups: big.length, typical: big.length ? big[Math.floor(big.length / 2)] : 0, ungrouped };
    codes = g.codes;
  }

  // Each group's rows (or all rows) in time order: only where that is one
  // series, its times (nearly) all different. Rows of many firms sorted by
  // date are not a series, and their neighbours say nothing of each other.
  let order: Int32Array[] | null = null;
  if (time && (opts.spikes ?? true)) {
    const t = time.values;
    const parts = codes ? groupRows(codes, MIN_GROUP) : [Int32Array.from({ length: n }, (_, i) => i)];
    order = parts
      .map((g) => g.filter((i) => Number.isFinite(t[i])).sort((a, b) => t[a] - t[b]))
      .filter((g) => {
        let same = 0;
        for (let k = 1; k < g.length; k++) if (t[g[k]] === t[g[k - 1]]) same++;
        return same <= g.length * 0.05;
      });
  }

  const cut = VALUE_CUT[opts.level];
  const { cells: own, checked } = scoreCells(columns, codes, { floor: 1, order, calib: opts.calib, out: opts.calibOut });
  // A value out of line with the columns it moves with, kept where it says
  // more than the value's own checks.
  const best = new Map<string, Finding>();
  for (const f of own) best.set(`${f.row}|${f.column}`, f);
  const used = columns.filter((c) => checked.includes(c.name));
  const pairs = opts.pairs ?? true;
  const scaled = pairs ? scaleColumns(used, codes) : [];
  if (pairs) {
    for (const f of pairCells(used, codes, 1, scaled)) {
      const k = `${f.row}|${f.column}`;
      const had = best.get(k);
      best.set(k, prefer(had, f));
    }
  }
  const cells = [...best.values()];
  const cluster = pairs ? columnClusters(used, codes, scaled) : new Map<string, number>();

  // Evidence per row: its values past their columns' own extremes.
  const rowCells = new Map<number, Finding[]>();
  for (const f of cells) {
    let list = rowCells.get(f.row);
    if (!list) rowCells.set(f.row, (list = []));
    list.push(f);
  }

  const values: ValueFinding[] = cells
    .filter((f) => f.score > cut)
    .sort((a, b) => b.score - a.score)
    .map((f) => ({ ...f, group: codes && !Number.isNaN(codes[f.row]) ? codes[f.row] : -1 }));

  // Repeated keys: the group key and time together should be unique.
  let repeatedKeys: Repeats | null = null;
  // The key that should pick out one row: the group and the time, or, with no group, the dataset's own key.
  const ownKey = !within.length && opts.key?.length ? opts.key.map((k) => byName.get(k)).filter((k): k is KeyColumn => !!k) : [];
  if ((within.length && time) || (ownKey.length && ownKey.length === opts.key!.length)) {
    const parts = ownKey.length ? ownKey : within.some((k) => k.name === time!.name) ? within : [...within, time!];
    const r = repeats(parts.map((k) => k.values), n, 20);
    repeatedKeys = { key: parts.map((k) => k.name), sets: r.sets, rows: r.rows, examples: r.examples };
  }
  let repeatedRows: Repeats | null = null;
  if (opts.wholeRows ?? true) {
    const whole = repeats([...columns.map((c) => c.values), ...keys.map((k) => k.values)], n, 20);
    repeatedRows = { key: [], sets: whole.sets, rows: whole.rows, examples: whole.examples };
  }

  const byColumnMap = new Map<string, { values: number; worst: number }>();
  for (const f of values) {
    const c = byColumnMap.get(f.column) ?? { values: 0, worst: 0 };
    c.values++;
    c.worst = Math.max(c.worst, f.score);
    byColumnMap.set(f.column, c);
  }
  const byColumn = [...byColumnMap].map(([column, c]) => ({ column, ...c })).sort((a, b) => b.values - a.values || b.worst - a.worst);

  const analysis: Internal = {
    rows: n,
    checked,
    grouping,
    values,
    valuesTotal: values.length,
    observations: null,
    forestRows: 0,
    repeatedKeys,
    repeatedRows,
    byColumn,
    byGroup: [],
    groupLabels: {},
    groupCodes: codes,
    rowCells,
    cluster,
    firstRow,
    within,
  };
  rollUpGroups(analysis);
  return analysis;
}

/** The forest's lift: how far a score is above the dataset's median, in units of the gap to its 99th percentile. */
export function lift(scores: Float64Array, scored: number): Float64Array {
  const s = scores.subarray(0, scored).filter((x) => Number.isFinite(x)).sort();
  const med = s[Math.floor(s.length / 2)];
  const q99 = s[Math.floor(s.length * 0.99)];
  const unit = q99 - med || 1e-9;
  return Float64Array.from(scores, (x) => (x - med) / unit);
}

/** The second part: unusual observations, from the values' evidence and the forest. */
export function analyseObservations(first: Analysis, columns: Input[], opts: Options): Analysis {
  const a = first as Internal;
  const codes = a.groupCodes;
  const measured = columns.filter((c) => a.checked.includes(c.name));
  const forest = forestScores(measured, codes);
  const lifts = forest ? lift(forest.scores, forest.scored) : null;
  const rowCut = ROW_CUT[opts.level];
  const forestCut = FOREST_CUT[opts.level];
  const strength = new Map<number, number>();
  // Related columns move together: a firm whose price jumped has a jumped
  // market value too. Each group of related columns counts once, by its
  // strongest value; a row needs two groups or more.
  for (const [row, fs] of a.rowCells) {
    if (fs.length < 2) continue;
    const top = new Map<number, number>();
    for (const f of fs) {
      const c = a.cluster.get(f.column) ?? -1;
      // A value out of line with its partner is evidence of its own.
      const k = f.reason.kind === "pair" ? 1000 + (a.cluster.get(f.column) ?? 0) : c;
      top.set(k, Math.max(top.get(k) ?? 0, f.score));
    }
    if (top.size < 2) continue;
    let evidence = 0;
    for (const v of top.values()) evidence += v;
    if (evidence > rowCut) strength.set(row, evidence / rowCut);
  }
  if (lifts && forest) {
    for (let i = 0; i < forest.scored; i++) {
      if (lifts[i] > forestCut) strength.set(i, Math.max(strength.get(i) ?? 0, lifts[i] / forestCut));
    }
  }
  const observations: Observation[] = [...strength]
    .sort((x, y) => y[1] - x[1])
    .slice(0, 500)
    .map(([row, st]) => {
      const fs = (a.rowCells.get(row) ?? []).slice().sort((x, y) => y.score - x.score);
      const isForest = !!(lifts && lifts[row] > forestCut);
      return {
        row,
        strength: st,
        cells: fs.map((f) => ({ column: f.column, value: f.value, score: f.score })),
        lift: isForest ? lifts![row] : null,
        because: isForest ? forest!.explain(row) : [],
        group: codes && !Number.isNaN(codes[row]) ? codes[row] : -1,
      };
    });
  a.observations = observations;
  a.forestRows = forest?.scored ?? 0;
  rollUpGroups(a);
  return a;
}

function rollUpGroups(a: Internal) {
  if (!a.groupCodes) return;
  const counts = new Map<number, { values: number; observations: number }>();
  for (const f of a.values) {
    if (f.group < 0) continue;
    const c = counts.get(f.group) ?? { values: 0, observations: 0 };
    c.values++;
    counts.set(f.group, c);
  }
  for (const o of a.observations ?? []) {
    if (o.group < 0) continue;
    const c = counts.get(o.group) ?? { values: 0, observations: 0 };
    c.observations++;
    counts.set(o.group, c);
  }
  const sizes = new Map<number, number>();
  for (const id of a.groupCodes) if (!Number.isNaN(id)) sizes.set(id, (sizes.get(id) ?? 0) + 1);
  const label = (g: number) => a.within.map((k) => keyText(k, a.firstRow[g])).join(" · ");
  a.byGroup = [...counts]
    .map(([group, c]) => ({ group, label: label(group), ...c, rows: sizes.get(group) ?? 0 }))
    .sort((x, y) => y.values + y.observations - (x.values + x.observations))
    .slice(0, 100);
  const labels: Record<number, string> = {};
  for (const f of a.values.slice(0, 2000)) if (f.group >= 0) labels[f.group] ??= label(f.group);
  for (const o of a.observations ?? []) if (o.group >= 0) labels[o.group] ??= label(o.group);
  for (const g of a.byGroup) labels[g.group] = g.label;
  a.groupLabels = labels;
}

/** The analysis without the worker's internals, to send to the window. */
export function forWindow(a: Analysis, limit = 2000): Analysis {
  return {
    rows: a.rows,
    checked: a.checked,
    grouping: a.grouping,
    values: a.values.slice(0, limit),
    valuesTotal: a.valuesTotal,
    observations: a.observations,
    forestRows: a.forestRows,
    repeatedKeys: a.repeatedKeys,
    repeatedRows: a.repeatedRows,
    byColumn: a.byColumn,
    byGroup: a.byGroup,
    groupLabels: a.groupLabels,
  };
}

/**
 * Values out of line with a column they usually move with. Each column is
 * put on a log scale if its values are positive amounts, measured from its
 * entity's median (or the column's) in units of its spread; for each pair
 * of columns correlated at least 0.9 on that scale, a row's distance from
 * the pair's usual line is scored against the pair's own extremes. When a
 * row is out of line in several pairs, the column common to them is blamed;
 * with one pair, the column further from its own usual value.
 */
/** A column on the log scale if it holds positive amounts, with each row's entity median (or the column's). */
export interface Scaled {
  logged: boolean;
  u: Float64Array;
  centre: Float64Array;
  /** The spread of `u - centre`, robustly. */
  spread: number;
}

/** Each column scaled once, for the out-of-line check and for finding related columns. */
export function scaleColumns(columns: Input[], codes: Float64Array | null): Scaled[] {
  const n = columns[0]?.values.length ?? 0;
  const groups = codes ? groupRows(codes, MIN_GROUP) : [Int32Array.from({ length: n }, (_, i) => i)];
  const step = Math.max(1, Math.floor(n / 20_000));
  const buf = new Float64Array(Math.max(0, ...groups.map((g) => g.length)));
  return columns.map(({ values: v }) => {
    let pos = 0;
    let fin = 0;
    for (let i = 0; i < n; i += step) if (Number.isFinite(v[i])) (fin++, v[i] > 0 && pos++);
    const logged = fin > 0 && pos / fin > 0.999;
    const u = logged ? Float64Array.from(v, (x) => (x > 0 ? Math.log(x) : NaN)) : v;
    const centre = new Float64Array(n).fill(NaN);
    for (const g of groups) {
      let k = 0;
      for (const i of g) if (Number.isFinite(u[i])) buf[k++] = u[i];
      if (k < 3) continue;
      const m = median(buf.subarray(0, k).sort());
      for (const i of g) centre[i] = m;
    }
    const d: number[] = [];
    for (let i = 0; i < n; i += step) {
      const x = Math.abs(u[i] - centre[i]);
      if (Number.isFinite(x)) d.push(x);
    }
    const spread = median(Float64Array.from(d).sort()) * 1.4826 || 1;
    return { logged, u, centre, spread };
  });
}

export function pairCells(columns: Input[], codes: Float64Array | null, floor: number, scaled = scaleColumns(columns, codes)): Finding[] {
  const n = columns[0]?.values.length ?? 0;
  if (n < 50 || columns.length < 2) return [];
  const z = scaled.map((s) => Float64Array.from(s.u, (x, i) => (x - s.centre[i]) / s.spread));
  const centre = scaled.map((s) => s.centre);
  const spread = scaled.map((s) => s.spread);
  const logged = scaled.map((s) => s.logged);
  // Correlations on a sample of rows.
  const step = Math.max(1, Math.floor(n / 20_000));
  const pairs: [number, number, number][] = [];
  for (let a = 0; a < z.length; a++) {
    for (let b = a + 1; b < z.length; b++) {
      let sxy = 0;
      let sxx = 0;
      let syy = 0;
      let k = 0;
      for (let i = 0; i < n; i += step) {
        const x = z[a][i];
        const y = z[b][i];
        if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > 10 || Math.abs(y) > 10) continue;
        sxy += x * y;
        sxx += x * x;
        syy += y * y;
        k++;
      }
      const r = sxy / Math.sqrt(sxx * syy);
      if (k >= 30 && Math.abs(r) >= 0.9 && Math.abs(r) < 0.99999) pairs.push([a, b, r]);
    }
  }
  pairs.sort((x, y) => Math.abs(y[2]) - Math.abs(x[2]));
  // For each row, each column's out-of-line pairs: how many, and the strongest.
  const out = new Map<number, { hits: Map<number, { score: number; other: number; slope: number; pairs: number }> }>();
  for (const [a, b, r] of pairs.slice(0, 20)) {
    // The line of a on b and of b on a, each in its own spread's units.
    const e = new Float64Array(n);
    for (let i = 0; i < n; i++) e[i] = z[a][i] - r * z[b][i];
    const se = median(e.filter((x) => Number.isFinite(x)).map(Math.abs).sort()) * 1.4826 || 1;
    const d = Float64Array.from(e, (x) => Math.abs(x) / se);
    const q = extremes(d);
    for (let i = 0; i < n; i++) {
      const sc = d[i] / q;
      if (!(sc > floor)) continue;
      let row = out.get(i);
      if (!row) out.set(i, (row = { hits: new Map() }));
      for (const [col, other] of [[a, b], [b, a]] as const) {
        const had = row.hits.get(col);
        if (!had) row.hits.set(col, { score: sc, other, slope: r, pairs: 1 });
        else {
          had.pairs++;
          if (sc > had.score) Object.assign(had, { score: sc, other, slope: r });
        }
      }
    }
  }
  const findings: Finding[] = [];
  for (const [row, { hits }] of out) {
    // The column in the most out-of-line pairs; on a tie, the one further
    // from its own usual value. Its score is its strongest pair's: a column
    // with many partners is not more unusual for having them.
    let blame = -1;
    let bestKey = -Infinity;
    for (const [col, h] of hits) {
      const key = h.pairs * 1e6 + Math.abs(z[col][row]);
      if (key > bestKey) {
        bestKey = key;
        blame = col;
      }
    }
    const h = hits.get(blame)!;
    const zhat = h.slope * z[h.other][row];
    const u = centre[blame][row] + spread[blame] * zhat;
    const expected = logged[blame] ? Math.exp(u) : u;
    findings.push({
      row,
      column: columns[blame].name,
      value: columns[blame].values[row],
      score: h.score,
      reason: { kind: "pair", other: columns[h.other].name, expected },
    });
  }
  return findings;
}

/**
 * Groups of related columns: those correlated at least 0.6 in size, on the
 * log scale for positive amounts, either across the whole column or within
 * groups of rows. Returns each column's group.
 */
export function columnClusters(columns: Input[], codes: Float64Array | null, prepared = scaleColumns(columns, codes)): Map<string, number> {
  const n = columns[0]?.values.length ?? 0;
  const parent = columns.map((_, i) => i);
  const find = (i: number): number => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  const step = Math.max(1, Math.floor(n / 20_000));
  const rows: number[] = [];
  for (let i = 0; i < n; i += step) rows.push(i);
  const scaled = (centreOf: (u: Float64Array, j: number) => Float64Array) =>
    prepared.map(({ u }, j) => {
      const c = centreOf(u, j);
      const z = Float64Array.from(rows, (i) => u[i] - c[i]);
      const d = z.filter((x) => Number.isFinite(x)).map(Math.abs).sort();
      const sd = median(d) * 1.4826 || 1;
      return z.map((x) => x / sd);
    });
  const whole = (u: Float64Array) => {
    const m = median(Float64Array.from(rows, (i) => u[i]).filter((x) => Number.isFinite(x)).sort());
    return new Float64Array(u.length).fill(m);
  };
  const inGroup = (_: Float64Array, j: number) => prepared[j].centre;
  for (const zs of codes ? [scaled(whole), scaled(inGroup)] : [scaled(whole)]) {
    for (let a = 0; a < zs.length; a++) {
      for (let b = a + 1; b < zs.length; b++) {
        let sxy = 0;
        let sxx = 0;
        let syy = 0;
        let k = 0;
        for (let i = 0; i < rows.length; i++) {
          const x = zs[a][i];
          const y = zs[b][i];
          if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > 10 || Math.abs(y) > 10) continue;
          sxy += x * y;
          sxx += x * x;
          syy += y * y;
          k++;
        }
        if (k >= 30 && Math.abs(sxy / Math.sqrt(sxx * syy)) >= 0.6) parent[find(a)] = find(b);
      }
    }
  }
  return new Map(columns.map((c, i) => [c.name, find(i)]));
}
