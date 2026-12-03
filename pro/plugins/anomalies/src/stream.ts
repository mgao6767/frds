// Checking every row of a file too large to hold at once, a chunk at a time.
//
// What each check counts as unusual is settled first, on rows read from
// across the file (the sample the quick check uses): each column's middle,
// spread and cut-offs, which values would be codes for missing, which columns
// are continuous, and whether each entity's rows lie together. Every chunk is
// then judged by that one standard, so the counts do not grow with the number
// of chunks or change with their size. Checks that only count (codes for
// missing, values at a bound, answers off their scale, spellings, placeholder
// dates, constant and empty columns) count exactly across the file.
//
// Where an entity's rows lie together, chunks are cut where the entity
// changes, and the unfinished entity is carried into the next chunk: values
// are compared with their own entity's, spikes found in its series, and keys
// and rows repeated within it, as if the file were held whole. Where they do
// not, the whole file gets the checks against each column, and the checks
// within an entity come from the sample. Rows that don't fit across columns,
// values out of line with a column they move with, and patterns over time
// come from the sample either way, and say so.

import { analyseValues, repeats, VALUE_CUT, type Analysis, type Level, type Options, type Repeats, type ValueFinding } from "./analyse.ts";
import { quantile, type ColumnCalib } from "./cells.ts";
import { atEdge, boundsTogether, NUMBER_TEXT, offScaleFrom, placeholderIssue, placeholderOf, q, textChecksFrom, type Issue } from "./checks.ts";
import { examineValues, finish, keyOf, type Data, type Examined, type Plan } from "./examine.ts";
import { SENTINELS, type InColumn } from "./plan.ts";

export type StreamOptions = Options & { exclude: string[] };

interface CodeInfo {
  low: number;
  high: number;
  /** Values that would be codes for missing in this column, wherever they turn up. */
  candidates: Set<number>;
}

export interface Calibration {
  cells: Map<string, ColumnCalib>;
  codes: Map<string, CodeInfo>;
  /** Measurements whose values seldom repeat: a value recurring at an end is a bound. */
  continuous: Set<string>;
  /** Whether each entity's rows lie together in the file. */
  contiguous: boolean;
}

/** Issues the whole file cannot give in one pass: taken from the sample, and marked so. */
const FROM_SAMPLE = new Set(["identical", "missing-stretch", "thin-periods", "gaps", "level-shift"]);

/** Most rows kept as examples of one value. */
const EXAMPLES = 50;

/** Settle what each check counts as unusual, from the rows already read. */
export function calibrate(d: Data, plan: Plan, opts: StreamOptions): Calibration {
  const role = new Map(plan.roles.map((r) => [r.name, r.role]));
  const used = (name: string) => !opts.exclude.includes(name);
  const cells = new Map<string, ColumnCalib>();
  examineValues(d, plan, { ...opts, calibOut: cells, pairs: false });

  const codes = new Map<string, CodeInfo>();
  const continuous = new Set<string>();
  for (const c of d.columns) {
    if (!c.numbers || !used(c.name)) continue;
    const r = role.get(c.name);
    if (r !== "measure" && r !== "code") continue;
    let whole = true;
    let negative = false;
    const others: number[] = [];
    for (const x of c.numbers) {
      if (!Number.isFinite(x)) continue;
      if (whole && !Number.isInteger(x)) whole = false;
      if (SENTINELS.has(x)) continue;
      others.push(x);
      if (x < 0) negative = true;
    }
    if (others.length >= 10) {
      const sorted = Float64Array.from(others).sort();
      const low = quantile(sorted, 0.001);
      const high = quantile(sorted, 0.999);
      const range = Math.max(high - low, 1e-9);
      // As `missingCodes` decides, but for every code that could turn up.
      const candidates = new Set(
        [...SENTINELS].filter(
          (s) => (whole || Math.abs(s) >= 999) && (s < low - 0.1 * range || s > high + 0.1 * range || (s < 0 && low >= 0)) && !(s < 0 && negative),
        ),
      );
      codes.set(c.name, { low, high, candidates });
    }
    if (r === "measure" && others.length >= 200) {
      const distinct = new Set(others.map((x) => (x === 0 ? 0 : Number(x.toPrecision(7))))).size;
      if (distinct >= others.length * 0.9) continuous.add(c.name);
    }
  }

  // An entity's rows lie together when it changes about as often as there
  // are entities (a few more where the sample was read in blocks).
  let contiguous = false;
  const entity = opts.within.length === 1 ? d.columns.find((c) => c.name === opts.within[0]) : undefined;
  if (entity) {
    const same = sameAsBefore(entity);
    let runs = 0;
    const distinct = new Set<number | string | null>();
    for (let i = 0; i < d.rows; i++) {
      if (i === 0 || !same(i)) runs++;
      distinct.add(entity.numbers ? entity.numbers[i] : entity.texts![i]);
    }
    contiguous = runs <= distinct.size * 1.01 + 16;
  }
  return { cells, codes, continuous, contiguous };
}

/** Whether row `i` of a column holds the same as the row before. */
function sameAsBefore(c: InColumn): (i: number) => boolean {
  if (c.numbers) {
    const v = c.numbers;
    return (i) => v[i] === v[i - 1] || (Number.isNaN(v[i]) && Number.isNaN(v[i - 1]));
  }
  const t = c.texts!;
  return (i) => t[i] === t[i - 1];
}

/** Rows `a..b` of a column, as a column of their own. */
function slice(c: InColumn, a: number, b: number): InColumn {
  return c.numbers ? { ...c, numbers: c.numbers.slice(a, b) } : { ...c, texts: c.texts!.slice(a, b) };
}

/** Two columns' rows one after the other. */
function join(a: InColumn, b: InColumn): InColumn {
  if (a.numbers && b.numbers) {
    const v = new Float64Array(a.numbers.length + b.numbers.length);
    v.set(a.numbers, 0);
    v.set(b.numbers, a.numbers.length);
    return { ...b, numbers: v };
  }
  return { ...b, texts: [...(a.texts ?? []), ...(b.texts ?? [])] };
}

/** How often each value occurs, with the first rows holding it; given up past `most` values. */
class Tally<K> {
  counts = new Map<K, number>();
  rows = new Map<K, number[]>();
  full = false;
  private most: number;
  private examples: number;
  constructor(most: number, examples: number) {
    this.most = most;
    this.examples = examples;
  }
  add(k: K, row: number) {
    if (this.full) return;
    const had = this.counts.get(k);
    if (had === undefined && this.counts.size >= this.most) {
      this.full = true;
      this.counts.clear();
      this.rows.clear();
      return;
    }
    this.counts.set(k, (had ?? 0) + 1);
    const r = this.rows.get(k);
    if (!r) this.rows.set(k, [row]);
    else if (r.length < this.examples) r.push(row);
  }
  /** The first rows holding any value `keep` keeps. */
  rowsOf(keep: (k: K) => boolean): number[] {
    const out: number[] = [];
    for (const [k, r] of this.rows) if (keep(k)) out.push(...r);
    return out.sort((a, b) => a - b).slice(0, EXAMPLES);
  }
}

/** A column's lowest or highest value so far, with how many rows hold it. */
interface End {
  value: number;
  count: number;
  rows: number[];
}

function atEnd(e: End | null, x: number, row: number, low: boolean): End {
  if (!e || (low ? x < e.value : x > e.value)) {
    // A new end, unless the old one is the same bound stored a little apart.
    if (e && atEdge(x, e.value)) return { value: x, count: e.count + 1, rows: e.rows.length < EXAMPLES ? [...e.rows, row] : e.rows };
    return { value: x, count: 1, rows: [row] };
  }
  if (atEdge(x, e.value)) {
    e.count++;
    if (e.rows.length < EXAMPLES) e.rows.push(row);
  }
  return e;
}

interface Numbers {
  finite: number;
  missing: number;
  min: number;
  max: number;
  low: End | null;
  high: End | null;
}

/** Repeats added up across chunks, with examples in the file's rows. */
function addRepeats(had: Repeats | null, r: Repeats, start: number): Repeats {
  const base = had ?? { key: r.key, sets: 0, rows: 0, examples: [] };
  return {
    key: r.key,
    sets: base.sets + r.sets,
    rows: base.rows + r.rows,
    examples: [...base.examples, ...r.examples.map((s) => s.map((i) => i + start))].slice(0, 20),
  };
}

export class Stream {
  private role: Map<string, string>;
  private carry: { columns: InColumn[]; start: number } | null = null;
  /** The file's row of the next chunk's first row. */
  private next = 0;
  /** Rows taken in so far. */
  done = 0;
  private findings: ValueFinding[] = [];
  private codes = new Map<string, Tally<number>>();
  private numbers = new Map<string, Numbers>();
  private scales = new Map<string, Tally<number>>();
  private texts = new Map<string, Tally<string>>();
  /** Per text column: how many values read as numbers, and the others, for numbers kept as text however many values there are. */
  private numberText = new Map<string, { numbers: number; total: number; others: Tally<string> }>();
  private dates = new Map<string, Tally<number>>();
  private repeatedKeys: Repeats | null = null;
  private repeatedRows: Repeats | null = null;

  private plan: Plan;
  private opts: StreamOptions;
  readonly cal: Calibration;

  constructor(plan: Plan, opts: StreamOptions, cal: Calibration) {
    this.plan = plan;
    this.opts = opts;
    this.cal = cal;
    this.role = new Map(plan.roles.map((r) => [r.name, r.role]));
  }

  private used(name: string) {
    return !this.opts.exclude.includes(name);
  }

  /** Take in the next chunk of rows; `last` for the file's last. */
  add(columns: InColumn[], rows: number, last: boolean) {
    let cols = columns;
    let start = this.next;
    this.next += rows;
    if (this.carry) {
      const had = new Map(this.carry.columns.map((c) => [c.name, c]));
      cols = cols.map((c) => (had.has(c.name) ? join(had.get(c.name)!, c) : c));
      start = this.carry.start;
      this.carry = null;
    }
    const n = cols[0] ? (cols[0].numbers?.length ?? cols[0].texts!.length) : 0;
    // Cut where the entity last changes, and keep its rows for the next chunk.
    let cut = n;
    const entity = this.cal.contiguous ? cols.find((c) => c.name === this.opts.within[0]) : undefined;
    if (entity && !last && n > 1) {
      const same = sameAsBefore(entity);
      let i = n - 1;
      while (i > 0 && same(i)) i--;
      // One entity filling the whole chunk is judged as it is, not carried for ever.
      if (i > 0) cut = i;
    }
    if (cut < n) {
      this.carry = { columns: cols.map((c) => slice(c, cut, n)), start: start + cut };
      cols = cols.map((c) => slice(c, 0, cut));
    }
    if (cut > 0) this.take(cols, cut, start);
    this.done = this.next - (this.carry ? n - cut : 0);
  }

  /** The file is read through: judge the rows carried over. */
  flush() {
    if (!this.carry) return;
    const { columns, start } = this.carry;
    this.carry = null;
    const n = columns[0] ? (columns[0].numbers?.length ?? columns[0].texts!.length) : 0;
    if (n) this.take(columns, n, start);
    this.done = this.next;
  }

  private take(cols: InColumn[], n: number, start: number) {
    const masked = new Map<string, Float64Array>();
    for (const c of cols) {
      if (!this.used(c.name)) continue;
      const r = this.role.get(c.name);
      if (c.numbers && (r === "measure" || r === "code")) {
        const codes = this.cal.codes.get(c.name)?.candidates;
        const tally = this.codes.get(c.name) ?? new Tally<number>(64, EXAMPLES);
        this.codes.set(c.name, tally);
        let v = c.numbers;
        if (codes?.size) {
          v = Float64Array.from(c.numbers);
          for (let i = 0; i < n; i++) {
            if (codes.has(v[i])) {
              tally.add(v[i], start + i);
              v[i] = NaN;
            }
          }
          masked.set(c.name, v);
        }
        const s = this.numbers.get(c.name) ?? { finite: 0, missing: 0, min: Infinity, max: -Infinity, low: null, high: null };
        const bounds = this.cal.continuous.has(c.name);
        for (let i = 0; i < n; i++) {
          const x = v[i];
          if (!Number.isFinite(x)) {
            if (Number.isNaN(c.numbers[i])) s.missing++;
            continue;
          }
          s.finite++;
          if (x < s.min) s.min = x;
          if (x > s.max) s.max = x;
          if (bounds) {
            s.low = atEnd(s.low, x, start + i, true);
            s.high = atEnd(s.high, x, start + i, false);
          }
        }
        this.numbers.set(c.name, s);
        if (r === "code") {
          const t = this.scales.get(c.name) ?? new Tally<number>(2000, 10);
          this.scales.set(c.name, t);
          for (let i = 0; i < n; i++) if (Number.isFinite(v[i])) t.add(v[i], start + i);
        }
      } else if (c.texts && (r === "category" || r === "text")) {
        const t = this.texts.get(c.name) ?? new Tally<string>(20000, 5);
        this.texts.set(c.name, t);
        const nt = this.numberText.get(c.name) ?? { numbers: 0, total: 0, others: new Tally<string>(2000, 5) };
        this.numberText.set(c.name, nt);
        for (let i = 0; i < n; i++) {
          const x = c.texts[i];
          if (x === null || x === "") continue;
          t.add(x, start + i);
          nt.total++;
          if (NUMBER_TEXT.test(x)) nt.numbers++;
          else nt.others.add(x, start + i);
        }
      } else if (c.numbers && r === "time") {
        const day = placeholderOf(c.dtype, c.name === this.plan.shape.time ? this.plan.shape.span : null);
        if (!day) continue;
        const t = this.dates.get(c.name) ?? new Tally<number>(64, EXAMPLES);
        this.dates.set(c.name, t);
        let v: Float64Array | null = null;
        for (let i = 0; i < n; i++) {
          const d = day(c.numbers[i]);
          if (d === null) continue;
          t.add(d, start + i);
          v ??= Float64Array.from(c.numbers);
          v[i] = NaN;
        }
        if (v) masked.set(c.name, v);
      }
    }
    const values = (c: InColumn) => masked.get(c.name) ?? c.numbers!;

    // Values, against the calibration.
    const checked = cols.filter((c) => c.numbers && this.cal.cells.has(c.name)).map((c) => ({ name: c.name, values: values(c) }));
    const contiguous = this.cal.contiguous;
    const within = contiguous ? this.opts.within : [];
    const labels = new Map<string, { codes: Float64Array; labels: string[] }>();
    const keys = cols
      .filter((c) => within.includes(c.name) || c.name === this.opts.time || ["id", "code", "category"].includes(this.role.get(c.name) ?? ""))
      .map((c) => keyOf(c.numbers ? { ...c, numbers: values(c) } : c, labels));
    const spikes = contiguous && !!this.plan.shape.frequency && this.plan.shape.frequency !== "irregular";
    const a = analyseValues(checked, keys, { ...this.opts, within, level: "more", spikes, key: undefined, wholeRows: false, calib: this.cal.cells, pairs: false });
    for (const f of a.values) this.findings.push({ ...f, row: f.row + start, group: -1 });
    if (contiguous && a.repeatedKeys) this.repeatedKeys = addRepeats(this.repeatedKeys, a.repeatedKeys, start);

    // Copies of whole rows: equal rows have the same entity, so lie in one chunk.
    if (contiguous) {
      const all = cols.map((c) => (c.numbers ? c.numbers : keyOf(c, labels).values));
      const r = repeats(all, n, 20);
      this.repeatedRows = addRepeats(this.repeatedRows, { key: [], sets: r.sets, rows: r.rows, examples: r.examples }, start);
    }
  }

  /**
   * What was found, at `level`: every row's checks, with the sample's for
   * what one pass cannot give (rows mapped to the file by `rowOf`).
   */
  result(sample: Examined, level: Level, rowOf: Float64Array | null, times: Set<string>): Examined {
    const map = (i: number) => (rowOf ? rowOf[i] : i);
    const total = this.next;
    const issues: Issue[] = [];
    for (const [name, t] of this.codes) {
      const info = this.cal.codes.get(name)!;
      for (const [s, k] of t.counts) {
        if (k < 3) continue;
        issues.push({ kind: "missing-code", weight: 3, column: name, count: k, rows: t.rows.get(s) ?? [], p: { value: s, low: info.low, high: info.high }, condition: `${q(name)} = ${s}` });
      }
    }
    const mostly: [string, number][] = [];
    for (const [name, s] of this.numbers) {
      if (s.finite > 0 && s.min === s.max && s.finite >= total * 0.5) {
        issues.push({ kind: "constant", weight: 1, column: name, count: s.finite, rows: [], p: { value: s.min } });
        continue;
      }
      if (s.missing >= total * 0.9) mostly.push([name, s.missing / total]);
      for (const [e, side] of [
        [s.low, "low"],
        [s.high, "high"],
      ] as const) {
        if (!e || e.count < 3) continue;
        const edge = Number(e.value.toPrecision(7));
        if (edge === 0) continue;
        issues.push({ kind: "at-bound", weight: Number.isInteger(edge) ? 1 : 2, column: name, count: e.count, rows: e.rows, p: { value: edge, side }, condition: `abs(${q(name)} - (${edge})) <= ${Math.abs(edge) * 1e-5}` });
      }
    }
    if (mostly.length === 1) {
      const [name, share] = mostly[0];
      issues.push({ kind: "mostly-missing", weight: 1, column: name, count: Math.round(share * total), rows: [], p: { share, columns: [name] }, condition: `${q(name)} IS NULL` });
    } else if (mostly.length > 1) {
      issues.push({ kind: "mostly-missing", weight: 1, count: mostly.length, rows: [], p: { columns: mostly.map(([c]) => c), share: Math.min(...mostly.map(([, s]) => s)) } });
    }
    for (const [name, t] of this.scales) if (!t.full) issues.push(...offScaleFrom(name, t.counts, (vs) => t.rowsOf((x) => vs.includes(x))));
    for (const [name, t] of this.texts) {
      if (!t.full) {
        issues.push(...textChecksFrom(name, t.counts, (keep) => t.rowsOf(keep)));
        continue;
      }
      // Too many values to keep each: still, numbers kept as text, as `textChecks` says it.
      const nt = this.numberText.get(name)!;
      if (nt.numbers >= nt.total * 0.95 && !nt.others.full) {
        const bad = [...nt.others.counts];
        issues.push({ kind: "numbers-as-text", weight: bad.length ? 2 : 1, column: name, count: bad.reduce((s, [, k]) => s + k, 0), rows: nt.others.rowsOf(() => true), p: { others: bad.slice(0, 5).map(([s]) => s) } });
      }
    }
    for (const [name, t] of this.dates) {
      const dtype = this.plan.roles.find((r) => r.name === name)?.dtype ?? "DATE";
      for (const [d, k] of t.counts) issues.push(placeholderIssue(name, dtype, d, k, t.rows.get(d) ?? []));
    }
    // From the sample: what one pass cannot give, said to be so.
    const fromSample = (i: Issue): Issue => ({ ...i, rows: i.rows.map(map), p: { ...i.p, scope: "sample" } });
    for (const i of sample.issues) {
      if (FROM_SAMPLE.has(i.kind) || (i.kind === "values" && i.p.reason === "pair")) issues.push(fromSample(i));
      if (!this.cal.contiguous && (i.kind === "repeated-keys" || i.kind === "repeated-rows")) issues.push(fromSample(i));
    }

    const cut = VALUE_CUT[level];
    const values = this.findings.filter((f) => f.score > cut).sort((a, b) => b.score - a.score);
    const byColumnMap = new Map<string, { values: number; worst: number }>();
    for (const f of values) {
      const c = byColumnMap.get(f.column) ?? { values: 0, worst: 0 };
      c.values++;
      c.worst = Math.max(c.worst, f.score);
      byColumnMap.set(f.column, c);
    }
    const analysis: Analysis = {
      rows: total,
      checked: [...this.cal.cells.keys()],
      grouping: sample.grouping,
      values,
      valuesTotal: values.length,
      observations: sample.observations && sample.observations.map((o) => ({ ...o, row: map(o.row), group: -1 })),
      forestRows: sample.forestRows,
      // Repeats within an entity are counted by finish below; elsewhere the sample's are among the issues.
      repeatedKeys: this.cal.contiguous ? this.repeatedKeys : null,
      repeatedRows: this.cal.contiguous ? this.repeatedRows : null,
      byColumn: [...byColumnMap].map(([column, c]) => ({ column, ...c })).sort((a, b) => b.values - a.values || b.worst - a.worst),
      byGroup: [],
      groupLabels: {},
    };
    const out = finish(analysis, boundsTogether(issues), times);
    // The rows that don't fit come from the sample.
    return { ...out, issues: out.issues.map((i) => (i.kind === "rows" ? { ...i, p: { ...i.p, scope: "sample" } } : i)) };
  }
}
