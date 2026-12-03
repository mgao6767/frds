// The whole examination of a dataset, as the worker runs it: what the
// dataset is (plan.ts), checks of whole columns (checks.ts), then values and
// rows (analyse.ts), all gathered into issues ranked by how likely each is a
// mistake.
//
// Codes for "missing" and placeholder dates are found first and treated as
// missing afterwards, so that 150 answers of -99 are one issue, not 150
// unusual values.

import { analyseObservations, analyseValues, forWindow, repeats, type Analysis, type KeyColumn, type Options, type ValueFinding } from "./analyse.ts";
import { guessGroup } from "./cells.ts";
import { atBound, atEdge, boundsTogether, coverage, levelShifts, missingCodes, missingStretches, offScale, placeholderDates, q, sameColumns, textChecks, type Issue } from "./checks.ts";
import { roles, shapeOf, type InColumn, type Planned, type Shape } from "./plan.ts";

export interface Data {
  rows: number;
  columns: InColumn[];
}

export interface Plan {
  roles: Planned[];
  shape: Shape;
}

export function planOf(d: Data): Plan {
  const r = roles(d.columns, d.rows);
  return { roles: r, shape: shapeOf(d.columns, r, d.rows, guessGroup) };
}

export interface Examined extends Analysis {
  issues: Issue[];
}

/** A column to group or order by, from any column read. */
export function keyOf(c: InColumn, labels: Map<string, { codes: Float64Array; labels: string[] }>): KeyColumn {
  if (c.numbers) return { name: c.name, dtype: c.dtype, values: c.numbers };
  let t = labels.get(c.name);
  if (!t) {
    const m = new Map<string, number>();
    const l: string[] = [];
    const codes = Float64Array.from(c.texts!, (s) => {
      if (s === null) return NaN;
      let k = m.get(s);
      if (k === undefined) (k = l.length), m.set(s, k), l.push(s);
      return k;
    });
    labels.set(c.name, (t = { codes, labels: l }));
  }
  return { name: c.name, dtype: c.dtype, values: t.codes, labels: t.labels };
}

/** The first part: column checks, values, repeats. Returns what the second part needs too. */
export function examineValues(d: Data, plan: Plan, opts: Options & { exclude: string[]; sampled?: boolean }, textLabels = new Map<string, { codes: Float64Array; labels: string[] }>()) {
  const role = new Map(plan.roles.map((p) => [p.name, p.role]));
  const by = new Map(d.columns.map((c) => [c.name, c]));
  const issues: Issue[] = [];
  const used = (name: string) => !opts.exclude.includes(name);

  // Codes for missing, and placeholder dates: issues, then missing for the rest.
  const masked = new Map<string, Float64Array>();
  for (const c of d.columns) {
    if (!c.numbers || !used(c.name)) continue;
    const r = role.get(c.name);
    let m: Set<number> | null = null;
    if (r === "measure" || r === "code") {
      const found = missingCodes(c.name, c.numbers);
      issues.push(...found.issues);
      m = found.masked;
      if (r === "measure") {
        // After the codes for missing are set aside: -99 is not a floor. The
        // values at a bound stay (they are numbers), but are not listed again
        // as values out of place (see finish).
        const rest = m.size ? Float64Array.from(c.numbers, (x, i) => (m!.has(i) ? NaN : x)) : c.numbers;
        issues.push(...atBound(c.name, rest).issues);
      }
    } else if (r === "time") {
      const found = placeholderDates(c.name, c.dtype, c.numbers, c.name === plan.shape.time ? plan.shape.span : null);
      issues.push(...found.issues);
      m = found.masked;
    }
    if (m && m.size) {
      const v = Float64Array.from(c.numbers);
      for (const i of m) v[i] = NaN;
      masked.set(c.name, v);
    }
  }
  const values = (c: InColumn) => masked.get(c.name) ?? c.numbers!;

  for (const c of d.columns) {
    if (!used(c.name)) continue;
    const r = role.get(c.name);
    if (r === "code" && c.numbers) issues.push(...offScale(c.name, values(c)));
    if ((r === "category" || r === "text") && c.texts) issues.push(...textChecks(c.name, c.texts));
  }
  const numeric = d.columns.filter((c) => c.numbers && used(c.name) && (role.get(c.name) === "measure" || role.get(c.name) === "code"));
  issues.push(...sameColumns(numeric.map((c) => ({ name: c.name, values: c.numbers! }))));

  const timeCol = opts.time ? by.get(opts.time) : undefined;
  const time = timeCol?.numbers ? { name: timeCol.name, dtype: timeCol.dtype, values: values(timeCol) } : null;
  const span = time && time.name === plan.shape.time ? plan.shape.span : null;
  const measured = d.columns.filter((c) => c.numbers && used(c.name) && role.get(c.name) === "measure");
  const entityCol = opts.within.length === 1 ? by.get(opts.within[0]) : undefined;
  const entity = entityCol ? keyOf(entityCol, textLabels).values : null;
  // Patterns over time need the rows in one run: not blocks sampled from across a file.
  const series = opts.sampled ? null : time;
  issues.push(...missingStretches(d.columns.filter((c) => c.numbers && used(c.name) && role.get(c.name) !== "id").map((c) => ({ name: c.name, values: c.numbers! })), series, span));
  if (series && opts.within.length === 1 && opts.within[0] === plan.shape.entity) issues.push(...coverage(plan.shape, entity, series));
  if (series) issues.push(...levelShifts(measured.map((c) => ({ name: c.name, values: values(c) })), series, span, entity));

  // Values: the measurements, and the time column (a date ninety years off is worth finding).
  const checked = measured.map((c) => ({ name: c.name, values: values(c) }));
  if (time && !checked.some((c) => c.name === time.name) && role.get(time.name) === "time") checked.push({ name: time.name, values: time.values });
  const keys = d.columns.filter((c) => opts.within.includes(c.name) || c.name === opts.time || role.get(c.name) === "id" || role.get(c.name) === "code" || role.get(c.name) === "category").map((c) => keyOf(c.numbers ? { ...c, numbers: values(c) } : c, textLabels));
  // Spikes only where time steps regularly: rows of events at irregular times are not a series.
  const spikes = !!plan.shape.frequency && plan.shape.frequency !== "irregular";
  const first = analyseValues(checked, keys, { ...opts, spikes, key: plan.shape.key ?? undefined, wholeRows: false });
  // Copies of whole rows: equal in every column read, whatever is checked or left out,
  // and only when every column of the dataset was read.
  if (opts.wholeRows ?? true) {
    const all = d.columns.map((c) => (c.numbers ? c.numbers : keyOf(c, textLabels).values));
    const r = repeats(all, d.rows, 20);
    first.repeatedRows = { key: [], sets: r.sets, rows: r.rows, examples: r.examples };
  }
  return { first, checked, issues: boundsTogether(issues), textLabels };
}

/** Issues made of value findings: one per column and kind of reason. */
export function valueIssues(values: ValueFinding[], times = new Set<string>()): Issue[] {
  const groups = new Map<string, ValueFinding[]>();
  for (const f of values) {
    const r = f.reason;
    const ratio = (r.kind === "group" || r.kind === "spike") && r.ratio !== null ? r.ratio : null;
    const k =
      r.kind === "sign" ? "sign" : ratio !== null ? "shift" : r.kind === "spike" ? "spike" : r.kind === "pair" ? `pair:${r.other}` : "far";
    const key = `${f.column}|${k}`;
    (groups.get(key) ?? groups.set(key, []).get(key)!).push(f);
  }
  const out: Issue[] = [];
  for (const [key, fs] of groups) {
    const [column, k] = key.split("|");
    const kind = k.split(":")[0] as "sign" | "shift" | "spike" | "pair" | "far";
    // Dates far from the rest are mistakes more often than measurements far out are.
    const weight: 1 | 2 | 3 = kind === "sign" || kind === "shift" || (kind === "far" && times.has(column)) ? 3 : kind === "far" ? (fs.length <= 20 ? 2 : 1) : 2;
    const filter: Record<string, unknown> = { column, kind };
    // A change of units: how many values at each power of ten, most first.
    const ratios = new Map<number, number>();
    if (kind === "shift") for (const f of fs) {
      const r = (f.reason as { ratio: number }).ratio;
      ratios.set(r, (ratios.get(r) ?? 0) + 1);
    }
    out.push({
      kind: "values",
      weight,
      column,
      count: fs.length,
      rows: fs.slice(0, 50).map((f) => f.row),
      p: { reason: kind, ratios: [...ratios].sort((a, b) => b[1] - a[1]), other: kind === "pair" ? k.slice(5) : null, top: fs[0] },
      condition: kind === "sign" ? `${q(column)} < 0` : undefined,
      drill: { tab: "values", filter },
    });
  }
  return out;
}

const rank = (a: Issue, b: Issue) => b.weight - a.weight || b.count - a.count;

/** Everything, for the window: the analysis cut short, and issues counted on the full lists. */
export function finish(a: Analysis, columnIssues: Issue[], times = new Set<string>()): Examined {
  // Values held at a bound are told as that, not as values out of place too.
  const bounds = columnIssues.filter((i) => i.kind === "at-bound");
  if (bounds.length) {
    const pairs: [string, number][] = bounds.flatMap((b) => (b.p.bounds as [string, number][] | undefined) ?? [[b.column!, b.p.value as number]]);
    const atOne = (f: ValueFinding) => pairs.some(([c, edge]) => c === f.column && atEdge(f.value, edge));
    const kept = a.values.filter((f) => !atOne(f));
    a = { ...a, values: kept, valuesTotal: a.valuesTotal - (a.values.length - kept.length) };
  }
  const issues = [...columnIssues, ...valueIssues(a.values, times)];
  // Keys repeated only because whole rows are: the copies say it all.
  const sameRows = (x: number[][], y: number[][]) => x.length === y.length && x.every((s, k) => s.join() === y[k].join());
  const keysAreCopies = !!a.repeatedKeys && !!a.repeatedRows && a.repeatedKeys.rows === a.repeatedRows.rows && sameRows(a.repeatedKeys.examples, a.repeatedRows.examples);
  if (a.repeatedKeys?.sets && !keysAreCopies) {
    const share = a.repeatedKeys.rows / Math.max(1, a.rows);
    issues.push({
      kind: "repeated-keys",
      weight: share > 0.2 ? 1 : 3,
      count: a.repeatedKeys.rows,
      rows: a.repeatedKeys.examples.flat().slice(0, 50),
      p: { key: a.repeatedKeys.key, sets: a.repeatedKeys.sets, share },
      drill: { tab: "repeats" },
    });
  }
  if (a.repeatedRows?.sets) {
    issues.push({ kind: "repeated-rows", weight: 3, count: a.repeatedRows.rows, rows: a.repeatedRows.examples.flat().slice(0, 50), p: { sets: a.repeatedRows.sets }, drill: { tab: "repeats" } });
  }
  if (a.observations?.length) {
    issues.push({ kind: "rows", weight: 2, count: a.observations.length, rows: a.observations.slice(0, 50).map((o) => o.row), p: {}, drill: { tab: "observations" } });
  }
  return { ...forWindow(a), issues: issues.sort(rank) };
}

export function examineAll(d: Data, plan: Plan, opts: Options & { exclude: string[] }): Examined {
  const { first, checked, issues } = examineValues(d, plan, opts);
  const done = analyseObservations(first, checked, opts);
  return finish(done, issues, new Set(plan.roles.filter((r) => r.role === "time").map((r) => r.name)));
}
