// What a dataset is, before it is checked: what each column holds, and the
// shape of the whole (one row per firm, a daily series, a panel, a log of
// events), worked out from the values rather than assumed.

export type Role =
  /** A measurement: checked for its size. */
  | "measure"
  /** Whole numbers taking a handful of values: answers on a scale, flags, codes. */
  | "code"
  /** Picks out an entity or a row: permno, gvkey, a respondent's number. */
  | "id"
  /** Dates, times, or years. */
  | "time"
  /** Text taking a limited set of values: categories. */
  | "category"
  /** Other text: names, descriptions. */
  | "text";

export interface InColumn {
  name: string;
  dtype: string;
  /** Numbers (dates as days since 1970, times as seconds), when the column is numeric. */
  numbers?: Float64Array;
  /** Text, when the column is text. */
  texts?: (string | null)[];
}

export interface Planned {
  name: string;
  dtype: string;
  role: Role;
  /** Distinct values, as counted on a sample. */
  distinct: number;
}

export type Kind = "panel" | "series" | "events" | "cross-section" | "table";
export type Frequency = "day" | "week" | "month" | "quarter" | "year" | "regular" | "irregular";

export interface Shape {
  kind: Kind;
  rows: number;
  /** The column naming each entity (firm, customer), if any. */
  entity: string | null;
  entities: number;
  /** The column ordering rows in time, if any. */
  time: string | null;
  /** Whether `time` holds days (dates), seconds (timestamps) or years. */
  timeUnit: "day" | "second" | "year" | "number" | null;
  frequency: Frequency | null;
  /** The first and last time, in `timeUnit`. */
  span: [number, number] | null;
  periods: number;
  /** The fewest columns that pick out one row, or null when none do. */
  key: string[] | null;
  /** How many rows share their key with another, for that key or the best tried. */
  keyRepeats: number;
  /** Share of entities observed in every period, for a panel. */
  balanced: number | null;
  /** Columns of whole numbers on a scale, such as survey answers. */
  codes: number;
}

const ID_NAME =
  /^(permno|permco|gvkey|cusip\d*|ncusip|ticker|tic|cik|isin|sedol|ric|iid|lpermno|lpermco|id|.*_id|.*id$|firm|firmid|company|conm|code|respondent|resp|caseid|case|household|hhid|pid|person|subject|patient|account|customer|store|county|fips|zip|zipcode)$/i;
const CODE_NAME = /^(sic\w*|naics\w*|exchcd|shrcd|siccd|hsiccd|exch\w*|state|country|industry|sector|region|currency|gender|sex|race|educ\w*|status|type|class|grade|rating)$/i;
const TIME_NAME = /^(date|datadate|month|ym|yyyymm|yyyymmdd|year|fyear|fyr|yr|period|quarter|qtr|time|t|week|day|ts|timestamp|datetime)$/i;

export const COUNT_NAME = /count|depth|num|number|nobs|qty|quantity|contrib|dealers|members|employees|children|kids|visits|times|days|years|n$|^n_/i;

/** Values that stand for "missing" in many surveys and older datasets. */
export const SENTINELS = new Set([-1, -8, -9, -88, -99, -888, -999, -8888, -9999, -99999, 98, 99, 998, 999, 9998, 9999, 99999, 999999, 9999999]);

function sample(n: number, most = 20_000): number[] {
  const step = Math.max(1, Math.floor(n / most));
  const out: number[] = [];
  for (let i = 0; i < n; i += step) out.push(i);
  return out;
}

/** Distinct values of a sample, ignoring missing ones (and, for numbers, codes for missing). */
function distinctOf(c: InColumn, rows: number[]): number {
  const seen = new Set<number | string>();
  for (const i of rows) {
    const x = c.numbers ? c.numbers[i] : c.texts![i];
    if (x === null || (typeof x === "number" && (!Number.isFinite(x) || SENTINELS.has(x)))) continue;
    seen.add(x);
  }
  return seen.size;
}

function isWhole(v: Float64Array, rows: number[]): boolean {
  for (const i of rows) if (Number.isFinite(v[i]) && !Number.isInteger(v[i])) return false;
  return true;
}

/** What each column holds. */
export function roles(columns: InColumn[], n: number): Planned[] {
  const rows = sample(n);
  return columns.map((c) => {
    const distinct = distinctOf(c, rows);
    const finite = rows.length;
    let role: Role;
    if (/^(DATE|TIMESTAMP.*)$/i.test(c.dtype)) role = "time";
    else if (c.texts) {
      if (ID_NAME.test(c.name) && !CODE_NAME.test(c.name)) role = "id";
      else if (distinct <= Math.max(60, finite * 0.02) || CODE_NAME.test(c.name)) role = "category";
      else role = "text";
    } else if (c.numbers) {
      const whole = isWhole(c.numbers, rows);
      const v = c.numbers;
      const lo = Math.min(...rows.map((i) => v[i]).filter((x) => Number.isFinite(x) && !SENTINELS.has(x)));
      const hi = Math.max(...rows.map((i) => v[i]).filter((x) => Number.isFinite(x) && !SENTINELS.has(x)));
      // Years, yyyymm, yyyymmdd, or whole numbers counting days or months (as Stata and SAS store dates), by name.
      if (whole && TIME_NAME.test(c.name) && hi > lo) role = "time";
      else if (whole && ID_NAME.test(c.name)) role = "id";
      else if (whole && CODE_NAME.test(c.name)) role = "code";
      // A handful of whole values is a code (answers, flags), unless the name says it counts something.
      else if (whole && distinct <= 12 && finite > 100 && !COUNT_NAME.test(c.name)) role = "code";
      // A whole number on (nearly) every row that never repeats, such as a row number.
      else if (whole && distinct >= finite * 0.98 && finite > 100 && !/amount|value|price|size|sales|assets|income|cap|vol/i.test(c.name)) role = "id";
      else role = "measure";
    } else role = "measure";
    return { name: c.name, dtype: c.dtype, role, distinct };
  });
}

/** Rows sharing their values in `cols` with another row. */
export function repeatedRows(cols: (Float64Array | (string | null)[])[], n: number): number {
  if (!cols.length) return n;
  const seen = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    let k = "";
    for (const c of cols) k += String(c[i]) + "\u0001";
    seen.set(k, (seen.get(k) ?? 0) + 1);
  }
  let rep = 0;
  for (const c of seen.values()) if (c > 1) rep += c;
  return rep;
}

/** Days, seconds or years, from a time column's type and values. */
function unitOf(c: InColumn): Shape["timeUnit"] {
  if (/^DATE$/i.test(c.dtype)) return "day";
  if (/^TIMESTAMP/i.test(c.dtype)) return "second";
  const v = c.numbers;
  if (!v) return null;
  const x = v.find((y) => Number.isFinite(y));
  if (x === undefined) return null;
  if (x >= 1800 && x <= 2200) return "year";
  return "number";
}

function frequencyOf(gaps: number[], unit: Shape["timeUnit"]): Frequency {
  if (!gaps.length) return "irregular";
  const g = gaps.sort((a, b) => a - b)[Math.floor(gaps.length / 2)];
  const days = unit === "second" ? g / 86_400 : unit === "year" ? g * 365 : unit === "number" ? NaN : g;

  // Regular when most gaps are near the typical one.
  const near = gaps.filter((x) => Math.abs(x - g) <= Math.max(g * 0.15, unit === "day" ? 3 : 0)).length / gaps.length;
  if (near < 0.6) return "irregular";
  if (days >= 0.9 && days <= 1.5) return "day";
  if (days >= 6 && days <= 8) return "week";
  if (days >= 27 && days <= 32) return "month";
  if (days >= 88 && days <= 93) return "quarter";
  if (days >= 360 && days <= 370) return "year";
  // Steps of a regular size in a column counting periods (days or months since some date).
  if (unit === "number") return "regular";
  return "irregular";
}

/** The dataset's shape, from its columns and their roles. */
export function shapeOf(columns: InColumn[], planned: Planned[], n: number, guessEntity: (cands: { name: string; keys: Float64Array }[]) => string | null): Shape {
  const by = new Map(columns.map((c) => [c.name, c]));
  const role = new Map(planned.map((p) => [p.name, p.role]));
  const values = (name: string) => (by.get(name)!.numbers ?? by.get(name)!.texts!) as Float64Array | (string | null)[];
  const codes = planned.filter((p) => p.role === "code").length;

  // Time: a date column, else a year-like or named one; the one with most distinct values.
  const times = planned.filter((p) => p.role === "time").sort((a, b) => b.distinct - a.distinct);
  const time = times[0]?.name ?? null;

  // Entity: an identifier whose values repeat on several rows each.
  const ids = planned.filter((p) => p.role === "id");
  const asCodes = (name: string) => {
    const c = by.get(name)!;
    if (c.numbers) return c.numbers;
    const m = new Map<string, number>();
    return Float64Array.from(c.texts!, (s) => (s === null ? NaN : (m.get(s) ?? m.set(s, m.size).get(s)!)));
  };
  const entity = guessEntity(ids.map((p) => ({ name: p.name, keys: asCodes(p.name) })));

  // The fewest columns that pick out one row, trying the likely ones first.
  const tries: string[][] = [];
  const unique = ids.filter((p) => p.distinct >= sample(n).length * 0.98).map((p) => [p.name]);
  if (entity && time) tries.push([entity, time]);
  if (time && !entity) tries.push([time]);
  tries.push(...unique);
  if (entity) tries.push([entity]);
  let key: string[] | null = null;
  let keyRepeats = n;
  for (const t of tries) {
    const rep = repeatedRows(t.map(values), n);
    if (rep < keyRepeats) keyRepeats = rep;
    if (rep === 0) {
      key = t;
      break;
    }
    if (rep <= n * 0.005 && !key) key = t; // all but a few: the key, with a few repeats to report
  }
  if (!key) {
    // Add codes and categories to the best start until rows are picked out.
    const extra = planned.filter((p) => (p.role === "code" || p.role === "category" || p.role === "time") && p.name !== entity && p.name !== time).map((p) => p.name);
    let base = entity && time ? [entity, time] : entity ? [entity] : time ? [time] : [];
    for (let k = 0; k < 2 && !key && base.length; k++) {
      let best: { cols: string[]; rep: number } | null = null;
      for (const e of extra.filter((x) => !base.includes(x))) {
        const cols = [...base, e];
        const rep = repeatedRows(cols.map(values), n);
        if (!best || rep < best.rep) best = { cols, rep };
      }
      if (!best) break;
      keyRepeats = Math.min(keyRepeats, best.rep);
      if (best.rep <= n * 0.005) key = best.cols;
      base = best.cols;
    }
  }

  // Time's unit, span and frequency.
  let timeUnit: Shape["timeUnit"] = null;
  let span: [number, number] | null = null;
  let frequency: Frequency | null = null;
  let periods = 0;
  let balanced: number | null = null;
  let entities = 0;
  if (entity) entities = new Set(values(entity) as ArrayLike<unknown> as unknown[]).size;
  if (time) {
    const tc = by.get(time)!;
    timeUnit = unitOf(tc);
    const t = tc.numbers!;
    const sorted = Float64Array.from(t).filter((x) => Number.isFinite(x)).sort();
    // The span of most rows, so that a placeholder date does not stretch it.
    if (sorted.length) span = [sorted[Math.floor(sorted.length * 0.001)], sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.999))]];
    // Periods within the span: far-off dates (errors) are not periods.
    const distinctTimes = [...new Set(sorted)].filter((x) => !span || (x >= span[0] && x <= span[1]));
    periods = distinctTimes.length;
    // Gaps between an entity's successive times (or the series').
    const gaps: number[] = [];
    if (entity) {
      const e = asCodes(entity);
      const byE = new Map<number, number[]>();
      for (const i of sample(n, 200_000)) {
        if (!Number.isFinite(t[i]) || Number.isNaN(e[i])) continue;
        let l = byE.get(e[i]);
        if (!l) byE.set(e[i], (l = []));
        l.push(t[i]);
      }
      let full = 0;
      for (const l of byE.values()) {
        l.sort((a, b) => a - b);
        for (let k = 1; k < l.length && gaps.length < 50_000; k++) if (l[k] > l[k - 1]) gaps.push(l[k] - l[k - 1]);
        if (new Set(l.filter((x) => !span || (x >= span[0] && x <= span[1]))).size >= periods * 0.98) full++;
      }
      balanced = byE.size ? full / byE.size : null;
    } else {
      for (let k = 1; k < distinctTimes.length && gaps.length < 50_000; k++) gaps.push(distinctTimes[k] - distinctTimes[k - 1]);
    }
    frequency = frequencyOf(gaps, timeUnit);
  }

  let kind: Kind;
  if (time && entity) kind = key && key.length === 2 && key[0] === entity && key[1] === time ? "panel" : "events";
  else if (time) kind = key && key[0] === time && key.length === 1 ? "series" : "events";
  else if (key || entity) kind = "cross-section";
  else kind = "table";
  if (kind === "events" && frequency !== "irregular" && key && entity && time && key.includes(time)) kind = "panel";
  if (kind === "panel" && entity && role.get(entity) !== "id") kind = "events";
  // Times at no regular step are events, even when no two rows share one.
  if (kind === "panel" && frequency === "irregular") kind = "events";

  return { kind, rows: n, entity, entities, time, timeUnit, frequency, span, periods, key, keyRepeats, balanced, codes };
}
