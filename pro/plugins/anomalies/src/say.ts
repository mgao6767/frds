// What the dataset is, and each issue, in words: English and Chinese.
// Numbers and values come already formatted.

import type { Frequency, IssueKind, NextKey } from "./types.ts";

export interface Say {
  // What the dataset is.
  panel(freq: Frequency, entities: string, entity: string, periods: string, span: string): string;
  balanced(entity: string, freq: Frequency, share: number | null): string;
  series(freq: Frequency, periods: string, span: string): string;
  events(rows: string, entities: string | null, entity: string | null, span: string): string;
  crossSection(rows: string, key: string): string;
  table(rows: string): string;
  key(key: string): string;
  noKey(repeats: string): string;
  codes(k: number): string;
  /** Several series under one entity, each compared with itself. */
  seriesWithin(entity: string, by: string): string;
  inRowsRead(read: string, total: string): string;
  everyRow(read: string): string;
  /** After every row, where an entity's rows are spread through the file rather than together. */
  spreadOut(within: string): string;
  rowsReadTag: string;
  rowsReadHint: string;

  // Issues.
  missingCode(count: string, value: string, column: string, low: string, high: string): string;
  missingCodeMany(count: string, value: string, k: string, columns: string): string;
  /** The issues only for context, folded under one line. */
  forContext(k: number): string;
  /** More issues of kinds already listed, folded under one line. */
  moreAlike(k: number): string;
  markFine: string;
  markFineHint: string;
  showAgain: string;
  markedFine(k: number): string;
  grewSince(k: number): string;
  atBound(count: string, value: string, column: string, low: boolean): string;
  atBoundMany(k: string, columns: string): string;
  offScale(count: string, values: string, column: string, low: string, high: string): string;
  textVariants(column: string, examples: string): string;
  variant(main: string, others: string): string;
  misspelt(column: string, examples: string): string;
  looksLike(rare: string, count: string, common: string): string;
  numbersAsText(column: string, others: string | null): string;
  identical(column: string, other: string): string;
  identicalMany(columns: string, other: string): string;
  mostlyMissingMany(k: string, columns: string, share: string): string;
  constant(column: string, value: string): string;
  placeholderDate(count: string, column: string, date: string): string;
  missingStretch(column: string, from: string, to: string, before: boolean, after: boolean): string;
  mostlyMissing(column: string, share: string): string;
  thinPeriods(list: string, entity: string, freq: Frequency): string;
  rowsOf(period: string, rows: string, of: string): string;
  fine: { lead(items: string[], sampled: boolean): string; oneRowPer(key: string): string; noCopies: string; noCodes: string; onScale: string; textConsistent: string; datesInRange: string; noDuplicateColumns: string; orders(orders: string, read: boolean): string };
  gaps(entities: string, of: string, entity: string, count: string, freq: Frequency): string;
  levelShift(column: string, from: string, ratio: string, units: boolean): string;
  valuesSign(count: string, column: string): string;
  /** Several columns named as one, where one sentence tells them all. */
  inColumns(k: string, columns: string): string;
  valuesShift(count: string, column: string, ratios: string): string;
  valuesSpike(count: string, column: string): string;
  valuesPair(count: string, column: string, other: string): string;
  valuesFar(count: string, column: string, group: string | null, isTime: boolean): string;
  /** Several columns standing out on the same rows. */
  valuesFarTogether(count: string, k: string, columns: string, group: string | null): string;
  rows(count: string, group: string | null): string;
  repeatedKeys(sets: string, key: string, rows: string): string;
  keyShared(share: string, key: string): string;
  repeatedRows(rows: string, sets: string): string;
  /** After copies among rows at irregular times, where many rows share a moment. */
  copiesAtOneMoment: string;
  /** Rows breaking an order between columns that holds in every other row. */
  order(count: string, orders: string, compared: string): string;
  /** A order between columns, lower then upper. */
  orderOf(lower: string, upper: string): string;
  carriedForward(count: string, column: string, least: string, runs: string, longest: string, series: string | null, entity: string | null, freq: Frequency): string;
  zerosLost(codes: string, column: string, length: string, examples: string, both: string | null): string;
  /** A code, and what it would be with its zeros. */
  padded(short: string, full: string): string;

  // What to do next.
  next: Record<NextKey, (column: string, value: string) => string>;
  copy: string;
  copied: string;
  /** What could not be checked, and why. */
  notChecked: { lead(items: string[]): string; noTime: string; irregular: string; ids(cols: string): string; text(cols: string): string; excluded(k: string): string; unread(k: string): string; off(names: string): string };
  /** What an issue's values do to their column's mean. */
  meanMoves(column: string, withThem: string, without: string, sd: [string, string] | null): string;
  crowdedPeriods(list: string, entity: string, freq: Frequency): string;
  rowsOver(period: string, rows: string, usual: string): string;
  frequencyChange(column: string, before: string, after: string, from: string): string;
  notConstant(count: string, column: string, entities: string, of: string, entity: string): string;
  total(count: string, column: string, parts: string, compared: string): string;
  mixedFrequencies(column: string, parts: string, entity: string): string;
  /** How many entities step by a frequency: "40 by quarter". */
  stepCount(k: string, step: string): string;
  outOfOrder(count: string, column: string, group: string | null): string;
  /** A frequency as a noun phrase after "by": "year", "quarter". */
  stepNames: Record<string, string>;
  /** How many series an issue's values are in, and over how many periods. */
  spreadOver(series: string | null, group: string | null, periods: string | null, freq: Frequency): string;
  /** What changed since the file was last checked the same way. */
  since(date: string, parts: string[]): string;
  sameAsBefore(date: string): string;
  sinceNew(k: string): string;
  sinceGone(k: string, what: string): string;
  sinceGrew(k: string): string;
  sinceRows(before: string, now: string): string;
  newTag: string;
  newHint: string;
  wasTag(count: string): string;
  /** Each kind of issue in a few words, for one no longer found. */
  kinds: Record<IssueKind, string>;
  /** Before a fix to paste, in the language chosen. */
  fixIn: string;
  copyFix: string;
  /** Copy what the dataset is and its issues as plain text. */
  copySummary: string;
  showRows: string;
  seeAll: string;
  examples: string;
  condition: string;
  largeFilter: string;
  issuesFound(k: number): string;
  nothingStoodOut: string;
}

const freqEn: Record<Frequency, [string, string]> = {
  day: ["daily", "days"],
  week: ["weekly", "weeks"],
  month: ["monthly", "months"],
  quarter: ["quarterly", "quarters"],
  year: ["yearly", "years"],
  regular: ["regular", "periods"],
  irregular: ["irregular", "periods"],
  mixed: ["mixed-frequency", "dates"],
};
const freqZh: Record<Frequency, [string, string]> = {
  day: ["日度", "天"],
  week: ["周度", "周"],
  month: ["月度", "个月"],
  quarter: ["季度", "个季度"],
  year: ["年度", "年"],
  regular: ["定期", "期"],
  irregular: ["不规则", "期"],
  mixed: ["混合频率", "期"],
};
const s = (k: string) => (k === "1" ? "" : "s");
/** A column's name as a plural noun ("permnos", "companies"), for the things it identifies. */
/**
 * A column's name as a plural noun, for the things it identifies: a marked
 * name (shown as code) takes an "s" after it ("permno" + "s") unless its last
 * letter makes that awkward, when it is left as it is.
 */
const pl = (name: string, k = "2") => {
  if (k === "1") return name;
  const m = /^\uE000(.*)\uE001$/.exec(name);
  const raw = m ? m[1] : name;
  if (/(s|x|z|y)$/i.test(raw) || !/[a-z]$/i.test(raw)) return name;
  return `${name}s`;
};
const is = (k: string) => (k === "1" ? "is" : "are");

const en: Say = {
  panel: (f, e, ent, p, span) => `A ${freqEn[f][0]} panel: ${e} ${pl(ent, e)} over ${p} ${freqEn[f][1]}, ${span}.`,
  balanced: (ent, f, sh) => (sh !== null && sh >= 0.999 ? `Every ${ent} is in every ${freqEn[f][1].replace(/s$/, "")}.` : sh !== null ? `${Math.round(sh * 100)}% of ${pl(ent)} are in every ${freqEn[f][1].replace(/s$/, "")}.` : ""),
  series: (f, p, span) => `A ${freqEn[f][0]} series: ${p} ${freqEn[f][1]}, ${span}.`,
  events: (rows, e, ent, span) => (ent ? `Events at irregular times: ${rows} rows for ${e} ${pl(ent, e ?? undefined)}, ${span}.` : `${rows} rows at irregular times, ${span}.`),
  crossSection: (rows, key) => `A cross-section: one row per ${key}, ${rows} rows.`,
  table: (rows) => `A table of ${rows} rows.`,
  key: (k) => `Each row is picked out by ${k}.`,
  noKey: (rep) => `No few columns pick out a single row: ${rep} rows share theirs with another.`,
  codes: (k) => `${k} columns hold coded answers.`,
  seriesWithin: (e, by) => `Each ${e} has several series, one for each ${by}; each value is compared with its own series.`,
  inRowsRead: (r, t) => `Judged on ${r} of its ${t} rows.`,
  spreadOut: (w) => `The rows of each ${w} are spread through the file, not together, so a check of every row compared each value only with its whole column, not with its own ${w}'s. Sort the file by ${w} for that comparison too.`,
  everyRow: (r) => `Every row was checked; rows that don't fit across columns, and patterns over time, are judged on the ${r} rows read.`,
  rowsReadTag: "rows read",
  rowsReadHint: "Found in the rows read, not in every row: one pass through the file cannot look for this.",

  missingCode: (c, v, col, lo, hi) => `${c} value${s(c)} of ${v} in ${col}, where the rest run from ${lo} to ${hi}: probably a code for missing.`,
  forContext: (k) => `${k} more, for context`,
  moreAlike: (k) => `${k} more like those above`,
  markFine: "Mark as fine",
  markFineHint: "Kept for this file: listed apart on later checks.",
  showAgain: "Show again",
  markedFine: (k) => `${k} marked fine`,
  grewSince: (k) => `more than the ${k} marked fine`,
  missingCodeMany: (c, v, k, cols) => `${c} values of ${v} across ${k} columns, each well apart from the rest of its column: probably a code for missing, used throughout: ${cols}.`,
  atBound: (c, v, col, low) => `${c} value${s(c)} in ${col} sit exactly at its ${low ? "lowest" : "highest"} value, ${v}, though its other values hardly ever repeat: winsorized, censored, or held at a bound by how they were made?`,
  atBoundMany: (k, cols) => `${k} columns have values piled up exactly at their lowest or highest value, as in columns winsorized or capped, or estimates held at the bounds they were allowed: ${cols}.`,
  offScale: (c, v, col, lo, hi) => `${c} answer${s(c)} of ${v} in ${col}, outside its scale of ${lo} to ${hi}.`,
  textVariants: (col, ex) => `${col} has the same value written in more than one way: ${ex}.`,
  variant: (main, others) => `“${main}” also as ${others}`,
  misspelt: (col, ex) => `Rare values in ${col} that look like misspellings: ${ex}.`,
  looksLike: (rare, c, common) => `“${rare}” (${c}) for “${common}”`,
  numbersAsText: (col, others) => (others ? `${col} holds numbers stored as text, and some that are not numbers: ${others}.` : `${col} holds numbers stored as text.`),
  identical: (col, other) => `${col} is identical to ${other} in every row.`,
  identicalMany: (cols, other) => `${cols} are identical to ${other} in every row.`,
  mostlyMissingMany: (k, cols, sh) => `${k} columns are missing in at least ${sh} of rows: ${cols}.`,
  constant: (col, v) => `${col} is ${v} in every row.`,
  placeholderDate: (c, col, d) => `${c} date${s(c)} in ${col} ${is(c)} ${d}, a common placeholder for “unknown”.`,
  missingStretch: (col, from, to, before, after) =>
    before ? `${col} is missing in every row until ${to}.` : after ? `${col} is missing in every row from ${from} on.` : `${col} is missing in every row from ${from} to ${to}.`,
  mostlyMissing: (col, sh) => `${col} is missing in ${sh} of rows.`,
  thinPeriods: (list, ent, f) => `Some ${freqEn[f][1]} have far fewer rows than the ${pl(ent)} present then: ${list}.`,
  rowsOf: (x, k, of) => `${x} (${k} of ${of})`,
  fine: {
    lead: (items, sampled) => `${sampled ? "Checked in the rows read" : "Checked"}: ${items.join("; ")}.`,
    oneRowPer: (k) => `one row per ${k}`,
    noCopies: "no copied rows",
    noCodes: "no codes standing for missing",
    onScale: "coded answers within their scales",
    textConsistent: "text written consistently",
    datesInRange: "dates in a plausible range",
    noDuplicateColumns: "no column a copy of another",
    orders: (r, read) => `${r} in every row${read ? " read" : ""}`,
  },
  gaps: (e, of, ent, c, f) => `${e} of ${of} ${pl(ent)} have ${freqEn[f][1]} missing inside their span: ${c} in all.`,
  levelShift: (col, from, r, units) => `From ${from}, ${col} is about ${r}${r.startsWith("1/") ? " of" : ""} what it was before${units ? ": a change of units?" : "."}`,
  valuesSign: (c, col) => `${c} negative value${s(c)} in ${col}, which is almost never negative.`,
  inColumns: (k, cols) => `${k} columns (${cols})`,
  valuesShift: (c, col, r) => `${c} value${s(c)} in ${col} ${is(c)} about ${r} what is usual: a change of units?`,
  valuesSpike: (c, col) => `${c} value${s(c)} in ${col} jump${c === "1" ? "s" : ""} away for one period and straight back.`,
  valuesPair: (c, col, o) => `${c} value${s(c)} in ${col} ${is(c)} out of line with ${o}, which ${col} usually moves with.`,
  valuesFar: (c, col, g, t) =>
    t ? `${c} date${s(c)} in ${col} ${is(c)} far from all the others.` : g ? `${c} value${s(c)} in ${col} ${is(c)} far from ${c === "1" ? "its" : "their"} ${g}'s usual.` : `${c} value${s(c)} in ${col} ${is(c)} far outside the column's usual range.`,
  valuesFarTogether: (c, k, cols, g) => `${c} values stand out ${g ? `from their ${g}'s usual ` : ""}in ${k} columns, mostly on the same rows: ${cols}. Probably the same rows seen in several columns, such as one large firm, one event, or one measure kept in several forms.`,
  rows: (c, g) => `${c} row${s(c)} ${c === "1" ? "doesn't" : "don't"} fit ${g ? `${c === "1" ? "its" : "their"} ${g}` : "the rest"} in several columns at once.`,
  repeatedKeys: (sets, key, rows) => `${sets} ${key} combination${s(sets)} appear${sets === "1" ? "s" : ""} more than once (${rows} rows).`,
  keyShared: (sh, key) => `${sh} of rows share their ${key} with another row: is a column missing from the key?`,
  repeatedRows: (rows, sets) => `${rows} rows are exact copies of another (${sets} set${s(sets)}).`,
  copiesAtOneMoment: "Many rows here share their moment, so some alike may be real, such as several fills of one order.",
  order: (c, orders, of) => `${c} row${s(c)} break${c === "1" ? "s" : ""} ${orders}, which holds in every other of the ${of} rows with both values: swapped or mistyped?`,
  orderOf: (lo, hi) => `${lo} ≤ ${hi}`,
  carriedForward: (c, col, least, runs, longest, ser, ent, f) => {
    const per = freqEn[f][1];
    const one = per.replace(/s$/, "");
    const where = ser && ent ? (ser === "1" ? ` in one ${ent}` : ` (${ser} ${pl(ent, ser)})`) : "";
    return runs === "1"
      ? `${col} stays exactly the same for ${longest} ${per} in a row${where}, though it almost always changes from one ${one} to the next: ${c} value${s(c)} carried forward?`
      : `${col} stays exactly the same for ${least} or more ${per} in a row in ${runs} stretches${where}, the longest ${longest} ${per}, though it almost always changes from one ${one} to the next: ${c} values carried forward?`;
  },
  zerosLost: (k, col, len, ex, both) =>
    `${k} code${s(k)} in ${col} ${is(k)} shorter than its usual ${len} digits, as if leading zeros were lost: ${ex}.${
      !both ? "" : k === "1" ? ` It also appears in full, so one ${col} goes under two codes.` : both === k ? ` Each also appears in full, so ${k} ${pl(col)} go under two codes.` : ` ${both} of them also appear in full, so ${both} ${pl(col, both)} go under two codes.`
    }`,
  padded: (a, b) => `${a} for ${b}`,

  next: {
    "missing-code": (c, v) => `If ${v} means missing, set it to missing in ${c} before analysing.`,
    "at-bound": (c) => `Check how ${c} was made; values at a bound may need to be treated apart.`,
    "off-scale": (c) => `Check how these answers in ${c} were coded.`,
    "text-variants": (c) => `Make the spelling consistent (case, spaces) before grouping by ${c}.`,
    misspelt: () => `Correct the spelling, or keep it if it is a category of its own.`,
    "numbers-as-text": (c) => `Convert ${c} to numbers, deciding what the others mean.`,
    identical: (c) => `${c} may be redundant.`,
    constant: () => `It tells nothing apart; it may be safe to drop.`,
    "placeholder-date": () => `Treat these dates as missing.`,
    "missing-stretch": (c) => `Check whether ${c} was collected in that period.`,
    "mostly-missing": () => `Check whether the column is worth keeping.`,
    "thin-periods": () => `Check whether rows are missing for these periods.`,
    "crowded-periods": () => `Check whether these periods' rows were added twice, or belong to another period.`,
    "frequency-change": () => `Keep to one frequency before comparing periods, or treat the two stretches apart.`,
    "out-of-order": () => `Sort by entity and time before taking lags, changes or growth rates.`,
    "not-constant": (c) => `Look at these rows: set ${c} to the value the rest of the entity's rows have, if it is a slip.`,
    total: () => `Look at these rows: one of the parts, or the total, may be wrong.`,
    "mixed-frequencies": () => `Keep entities of one frequency together, or bring them to one before comparing periods.`,
    gaps: () => `Check whether these periods were dropped, or never existed.`,
    "level-shift": (c) => `Check whether the units or definition of ${c} changed then.`,
    sign: () => `Check whether the sign carries a meaning (a code, a flag) or is an error.`,
    shift: () => `Check the units of these values.`,
    spike: () => `Compare each with the periods around it.`,
    pair: () => `Check both columns in these rows.`,
    far: () => `Look at these values in their rows.`,
    rows: () => `Look at these rows as a whole.`,
    "repeated-keys": () => `Remove or merge the copies, or add the column that tells them apart to the key.`,
    "key-shared": () => `Add the column that tells these rows apart to the key.`,
    "repeated-rows": () => `Drop the copies if they were entered twice.`,
    order: () => `Look at these rows: the two values may be swapped, or one mistyped.`,
    "carried-forward": (c) => `Check whether ${c} was really unchanged then, or filled in from the period before.`,
    "zeros-lost": (c) => `Pad ${c} with zeros to its full length, so each code is written one way, before matching on it.`,
  },
  copy: "Copy condition",
  copied: "Copied",
  meanMoves: (col, a, b, sd) => `With them the mean of ${col} is ${a}${sd ? ` and its standard deviation ${sd[0]}` : ""}; without, ${b}${sd ? ` and ${sd[1]}` : ""}.`,
  rowsOver: (x, k, u) => `${x} (${k} rows where about ${u} are usual)`,
  notConstant: (c, col, e, of, ent) =>
    `${col} is the same in every row of each ${ent} in nearly all ${of}, but ${e === "1" ? "one" : e} ${pl(ent, e)} ${e === "1" ? "has" : "have"} ${c} row${s(c)} with another value: a slip in those rows?`,
  mixedFrequencies: (col, parts, ent) => `${pl(ent)} step through ${col} at different frequencies: ${parts}. Periods of one are not periods of another.`,
  stepCount: (k, step) => `${k} by ${step}`,
  total: (c, col, parts, of) => `${col} equals ${parts} in every other of the ${of} rows with all of them, but not in ${c}: a part missing, or a value mistyped?`,
  frequencyChange: (col, a, b, from) => `${col} steps by ${a} until ${from}, then by ${b}: two frequencies in one file, so periods are not alike before and after.`,
  outOfOrder: (c, col, g) => `${c} row${s(c)} ${c === "1" ? "has" : "have"} a ${col} earlier than the row before${g ? ` in the same ${g}` : ""}: the rows are not in time order.`,
  stepNames: { day: "day", week: "week", month: "month", quarter: "quarter", year: "year" },
  spreadOver: (k, g, p, f) => {
    const per = p === null ? "" : p === "1" ? `in one ${freqEn[f][1].replace(/s$/, "")}` : `over ${p} ${freqEn[f][1]}`;
    const where = k === null || g === null ? "" : k === "1" ? `all in one ${g}` : `in ${k} ${pl(g, k)}`;
    const text = [where, per].filter(Boolean).join(", ");
    return text ? `${text[0].toUpperCase()}${text.slice(1)}.` : "";
  },
  crowdedPeriods: (list, ent, f) => `Some ${freqEn[f][1]} have far more rows than usual for the ${pl(ent)} present then, as if rows were added twice or stamped with the wrong ${freqEn[f][1].replace(/s$/, "")}: ${list}.`,
  notChecked: {
    lead: (items) => `Not checked: ${items.join("; ")}.`,
    noTime: "anything over time (spikes, gaps, changes of level, values carried forward), as no column holds dates or periods",
    irregular: "spikes, gaps and values carried forward, as the times are at no regular step",
    ids: (c) => `${c} beyond the form of their codes, being identifiers`,
    text: (c) => `${c} for spelling, being free text of many values`,
    excluded: (k) => `${k} column${k === "1" ? "" : "s"} left out by choice`,
    unread: (k) => `${k} column${k === "1" ? "" : "s"} of a kind not read`,
    off: (names) => `checks turned off (${names})`,
  },
  since: (d, parts) => `Since the last check, on ${d}: ${parts.join("; ")}.`,
  sameAsBefore: (d) => `The same as the last check, on ${d}.`,
  sinceNew: (k) => `${k} new`,
  sinceGone: (k, what) => `${k} no longer found (${what})`,
  sinceGrew: (k) => `${k} grown`,
  sinceRows: (a, b) => `${a} rows then, ${b} now`,
  newTag: "new",
  newHint: "Not found when the file was last checked the same way.",
  wasTag: (c) => `was ${c}`,
  kinds: {
    "missing-code": "a code for missing",
    "at-bound": "values at a bound",
    "off-scale": "answers off their scale",
    "text-variants": "text written several ways",
    misspelt: "misspellings",
    "numbers-as-text": "numbers kept as text",
    identical: "a column copying another",
    constant: "a column with one value",
    "placeholder-date": "placeholder dates",
    "missing-stretch": "a stretch of missing values",
    "mostly-missing": "a column mostly missing",
    "thin-periods": "periods with few rows",
    "crowded-periods": "periods with too many rows",
    "frequency-change": "a change of frequency",
    "out-of-order": "rows out of time order",
    "not-constant": "an attribute that changes in a few rows",
    total: "a total not adding up",
    "mixed-frequencies": "entities at different frequencies",
    gaps: "periods missing",
    "level-shift": "a change of level",
    values: "values standing out",
    rows: "rows not fitting",
    "repeated-keys": "keys repeated",
    "repeated-rows": "copied rows",
    order: "an order broken",
    "carried-forward": "values carried forward",
    "zeros-lost": "codes that lost their zeros",
  },
  fixIn: "Fix in",
  copyFix: "Copy fix",
  copySummary: "Copy summary",
  showRows: "Show these rows",
  seeAll: "See all",
  examples: "Examples",
  condition: "Condition",
  largeFilter: "Filtering reads the whole file, which takes a while for a file this size.",
  issuesFound: (k) => `${k} thing${k === 1 ? "" : "s"} to look at`,
  nothingStoodOut: "Nothing stood out in what was checked.",
};

const zh: Say = {
  panel: (f, e, ent, p, span) => `${freqZh[f][0]}面板数据：${e} 个 ${ent}，共 ${p} ${freqZh[f][1]}，${span}。`,
  balanced: (ent, f, sh) => (sh !== null && sh >= 0.999 ? `每个 ${ent} 在每${freqZh[f][1].replace(/^个/, "")}都有数据。` : sh !== null ? `${Math.round(sh * 100)}% 的 ${ent} 在每${freqZh[f][1].replace(/^个/, "")}都有数据。` : ""),
  series: (f, p, span) => `${freqZh[f][0]}时间序列：共 ${p} ${freqZh[f][1]}，${span}。`,
  events: (rows, e, ent, span) => (ent ? `时间不规则的事件数据：${e} 个 ${ent}，共 ${rows} 行，${span}。` : `时间不规则的 ${rows} 行数据，${span}。`),
  crossSection: (rows, key) => `截面数据：每个 ${key} 一行，共 ${rows} 行。`,
  table: (rows) => `共 ${rows} 行的表。`,
  key: (k) => `每一行由 ${k} 唯一确定。`,
  noKey: (rep) => `没有少数几列能唯一确定一行：${rep} 行与其他行相同。`,
  codes: (k) => `${k} 列为编码的回答。`,
  seriesWithin: (e, by) => `每个 ${e} 下有多条序列，按 ${by} 区分；每个值都与其所在的序列比较。`,
  inRowsRead: (r, t) => `依据全部 ${t} 行中的 ${r} 行判断。`,
  spreadOut: (w) => `每个 ${w} 的行分散在文件各处而非连在一起，因此逐行检查时每个值只与整列比较，未与其所属 ${w} 比较。将文件按 ${w} 排序后即可进行这项比较。`,
  everyRow: (r) => `已检查每一行；多列同时偏离的行和随时间的变化，依据已读取的 ${r} 行判断。`,
  rowsReadTag: "已读取的行",
  rowsReadHint: "这一项来自已读取的行，而非每一行：逐块读取一遍文件无法检查这一项。",

  missingCode: (c, v, col, lo, hi) => `${col} 中有 ${c} 个值为 ${v}，而其他值在 ${lo} 至 ${hi} 之间：很可能是缺失值的编码。`,
  forContext: (k) => `另有 ${k} 项，仅供参考`,
  moreAlike: (k) => `另有 ${k} 项与上面同类`,
  markFine: "标记为无误",
  markFineHint: "对此文件保留：之后的检查中单独列出。",
  showAgain: "重新显示",
  markedFine: (k) => `${k} 项已标记为无误`,
  grewSince: (k) => `比标记为无误时的 ${k} 个更多`,
  missingCodeMany: (c, v, k, cols) => `${k} 列中共有 ${c} 个值为 ${v}，各自远离该列的其余值：可能是统一使用的缺失值编码：${cols}。`,
  atBound: (c, v, col, low) => `${col} 中有 ${c} 个值恰好等于其${low ? "最小" : "最大"}值 ${v}，而其他值几乎从不重复：是缩尾、截断，还是生成方式使其停在了边界？`,
  atBoundMany: (k, cols) => `${k} 列的值集中在其最小或最大值上，如同经过缩尾或封顶的列，或停在允许边界上的估计值：${cols}。`,
  offScale: (c, v, col, lo, hi) => `${col} 中有 ${c} 个回答为 ${v}，超出其 ${lo} 至 ${hi} 的量表。`,
  textVariants: (col, ex) => `${col} 中同一个值有多种写法：${ex}。`,
  variant: (main, others) => `“${main}”也写作 ${others}`,
  misspelt: (col, ex) => `${col} 中有疑似拼写错误的少见值：${ex}。`,
  looksLike: (rare, c, common) => `“${rare}”（${c}）应为“${common}”`,
  numbersAsText: (col, others) => (others ? `${col} 中的数字以文本存储，其中一些不是数字：${others}。` : `${col} 中的数字以文本存储。`),
  identical: (col, other) => `${col} 与 ${other} 在每一行都相同。`,
  identicalMany: (cols, other) => `${cols} 与 ${other} 在每一行都相同。`,
  mostlyMissingMany: (k, cols, sh) => `${k} 列在至少 ${sh} 的行中缺失：${cols}。`,
  constant: (col, v) => `${col} 在每一行都是 ${v}。`,
  placeholderDate: (c, col, d) => `${col} 中有 ${c} 个日期为 ${d}，这是常见的“未知”占位日期。`,
  missingStretch: (col, from, to, before, after) =>
    before ? `${col} 在 ${to} 之前的每一行都缺失。` : after ? `${col} 自 ${from} 起的每一行都缺失。` : `${col} 在 ${from} 至 ${to} 的每一行都缺失。`,
  mostlyMissing: (col, sh) => `${col} 在 ${sh} 的行中缺失。`,
  thinPeriods: (list, ent, f) => `有些${freqZh[f][1].replace(/^个/, "")}的行数远少于当时存在的 ${ent} 数：${list}。`,
  rowsOf: (x, k, of) => `${x}（${k} / ${of}）`,
  fine: {
    lead: (items, sampled) => `${sampled ? "在已读取的行中检查" : "已检查"}：${items.join("；")}。`,
    oneRowPer: (k) => `每个 ${k} 仅一行`,
    noCopies: "没有重复的行",
    noCodes: "没有代表缺失的代码",
    onScale: "编码答案都在量表范围内",
    textConsistent: "文本写法一致",
    datesInRange: "日期都在合理范围内",
    noDuplicateColumns: "没有与其他列完全相同的列",
    orders: (r, read) => `${read ? "已读取的" : ""}每一行都满足 ${r}`,
  },
  gaps: (e, of, ent, c, f) => `${of} 个 ${ent} 中有 ${e} 个在其时间范围内缺少某些${freqZh[f][1].replace(/^个/, "")}，共 ${c} 个。`,
  levelShift: (col, from, r, units) => `自 ${from} 起，${col} 约为之前的 ${r}${units ? "：是否单位有变？" : "。"}`,
  valuesSign: (c, col) => `${col} 中有 ${c} 个负值，而该列几乎从不为负。`,
  inColumns: (k, cols) => `${k} 列（${cols}）`,
  valuesShift: (c, col, r) => `${col} 中有 ${c} 个值约为通常值的 ${r}：是否单位有误？`,
  valuesSpike: (c, col) => `${col} 中有 ${c} 个值在某一期突然偏离，随后又立即恢复。`,
  valuesPair: (c, col, o) => `${col} 中有 ${c} 个值与 ${o} 不一致，而两者通常同向变化。`,
  valuesFarTogether: (c, k, cols, g) => `${k} 列中共有 ${c} 个值${g ? `远离所属 ${g} 的通常值` : "突出"}，且大多在相同的行上：${cols}。可能是同几行在多列中都突出，如一家很大的公司、同一事件，或同一指标的几种形式。`,
  valuesFar: (c, col, g, t) => (t ? `${col} 中有 ${c} 个日期远离其他所有日期。` : g ? `${col} 中有 ${c} 个值远离所属 ${g} 的通常值。` : `${col} 中有 ${c} 个值远超出通常范围。`),
  rows: (c, g) => `${c} 行同时在多列上与${g ? `所属 ${g} ` : "其他行"}不符。`,
  repeatedKeys: (sets, key, rows) => `${sets} 个 ${key} 组合出现不止一次（共 ${rows} 行）。`,
  keyShared: (sh, key) => `${sh} 的行与其他行有相同的 ${key}：键是否缺少某一列？`,
  repeatedRows: (rows, sets) => `${rows} 行与其他行完全相同（${sets} 组）。`,
  copiesAtOneMoment: "这里许多行发生在同一时刻，因此部分相同的行可能是真实的，例如同一订单的多笔成交。",
  order: (c, orders, of) => `${c} 行违反了 ${orders}，而在其余两值都有的 ${of} 行中这一关系都成立：是否两值颠倒或录入有误？`,
  orderOf: (lo, hi) => `${lo} ≤ ${hi}`,
  carriedForward: (c, col, least, runs, longest, ser, ent, f) => {
    const per = freqZh[f][1];
    const one = per.replace(/^个/, "");
    const where = ser && ent ? `（涉及 ${ser} 个 ${ent}）` : "";
    return runs === "1"
      ? `${col} 连续 ${longest} ${per}保持完全相同${where}，而它几乎每${one}都会变化：这 ${c} 个值是否沿用了上一${one}？`
      : `${col} 有 ${runs} 段连续 ${least} ${per}或更久保持完全相同${where}，最长 ${longest} ${per}，而它几乎每${one}都会变化：这 ${c} 个值是否沿用了上一${one}？`;
  },
  zerosLost: (k, col, len, ex, both) =>
    `${col} 中有 ${k} 个代码短于其通常的 ${len} 位，似乎丢失了前导零：${ex}。${!both ? "" : k === "1" ? `它也以完整形式出现，即同一 ${col} 有两个代码。` : `其中 ${both} 个也以完整形式出现，即这些 ${col} 各有两个代码。`}`,
  padded: (a, b) => `${a} 应为 ${b}`,

  next: {
    "missing-code": (c, v) => `如果 ${v} 表示缺失，请在分析前将 ${c} 中的 ${v} 设为缺失。`,
    "at-bound": (c) => `请检查 ${c} 的生成方式；停在边界的值可能需要单独处理。`,
    "off-scale": (c) => `请检查 ${c} 中这些回答是如何编码的。`,
    "text-variants": (c) => `按 ${c} 分组前，请统一写法（大小写、空格）。`,
    misspelt: () => `请更正拼写；若它确是单独的类别，则保留。`,
    "numbers-as-text": (c) => `将 ${c} 转为数字，并确定非数字的值表示什么。`,
    identical: (c) => `${c} 可能是多余的。`,
    constant: () => `它无法区分任何行，或可删除。`,
    "placeholder-date": () => `请将这些日期视为缺失。`,
    "missing-stretch": (c) => `请检查 ${c} 在该时期是否有采集。`,
    "mostly-missing": () => `请考虑该列是否值得保留。`,
    "thin-periods": () => `请检查这些时期是否缺少行。`,
    "crowded-periods": () => `请检查这些时期的行是否被重复加入，或属于其他时期。`,
    "frequency-change": () => `比较各期前请统一为一种频率，或将两段分开处理。`,
    "out-of-order": () => `计算滞后、变化或增长率之前，请按个体和时间排序。`,
    "not-constant": (c) => `请查看这些行：若是录入有误，请将 ${c} 改为该个体其余行的值。`,
    total: () => `请查看这些行：某一项或合计可能有误。`,
    "mixed-frequencies": () => `比较各期前，请只保留同一频率的个体，或将其统一为一种频率。`,
    gaps: () => `请检查这些时期是被删除了，还是本就不存在。`,
    "level-shift": (c) => `请检查 ${c} 的单位或定义是否在那时有变。`,
    sign: () => `请检查负号是否有特定含义（编码、标记），还是错误。`,
    shift: () => `请检查这些值的单位。`,
    spike: () => `请与前后各期比较。`,
    pair: () => `请检查这些行中的两列。`,
    far: () => `请在所在行中查看这些值。`,
    rows: () => `请整体查看这些行。`,
    "repeated-keys": () => `请删除或合并重复项，或将能区分它们的列加入键中。`,
    "key-shared": () => `请将能区分这些行的列加入键中。`,
    "repeated-rows": () => `若为重复录入，请删除副本。`,
    order: () => `请查看这些行：两个值可能颠倒，或其中一个录入有误。`,
    "carried-forward": (c) => `请检查 ${c} 当时是否确实未变，还是沿用了上一期的值。`,
    "zeros-lost": (c) => `按代码匹配前，请用零将 ${c} 补足到完整长度，使每个代码只有一种写法。`,
  },
  copy: "复制条件",
  copied: "已复制",
  meanMoves: (col, a, b, sd) => `含这些值时 ${col} 的均值为 ${a}${sd ? `、标准差为 ${sd[0]}` : ""}；不含时为 ${b}${sd ? `、${sd[1]}` : ""}。`,
  rowsOver: (x, k, u) => `${x}（${k} 行，通常约 ${u} 行）`,
  notConstant: (c, col, e, of, ent) => `在 ${of} 个 ${ent} 中，${col} 几乎都在每一行相同，但有 ${e} 个 ${ent} 的 ${c} 行取了别的值：是否录入有误？`,
  mixedFrequencies: (col, parts, ent) => `各 ${ent} 的 ${col} 频率不同：${parts}。不同频率的时期并不可比。`,
  stepCount: (k, step) => `${k} 个按${step}`,
  total: (c, col, parts, of) => `在各项都有的 ${of} 行中，${col} 都等于 ${parts}，唯独 ${c} 行不等：是缺了一项，还是录入有误？`,
  frequencyChange: (col, a, b, from) => `${col} 在 ${from} 之前按${a}递进，之后按${b}：同一文件中有两种频率，前后的时期并不相同。`,
  outOfOrder: (c, col, g) => `${c} 行的 ${col} 早于${g ? `同一 ${g} 的` : ""}上一行：行未按时间排序。`,
  stepNames: { day: "日", week: "周", month: "月", quarter: "季度", year: "年" },
  spreadOver: (k, g, p, f) => {
    const one = freqZh[f][1].replace(/^个/, "");
    const per = p === null ? "" : p === "1" ? `集中在同一${one}` : `跨 ${p} ${freqZh[f][1]}`;
    const where = k === null || g === null ? "" : k === "1" ? `全部在同一个 ${g} 中` : `分布在 ${k} 个 ${g} 中`;
    const text = [where, per].filter(Boolean).join("，");
    return text ? `${text}。` : "";
  },
  crowdedPeriods: (list, ent, f) => `有些${freqZh[f][1].replace(/^个/, "")}的行数远多于当时 ${ent} 数通常对应的行数，似乎有行被重复加入或标错了时期：${list}。`,
  notChecked: {
    lead: (items) => `未检查：${items.join("；")}。`,
    noTime: "随时间的变化（突变、缺期、水平变化、沿用的值），因为没有日期或期间列",
    irregular: "突变、缺期和沿用的值，因为时间间隔不规则",
    ids: (c) => `${c} 除代码格式外的内容，因为它们是标识`,
    text: (c) => `${c} 的拼写，因为它们是取值众多的自由文本`,
    excluded: (k) => `${k} 列按选择未检查`,
    unread: (k) => `${k} 列的类型无法读取`,
    off: (names) => `已关闭的检查项（${names}）`,
  },
  since: (d, parts) => `与上次检查（${d}）相比：${parts.join("；")}。`,
  sameAsBefore: (d) => `与上次检查（${d}）相同。`,
  sinceNew: (k) => `新增 ${k} 项`,
  sinceGone: (k, what) => `${k} 项不再出现（${what}）`,
  sinceGrew: (k) => `${k} 项增多`,
  sinceRows: (a, b) => `行数由 ${a} 变为 ${b}`,
  newTag: "新",
  newHint: "上次以相同方式检查此文件时未发现。",
  wasTag: (c) => `原为 ${c}`,
  kinds: {
    "missing-code": "缺失值编码",
    "at-bound": "停在边界的值",
    "off-scale": "超出量表的回答",
    "text-variants": "多种写法的文本",
    misspelt: "拼写错误",
    "numbers-as-text": "以文本存储的数字",
    identical: "与其他列相同的列",
    constant: "只有一个值的列",
    "placeholder-date": "占位日期",
    "missing-stretch": "连续缺失",
    "mostly-missing": "大多缺失的列",
    "thin-periods": "行数很少的时期",
    "crowded-periods": "行数过多的时期",
    "frequency-change": "频率变化",
    "out-of-order": "未按时间排序的行",
    "not-constant": "个别行变化的属性",
    total: "合计不符",
    "mixed-frequencies": "频率不同的个体",
    gaps: "缺少的时期",
    "level-shift": "水平变化",
    values: "突出的值",
    rows: "不符的行",
    "repeated-keys": "重复的键",
    "repeated-rows": "重复的行",
    order: "被违反的大小关系",
    "carried-forward": "沿用的值",
    "zeros-lost": "丢失前导零的代码",
  },
  fixIn: "修正代码",
  copyFix: "复制代码",
  copySummary: "复制摘要",
  showRows: "显示这些行",
  seeAll: "查看全部",
  examples: "示例",
  condition: "条件",
  largeFilter: "筛选需读取整个文件，对这么大的文件需要一些时间。",
  issuesFound: (k) => `${k} 处值得查看`,
  nothingStoodOut: "在检查的范围内没有发现突出的地方。",
};

export function say(locale: string | undefined): Say {
  return locale?.startsWith("zh") ? zh : en;
}
