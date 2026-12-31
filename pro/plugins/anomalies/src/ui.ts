// What the tab and the page share: a small way to build elements, how values
// and reasons read, what is worth pointing at, and the styles.

import { FIX_LANGUAGES, fixCode, fixLanguage, setFixLanguage } from "./fix.ts";
import { VALUE_CUT, type Issue, type NextKey, type RuleId, type Observation, type Shape, type ValueFinding } from "./types.ts";
import { issueKey, type Settings, type State } from "./session.ts";
import { times, type Words } from "./words.ts";
import type { Say } from "./say.ts";

type Child = Node | string | null | undefined | false;

// A column's name in a sentence is marked, and shown set apart from the
// words around it (`permno`). Marks are characters of Unicode's private use
// area, which no column name or word holds.
const OPEN = "\uE000";
const CLOSE = "\uE001";
const MARKED = /\uE000([^\uE001]*)\uE001/g;

/** A column's name, marked to be shown as one in a sentence. */
export function vn(name: string): string {
  return `${OPEN}${name}${CLOSE}`;
}

/** Several columns' names, each marked, joined as a key is ("permno + date"). */
export function vns(names: string[], by = " + "): string {
  return names.map(vn).join(by);
}

/** Text with marked names as plain text: for tooltips, options and copies. */
export function plain(text: string): string {
  return text.replace(MARKED, "$1");
}

/** Text with marked names as nodes: each name in a <code>. */
function rich(text: string): (Node | string)[] {
  const out: (Node | string)[] = [];
  let at = 0;
  for (const m of text.matchAll(MARKED)) {
    if (m.index! > at) out.push(text.slice(at, m.index));
    const code = document.createElement("code");
    code.className = "uv-var";
    code.textContent = m[1];
    out.push(code);
    at = m.index! + m[0].length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

// Elements that hold only text: names in them are plain.
const TEXT_ONLY = new Set(["option", "textarea", "title"]);

/** An element with attributes, handlers (`onclick`…) and children. */
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Record<string, unknown> | null = null, ...children: (Child | Child[])[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") (el as unknown as Record<string, unknown>)[k] = v;
    else if (k === "class") el.className = String(v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k === "value" || k === "checked" || k === "selected" || k === "disabled") (el as unknown as Record<string, unknown>)[k] = typeof v === "string" ? plain(v) : v;
    else el.setAttribute(k, v === true ? "" : plain(String(v)));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    if (typeof c === "string" && c.includes(OPEN)) {
      if (TEXT_ONLY.has(tag)) el.append(plain(c));
      else el.append(...rich(c));
    } else el.append(c);
  }
  return el;
}

/** A value as the grid would show it: dates as dates. */
export function format(v: number, dtype: string, locale = "en"): string {
  if (!Number.isFinite(v)) return "—";
  if (/^DATE$/i.test(dtype)) return new Date(v * 86_400_000).toISOString().slice(0, 10);
  if (/^TIMESTAMP/i.test(dtype)) return new Date(v * 1000).toISOString().replace("T", " ").replace(/\.000Z$|Z$/, "");
  // A whole number in full: 9999999, a code for missing, is not 10,000,000.
  if (Number.isInteger(v)) return v.toLocaleString(locale);
  return v.toLocaleString(locale, { maximumSignificantDigits: 6 });
}

export function groupName(settings: Settings, locale: string): string | null {
  // Three columns or more (a ticker, its tier, its tenor) are one series each: named so in sentences, listed at the top.
  if (settings.within.length >= 3) return locale.startsWith("zh") ? "序列" : "series";
  return settings.within.length ? vns(settings.within) : null;
}

/** Why a value stands out, in words. */
export function reasonText(f: ValueFinding, w: Words, group: string | null, dtype: string, locale: string): string {
  const r = f.reason;
  const fmt = (x: number) => format(x, dtype, locale);
  switch (r.kind) {
    case "sign":
      return w.rareSign(vn(f.column), r.share);
    case "column":
      return w.farFromColumn(vn(f.column), fmt(r.low), fmt(r.high));
    case "group":
      return r.ratio !== null && !/DATE|TIME/i.test(dtype) ? w.timesGroup(r.ratio, group ?? "", fmt(r.median)) : w.farFromGroup(group ?? "", fmt(r.low), fmt(r.high));
    case "spike":
      return r.ratio !== null ? w.spikeTimes(r.ratio, fmt(r.before), fmt(r.after)) : w.spike(fmt(r.before), fmt(r.after));
    case "pair":
      return w.pair(vn(r.other), fmt(r.expected));
  }
}

/** Why a value stands out, in a few words, for a table whose other columns give the numbers. */
export function shortReason(f: ValueFinding, w: Words, group: string | null, dtype: string): string {
  const r = f.reason;
  switch (r.kind) {
    case "sign":
      return w.short.sign;
    case "column":
      return w.short.far;
    case "group":
      return r.ratio !== null && !/DATE|TIME/i.test(dtype) ? w.short.times(r.ratio, group ?? "") : w.short.farGroup(group ?? "");
    case "spike":
      return r.ratio !== null ? w.short.spikeTimes(r.ratio) : w.short.spike;
    case "pair":
      return w.short.pair(vn(r.other));
  }
}

/** What the value usually is, short. */
export function usualText(f: ValueFinding, dtype: string, locale: string): string {
  const r = f.reason;
  const fmt = (x: number) => format(x, dtype, locale);
  switch (r.kind) {
    case "column":
    case "group":
      return fmt(r.median);
    case "spike":
      return `${fmt(r.before)} → ${fmt(r.after)}`;
    case "pair":
      return `≈ ${fmt(r.expected)}`;
    case "sign":
      return "≥ 0";
  }
}

export type Filter = { column?: string; columns?: string[]; group?: number; kind?: "shift" | "sign" | "spike" | "pair" | "far" };

export function matches(f: ValueFinding, filter: Filter): boolean {
  if (filter.column && f.column !== filter.column) return false;
  if (filter.columns && !filter.columns.includes(f.column)) return false;
  if (filter.group !== undefined && f.group !== filter.group) return false;
  const shift = (f.reason.kind === "group" || f.reason.kind === "spike") && f.reason.ratio !== null;
  if (filter.kind === "shift") return shift;
  if (filter.kind === "far") return !shift && (f.reason.kind === "column" || f.reason.kind === "group");
  if (filter.kind === "spike") return !shift && f.reason.kind === "spike";
  if (filter.kind) return f.reason.kind === filter.kind;
  return true;
}

/**
 * How strongly something stands out, as a label: `x` in units of the
 * cut-off. High is ten times past it, medium three times.
 */
export function strengthTag(x: number, w: Words): HTMLElement {
  const level = x >= 10 ? "high" : x >= 3 ? "medium" : "low";
  return h("span", { class: `uv-level ${level}`, title: `${x.toFixed(1)}×` }, w.strengthLevels[level]);
}

/** How strongly a value stands out, in units of the balanced cut-off, whatever the level chosen. */
export function valueStrength(f: ValueFinding): number {
  return f.score / VALUE_CUT.balanced;
}

export function statusText(s: State, w: Words): string {
  const a = s.analysis;
  const looked0 = () => s.columns.filter((c) => c.role !== "id" && c.role !== "unread" && !s.settings.exclude.includes(c.name)).length;
  if (s.whole?.phase === "running") {
    const { done, started } = s.whole;
    const secs = (Date.now() - started) / 1000;
    const left = done > 0 && secs > 5 ? ((s.total - done) * secs) / done : null;
    return `${w.wholeRunning(done, s.total)}${left !== null ? ` · ${w.left(left)}` : ""}`;
  }
  if (s.whole?.phase === "done") return `${w.wholeChecked(looked0(), s.total)} · ${w.seconds(s.whole.seconds)}`;
  if (s.phase === "reading") return w.reading;
  if (s.phase === "error") return s.error === "no-numbers" ? w.noNumbers : w.failed(s.error ?? "");
  if (!a) return w.checking;
  const ms = s.ms.values + s.ms.observations;
  // Every column looked at: measurements, codes, text and times, not identifiers.
  const looked = s.columns.filter((c) => c.role !== "id" && c.role !== "unread" && !s.settings.exclude.includes(c.name)).length;
  const base = `${s.blocks > 1 ? w.checkedSpread(looked, a.rows, s.blocks, s.total) : w.checkedOf(looked, a.rows, s.total)} · ${w.seconds(ms / 1000)}`;
  return s.phase === "checking" ? w.checking : s.phase === "rows" ? `${base} · ${w.lookingAtRows}` : base;
}

/** The rows of an observation's group label, for showing. */
export function observationWhat(o: Observation, dtypes: Map<string, string>, locale: string): string {
  const parts = o.cells.slice(0, 3).map((c) => `${vn(c.column)} = ${format(c.value, dtypes.get(c.column) ?? "", locale)}`);
  for (const b of o.because) if (!o.cells.some((c) => c.column === b.column) && parts.length < 3) parts.push(`${vn(b.column)} = ${format(b.value, dtypes.get(b.column) ?? "", locale)}`);
  return parts.join(", ") || "—";
}

/** A segmented control: one of several choices, each a button. */
export function segmented<T extends string>(choices: { value: T; label: string; title?: string }[], current: T, onPick: (v: T) => void, label: string): HTMLElement {
  return h(
    "div",
    { class: "uv-seg", role: "radiogroup", "aria-label": label },
    choices.map((c) =>
      h("button", { type: "button", role: "radio", "aria-checked": String(c.value === current), class: c.value === current ? "on" : "", title: c.title, onclick: () => c.value !== current && onPick(c.value) }, c.label),
    ),
  );
}

// --- What the dataset is, and issues -----------------------------------------

const num = (x: number, locale: string) => x.toLocaleString(locale);

/** A time value as people read it, at the dataset's frequency. */
export function formatTime(v: number, dtype: string, freq: Shape["frequency"], locale: string): string {
  if (!Number.isFinite(v)) return "—";
  if (/^DATE$/i.test(dtype)) {
    const d = new Date(v * 86_400_000).toISOString();
    return freq === "month" || freq === "quarter" ? d.slice(0, 7) : freq === "year" ? d.slice(0, 4) : d.slice(0, 10);
  }
  if (/^TIMESTAMP/i.test(dtype)) return new Date(v * 1000).toISOString().slice(0, 10);
  // Years and period numbers as written: 2005, not 2,005.
  if (Number.isInteger(v)) return String(v);
  return format(v, dtype, locale);
}

/** One or two sentences on what the dataset is. */
export function describe(s: State, say: Say, locale: string): string[] {
  const p = s.plan;
  if (!p) return [];
  const sh = p.shape;
  const n = (x: number) => num(x, locale);
  const tdtype = sh.time ? (s.columns.find((c) => c.name === sh.time)?.dtype ?? "") : "";
  const span = sh.span ? `${formatTime(sh.span[0], tdtype, sh.frequency, locale)} – ${formatTime(sh.span[1], tdtype, sh.frequency, locale)}` : "";
  const out: string[] = [];
  // Dates at one frequency, then another: said so, not as the one most dates have.
  const freq = s.analysis?.issues.some((i) => i.kind === "frequency-change" || i.kind === "mixed-frequencies") ? "mixed" : (sh.frequency ?? "irregular");
  switch (sh.kind) {
    case "panel":
      out.push(say.panel(freq, n(sh.entities), vn(sh.entity ?? ""), n(sh.periods), span));
      if (sh.balanced !== null) out.push(say.balanced(vn(sh.entity ?? ""), sh.frequency ?? "irregular", sh.balanced));
      break;
    case "series":
      out.push(say.series(freq, n(sh.periods), span));
      break;
    case "events":
      out.push(say.events(n(sh.rows), sh.entity ? n(sh.entities) : null, sh.entity ? vn(sh.entity) : null, span));
      break;
    case "cross-section":
      out.push(sh.key ? say.crossSection(n(sh.rows), vns(sh.key)) : say.table(n(sh.rows)));
      break;
    default:
      out.push(say.table(n(sh.rows)));
  }
  if (sh.key && sh.kind !== "cross-section" && sh.kind !== "panel" && sh.kind !== "series") out.push(say.key(vns(sh.key)));
  // Counted on the rows read, even after a check of every row: said so.
  if (!sh.key) out.push((s.whole?.phase === "done" && s.rows < s.total ? say.noKey(n(sh.keyRepeats)).replace(/[.。]$/, (end) => ` (${say.rowsReadTag})${end}`) : say.noKey(n(sh.keyRepeats))));
  if (sh.within && sh.within.length > 1 && sh.entity && sh.within[0] === sh.entity) out.push(say.seriesWithin(vn(sh.entity), vns(sh.within.slice(1))));
  if (sh.codes >= 3) out.push(say.codes(sh.codes));
  if (s.whole?.phase === "done") out.push(say.everyRow(n(s.rows)));
  if (s.whole?.phase === "done" && !s.whole.together && s.settings.within.length) out.push(say.spreadOut(vns(s.settings.within)));
  else if (s.rows < s.total) out.push(say.inRowsRead(n(s.rows), n(s.total)));
  return out.filter(Boolean);
}

/**
 * What was looked for and not found, so a short list of issues reads as a
 * file looked at closely, not as a check that found little to say.
 */
export function fineText(s: State, say: Say): string | null {
  const a = s.analysis;
  const p = s.plan;
  if (!a || !p || s.phase === "error") return null;
  const kinds = new Set(a.issues.map((i) => i.kind));
  const roleOf = new Map(p.roles.map((r) => [r.name, r.role]));
  const used = (r: string) => a.checked.some((c) => roleOf.get(c) === r) || p.roles.some((x) => x.role === r && !s.settings.exclude.includes(x.name));
  const out: string[] = [];
  // Only what a rule looked for and did not find: one turned off, or not applying, found nothing by not looking.
  const ran = (id: RuleId) => !a.ran || a.ran.some((r) => r.id === id && r.state === "ran");
  if (a.repeatedKeys && a.repeatedKeys.sets === 0 && a.repeatedKeys.key.length) out.push(say.fine.oneRowPer(vns(a.repeatedKeys.key, " × ")));
  if (a.repeatedRows && a.repeatedRows.sets === 0) out.push(say.fine.noCopies);
  if (used("measure") && !kinds.has("missing-code") && ran("missing-codes")) out.push(say.fine.noCodes);
  if (used("code") && !kinds.has("off-scale") && ran("scales")) out.push(say.fine.onScale);
  if ((used("category") || used("text")) && !kinds.has("text-variants") && !kinds.has("misspelt") && ran("spelling")) out.push(say.fine.textConsistent);
  const timeType = p.roles.find((r) => r.name === p.shape.time)?.dtype ?? "";
  if (p.shape.time && /DATE|TIME/i.test(timeType) && !kinds.has("placeholder-date") && !a.issues.some((i) => i.kind === "values" && i.column === p.shape.time) && ran("placeholder-dates") && ran("far")) out.push(say.fine.datesInRange);
  // Copies of columns are looked for in the rows read only.
  const whole = s.whole?.phase === "done";
  if (!kinds.has("identical") && a.checked.length > 1 && !whole && ran("columns")) out.push(say.fine.noDuplicateColumns);
  // Orders found to hold between columns: what the file keeps without being told.
  const orders = a.orders ?? [];
  if (orders.length) out.push(say.fine.orders(ordersText(orders, say), s.rows < s.total && !whole));
  // Read in blocks from a large file: said of the rows read, not of the file.
  return out.length ? say.fine.lead(out, s.rows < s.total && !whole) : null;
}

/**
 * Orders between columns in words. Where they make layers, each column of one
 * below each of the next (low below open and close, both below high), as one
 * chain: "low ≤ open / close ≤ high"; else each order, the first few.
 */
export function ordersText(orders: [string, string][], say: Say): string {
  const nodes = [...new Set(orders.flat())];
  const level = new Map<string, number>();
  const at = (x: string, seen = 0): number => {
    if (level.has(x)) return level.get(x)!;
    const below = orders.filter(([, b]) => b === x).map(([a]) => a);
    const k = seen > nodes.length ? 0 : below.length ? 1 + Math.max(...below.map((b) => at(b, seen + 1))) : 0;
    level.set(x, k);
    return k;
  };
  nodes.forEach((x) => at(x));
  const layers: string[][] = [];
  for (const x of nodes) (layers[level.get(x)!] ??= []).push(x);
  const has = (a: string, b: string) => orders.some(([x, y]) => x === a && y === b);
  const full =
    layers.length > 1 &&
    layers.every((l) => l?.length) &&
    orders.length === layers.slice(1).reduce((k, l, i) => k + l.length * layers[i].length, 0) &&
    layers.slice(1).every((l, i) => l.every((b) => layers[i].every((a) => has(a, b))));
  if (full && (layers.length > 2 || orders.length === 1)) return layers.map((l) => l.map(vn).join(" / ")).join(" ≤ ");
  const shown = orders.slice(0, 3).map(([a, b]) => say.orderOf(vn(a), vn(b)));
  return shown.join(", ") + (orders.length > 3 ? ` … (+${orders.length - 3})` : "");
}

/** What could not be checked, and why: said, so a short list is not taken for a full one. */
export function notCheckedText(s: State, say: Say, ruleNames: Record<RuleId, string>): string | null {
  const p = s.plan;
  if (!p || !s.analysis || s.phase === "error") return null;
  const roleOf = (c: { name: string; role: string }) => (s.settings.roles[c.name] as string | undefined) ?? c.role;
  const read = s.columns.filter((c) => c.role !== "unread");
  const out: string[] = [];
  if (!s.settings.time) out.push(say.notChecked.noTime);
  else if (p.shape.frequency === "irregular") out.push(say.notChecked.irregular);
  const ids = read.filter((c) => roleOf(c) === "id").map((c) => c.name);
  if (ids.length) out.push(say.notChecked.ids(list(ids, 3)));
  const text = read.filter((c) => roleOf(c) === "text").map((c) => c.name);
  if (text.length) out.push(say.notChecked.text(list(text, 3)));
  const excluded = s.settings.exclude.filter((x) => read.some((c) => c.name === x)).length;
  if (excluded) out.push(say.notChecked.excluded(num(excluded, "en")));
  const unread = s.columns.length - read.length;
  if (unread && s.phase === "done") out.push(say.notChecked.unread(num(unread, "en")));
  // Checks turned off, by name.
  const off = (s.analysis.ran ?? []).filter((r) => r.state === "off").map((r) => (ruleNames[r.id] ?? r.id).toLowerCase());
  if (off.length) out.push(say.notChecked.off(off.join(", ")));
  return out.length ? say.notChecked.lead(out) : null;
}

/** What changed since the file was last checked the same way: new, gone, grown, and its rows. */
export function sinceText(s: State, say: Say, locale: string): string | null {
  const x = s.since;
  if (!x || s.phase !== "done" || s.whole?.phase === "running") return null;
  const n = (k: number) => num(k, locale);
  const date = new Date(x.at).toLocaleString(locale, { dateStyle: "medium", timeStyle: "short" });
  const parts: string[] = [];
  if (x.fresh.length) parts.push(say.sinceNew(n(x.fresh.length)));
  if (x.gone.length) parts.push(say.sinceGone(n(x.gone.length), [...new Set(x.gone.map((g) => ((say.kinds as Record<string, string | undefined>)[g.kind] ?? g.kind) + (g.column && g.kind !== "order" ? ` · ${g.column}` : "")))].slice(0, 4).join(", ")));
  if (x.grew.length) parts.push(say.sinceGrew(n(x.grew.length)));
  if (x.rows[0] !== x.rows[1]) parts.push(say.sinceRows(n(x.rows[0]), n(x.rows[1])));
  return parts.length ? say.since(date, parts) : say.sameAsBefore(date);
}

/** Text in quotes, with spaces at either end made visible. */
const quote = (x: string) => `“${x.replace(/^ +| +$/g, (m) => "␣".repeat(m.length))}”`;

/** Names in a list, the first few and how many more. */
const list = (names: string[], most = 6) => (names.length > most ? `${names.slice(0, most).map(vn).join(", ")} … (+${names.length - most})` : names.map(vn).join(", "));

/** An issue in words. */
export function issueText(i: Issue, say: Say, s: State, locale: string): string {
  const n = (x: number) => num(x, locale);
  const p = i.p as Record<string, any>;
  const raw = i.column ?? "";
  const col = raw ? vn(raw) : "";
  const dtype = s.columns.find((c) => c.name === raw)?.dtype ?? "";
  const v = (x: number) => format(x, dtype, locale);
  const freq = s.plan?.shape.frequency ?? null;
  const t = (x: number, d = String(p.dtype ?? dtype)) => formatTime(x, d, freq, locale);
  const g = s.analysis?.grouping?.groups ? groupName(s.settings, locale) : null;
  switch (i.kind) {
    case "missing-code":
      if ((p.columns as string[] | undefined)?.length) return say.missingCodeMany(n(i.count), v(p.value), n((p.columns as string[]).length), list(p.columns as string[]));
      return say.missingCode(n(i.count), v(p.value), col, v(p.low), v(p.high));
    case "at-bound":
      return p.columns ? say.atBoundMany(n((p.columns as string[]).length), list(p.columns as string[])) : say.atBound(n(i.count), v(p.value), col, p.side === "low");
    case "off-scale":
      return say.offScale(n(i.count), (p.values as number[]).map(v).join(", "), col, v(p.low), v(p.high));
    case "text-variants":
      return say.textVariants(
        col,
        (p.groups as [string, number][][])
          .slice(0, 3)
          .map((l) => say.variant(quote(l[0][0]).slice(1, -1), l.slice(1, 4).map(([x, k]) => `${quote(x)} (${n(k)})`).join(", ")))
          .join("; "),
      );
    case "misspelt":
      return say.misspelt(col, (p.pairs as [string, number, string, number][]).slice(0, 3).map(([a, k, b]) => say.looksLike(a, n(k), b)).join("; "));
    case "numbers-as-text":
      return say.numbersAsText(col, (p.others as string[]).length ? (p.others as string[]).map(quote).join(", ") : null);
    case "identical": {
      const others = (p.others as string[] | undefined) ?? [raw];
      return others.length > 1 ? say.identicalMany(list(others), vn(String(p.other))) : say.identical(col, vn(String(p.other)));
    }
    case "constant":
      return say.constant(col, v(p.value));
    case "placeholder-date":
      return say.placeholderDate(n(i.count), col, String(p.date));
    case "missing-stretch":
      return say.missingStretch(col, t(p.from), t(p.to), !!p.before, !!p.after);
    case "mostly-missing": {
      const cols = p.columns as string[];
      return cols.length > 1 ? say.mostlyMissingMany(n(cols.length), list(cols), `${Math.floor(p.share * 100)}%`) : say.mostlyMissing(col, `${Math.round(p.share * 100)}%`);
    }
    case "thin-periods":
      return say.thinPeriods((p.periods as [number, number, number][]).map(([x, k, of]) => say.rowsOf(t(x), n(k), n(of))).join(", ") + (p.more ? ` …` : ""), vn(p.entity ?? ""), p.frequency);
    case "frequency-change":
      return say.frequencyChange(col, say.stepNames[p.before] ?? p.before, say.stepNames[p.after] ?? p.after, t(p.from));
    case "not-constant":
      return say.notConstant(n(i.count), col, n(Number(p.entities)), n(Number(p.of)), vn(s.plan?.shape.entity ?? ""));
    case "mixed-frequencies":
      return say.mixedFrequencies(col, (p.steps as [string, number][]).map(([k, c]) => say.stepCount(n(c), say.stepNames[k] ?? k)).join(", "), vn(p.entity ?? s.plan?.shape.entity ?? ""));
    case "total":
      return say.total(n(i.count), col, (p.parts as string[]).map(vn).join(" + "), n(Number(p.compared)));
    case "out-of-order":
      return say.outOfOrder(n(i.count), col, g);
    case "crowded-periods":
      return say.crowdedPeriods((p.periods as [number, number, number][]).map(([x, k, of]) => say.rowsOver(t(x), n(k), n(of))).join(", ") + (p.more ? ` …` : ""), vn(p.entity ?? ""), p.frequency);
    case "gaps":
      return say.gaps(n(p.entities), n(p.of), col, n(i.count), p.frequency);
    case "level-shift": {
      const r = p.shift ?? p.ratio;
      return say.levelShift(col, t(p.from), times(Number(r.toPrecision(2)), locale), !!p.shift);
    }
    case "values": {
      const said = valuesText(i, say, s, locale, col, g);
      const mean = p.mean as [number, number] | undefined;
      const sd = p.sd as [number, number] | undefined;
      const r3 = (x: number) => v(Number(x.toPrecision(3)));
      // Where they are: in how many series, when more than one value.
      // Where they are: in how many series and periods, when more than one value of one column.
      const one = i.count > 1 && !(p.columns as string[] | undefined)?.length;
      const k = one && g && Number(p.series) > 0 ? n(Number(p.series)) : null;
      const periods = one && freq && freq !== "irregular" && Number(p.periods) > 0 && s.columns.find((c) => c.name === raw)?.role !== "time" ? n(Number(p.periods)) : null;
      const said2 = say.spreadOver(k, k ? g : null, periods, freq ?? "regular");
      const where = said2 ? ` ${said2}` : "";
      return (mean ? `${said} ${say.meanMoves(col, r3(mean[0]), r3(mean[1]), sd ? [r3(sd[0]), r3(sd[1])] : null)}` : said) + where;
    }
    case "rows":
      return say.rows(n(i.count), g);
    case "repeated-keys":
      return i.weight === 1 ? say.keyShared(`${Math.round(p.share * 100)}%`, vns(p.key as string[])) : say.repeatedKeys(n(p.sets), vns(p.key as string[]), n(i.count));
    case "repeated-rows":
      return say.repeatedRows(n(i.count), n(p.sets)) + (p.events ? ` ${say.copiesAtOneMoment}` : "");
    case "order":
      return say.order(n(i.count), ordersText(p.orders as [string, string][], say), n(p.compared));
    case "carried-forward":
      return say.carriedForward(n(i.count), col, n(p.least), n(p.runs), n(p.longest), g && p.series ? n(p.series) : null, g, freq ?? "regular");
    case "zeros-lost": {
      return say.zerosLost(n(i.count), col, n(p.length), (p.examples as [string, string][]).map(([a, b]) => say.padded(quote(a), quote(b))).join(", "), p.both ? n(p.both) : null);
    }
  }
}

/** A finding about values, in words: by its reason. */
function valuesText(i: Issue, say: Say, s: State, locale: string, col: string, g: string | null): string {
  const n = (x: number) => num(x, locale);
  const p = i.p as Record<string, any>;
  const raw = i.column ?? "";
  // Columns told together: named as one where the sentence is the same.
  const together = p.columns as string[] | undefined;
  const cols = together && together.length > 1 ? say.inColumns(n(together.length), list(together)) : col;
  switch (p.reason) {
    case "sign":
      return say.valuesSign(n(i.count), col);
    case "shift":
      return say.valuesShift(n(i.count), cols, (p.ratios as [number, number][]).slice(0, 3).map(([r, k]) => (p.ratios.length > 1 ? `${times(r, locale)} (${n(k)})` : times(r, locale))).join(", "));
    case "spike":
      return say.valuesSpike(n(i.count), cols);
    case "pair":
      return say.valuesPair(n(i.count), col, vn(String(p.other)));
    default: {
      if (together && together.length > 1) return say.valuesFarTogether(n(i.count), n(together.length), list(together), g);
      return say.valuesFar(n(i.count), col, g, s.columns.find((c) => c.name === raw)?.role === "time");
    }
  }
}

/** What to do about an issue. */
export function issueNext(i: Issue, say: Say, locale: string): string {
  const p = i.p as Record<string, any>;
  const key: NextKey = i.kind === "values" ? (p.reason as NextKey) : i.kind === "repeated-keys" && i.weight === 1 ? "key-shared" : i.kind;
  const f = say.next[key] as Say["next"][NextKey] | undefined;
  // A family of columns is named whole: what to do is the same for each.
  const cols = p.columns as string[] | undefined;
  const named = cols && cols.length > 1 ? list(cols) : i.column ? vn(i.column) : "";
  return f ? f(named, p.value !== undefined ? num(p.value, locale) : "") : "";
}

/** What a view can do about a large file. */
export interface LargeActions {
  go(kind: "quick" | "whole"): void;
  checkWhole(): void;
  stopWhole(): void;
}

/** Before a long check: what the file is, and the kinds of check with about how long each takes. */
export function askCard(s: State, w: Words, act: LargeActions): HTMLElement | null {
  const ask = s.ask;
  if (s.phase !== "ask" || !ask) return null;
  const cols = s.columns.filter((c) => c.role !== "unread").length + Math.min(60, s.columns.filter((c) => c.role === "unread").length);
  const time = (x: number | null) => (x === null ? w.estimating : w.about(x));
  const choice = (label: string, sub: string, seconds: number | null, primary: boolean, onclick: () => void) =>
    h("button", { type: "button", class: `uv-choice${primary ? " primary" : ""}`, onclick }, h("b", null, label), h("span", null, sub), h("span", { class: "uv-muted" }, time(seconds)));
  return h(
    "div",
    { class: "uv-ask", role: "group", "aria-label": w.askTitle(s.total, cols) },
    h("div", { class: "uv-ask-title" }, w.askTitle(s.total, cols)),
    h("div", { class: "uv-muted" }, w.askBody),
    h(
      "div",
      { class: "uv-choices" },
      ask.fits
        ? choice(w.fitsCheck, w.quickSub(s.total, s.total), ask.quick, true, () => act.go("quick"))
        : [
            choice(w.quickCheck, w.quickSub(quickRows(s), s.total), ask.quick, true, () => act.go("quick")),
            ask.whole !== null || ask.quick === null ? choice(w.wholeCheck, w.wholeSub, ask.whole, false, () => act.go("whole")) : null,
          ],
    ),
  );
}

/** How many rows a quick check reads, before it has read them. */
function quickRows(s: State): number {
  const cols = s.columns.filter((c) => c.role !== "unread").length + 4 * Math.min(60, s.columns.filter((c) => c.role === "unread").length);
  return Math.max(1, Math.min(s.total, Math.floor(20_000_000 / Math.max(1, cols))));
}

/** After checking the rows read of a large file: the offer to check every row, its progress, or what it did. */
export function wholeBar(s: State, w: Words, act: LargeActions, canScan: boolean): HTMLElement | null {
  const whole = s.whole;
  if (whole?.phase === "running") {
    const share = s.total ? Math.min(1, whole.done / s.total) : 0;
    return h(
      "div",
      { class: "uv-whole running" },
      h("div", { class: "uv-progress", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": String(s.total), "aria-valuenow": String(whole.done) }, h("span", { style: { width: `${share * 100}%` } })),
      h("button", { type: "button", class: "uv-secondary small", onclick: () => act.stopWhole() }, w.stop),
    );
  }
  if (whole?.phase === "failed") return h("div", { class: "uv-whole error" }, w.wholeFailed(whole.error));
  if (whole || !canScan || s.phase !== "done" || s.rows >= s.total) return null;
  return h(
    "div",
    { class: "uv-whole" },
    h("span", { class: "uv-muted" }, w.wholeOffer(s.rows, s.total)),
    h("button", { type: "button", class: "uv-secondary small", onclick: () => act.checkWhole() }, w.wholeCheck, s.wholeSeconds !== null ? ` · ${w.about(s.wholeSeconds)}` : ""),
  );
}

/** Put text on the clipboard, in a webview that may not allow the async way. */
export async function copyText(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = h("textarea", { style: { position: "fixed", opacity: "0" } }, text);
    document.body.append(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }
}

export interface IssueListOptions {
  say: Say;
  state: State;
  locale: string;
  /** Show a row's cell in the grid. */
  show(row: number, column?: string): void;
  /** Open the full list behind an issue. */
  drill?(i: Issue): void;
  /** Filter the grid to the rows a condition picks out, where the host can. */
  filter?(condition: string): void;
  /** Issues open, by index; changed in place. */
  open?: Set<number>;
  /** Each item's place among all the issues, where this list shows some of them. */
  index?: number[];
  /** Mark an issue fine for this file (or, with `fine` false, show it again). */
  dismiss?(i: Issue, fine: boolean): void;
  /** Whether these are issues already marked fine. */
  dismissed?: boolean;
  /** How many an issue counted when marked fine, where it has grown since. */
  was?(i: Issue): number | null;
  /** When given, an item opens this instead of unfolding (the narrow tab). */
  select?(i: Issue, index: number): void;
}

/** Beside an issue: new since the last check of the file, or how many it counted then where it has grown. */
function sinceTag(i: Issue, o: IssueListOptions): HTMLElement | null {
  const x = o.state.since;
  if (!x || o.dismissed) return null;
  const key = issueKey(i);
  if (x.fresh.includes(key)) return h("span", { class: "uv-scope uv-new", title: o.say.newHint }, o.say.newTag);
  const then = x.grew.find(([k]) => k === key);
  return then && o.was?.(i) == null ? h("span", { class: "uv-scope" }, o.say.wasTag(num(then[1], o.locale))) : null;
}

/** A fix to paste, where the issue has a plain one: in the language last chosen, the others a click away. */
function fixBlock(i: Issue, o: IssueListOptions, redraw: () => void): HTMLElement | null {
  const dtypeOf = (c: string) => o.state.columns.find((x) => x.name === c)?.dtype ?? "";
  const lang = fixLanguage();
  const code = fixCode(i, lang, dtypeOf);
  if (code === null) return null;
  return h(
    "div",
    { class: "uv-fix" },
    h(
      "div",
      { class: "uv-fix-head" },
      h("span", { class: "uv-muted" }, o.say.fixIn),
      h(
        "span",
        { class: "uv-seg small" },
        FIX_LANGUAGES.map(([k, label]) =>
          h("button", { type: "button", class: k === lang ? "on" : "", "data-lang": k, onclick: () => (setFixLanguage(k), redraw()) }, label),
        ),
      ),
      h(
        "button",
        {
          type: "button",
          class: "uv-secondary small",
          onclick: async (e: Event) => {
            await copyText(code);
            (e.target as HTMLElement).textContent = o.say.copied;
          },
        },
        o.say.copyFix,
      ),
    ),
    h("pre", { class: "uv-fix-code" }, code),
  );
}

/** The issues as a list, most pressing first; each unfolds into what to do, examples and a condition. */
export function issueList(issues: Issue[], o: IssueListOptions): HTMLElement {
  const open = o.open ?? new Set<number>();
  const list = h("ul", { class: "uv-issues" });
  const draw = () => {
    list.replaceChildren(
      ...issues.map((i, k) => {
        const isOpen = open.has(k) && !o.select;
        const head = h(
          "button",
          {
            type: "button",
            class: "uv-issue-head",
            "aria-expanded": o.select ? null : String(isOpen),
            onclick: () => {
              if (o.select) return o.select(i, k);
              if (open.has(k)) open.delete(k);
              else open.add(k);
              draw();
            },
          },
          h("span", { class: `uv-dot w${i.weight}` }),
          h(
            "span",
            { class: "uv-issue-text" },
            issueText(i, o.say, o.state, o.locale),
            o.was?.(i) != null ? h("span", { class: "uv-scope" }, o.say.grewSince(o.was!(i)!)) : null,
            sinceTag(i, o), (i.p as { scope?: string }).scope === "sample" ? h("span", { class: "uv-scope", title: o.say.rowsReadHint }, o.say.rowsReadTag) : null),
          h("span", { class: "go", "aria-hidden": "true" }, o.select ? "→" : isOpen ? "▾" : "▸"),
        );
        const tag = { "data-index": String(o.index ? o.index[k] : k), "data-kind": i.kind === "values" ? `values:${String((i.p as { reason: string }).reason)}` : i.kind, "data-column": i.column ?? "", "data-weight": String(i.weight) };
        if (!isOpen) return h("li", { class: "uv-issue", ...tag }, head);
        const next = issueNext(i, o.say, o.locale);
        const examples = [...new Set(i.rows)].slice(0, 12);
        // In a family of columns, each example row's own column.
        const cellColumn = new Map(((i.p as { cells?: [number, string][] }).cells ?? []).map(([r, c]) => [r, c]));
        const large = o.state.total > 2_000_000;
        return h(
          "li",
          { class: "uv-issue open", ...tag },
          head,
          h(
            "div",
            { class: "uv-issue-body" },
            next ? h("div", { class: "uv-next" }, next) : null,
            fixBlock(i, o, draw),
            o.dismiss
              ? h(
                  "div",
                  { class: "uv-dismiss" },
                  h("button", { type: "button", class: "uv-link", onclick: () => o.dismiss!(i, !o.dismissed) }, o.dismissed ? o.say.showAgain : o.say.markFine),
                  o.dismissed ? null : h("span", { class: "uv-muted" }, o.say.markFineHint),
                )
              : null,
            examples.length
              ? h(
                  "div",
                  { class: "uv-examples" },
                  h("span", { class: "uv-muted" }, `${o.say.examples}:`),
                  examples.map((r) => h("button", { type: "button", class: "uv-rowlink", title: o.state.columns.length ? "" : "", onclick: () => o.show(r, cellColumn.get(r) ?? i.column) }, (r + 1).toLocaleString(o.locale))),
                )
              : null,
            i.condition
              ? h(
                  "div",
                  { class: "uv-cond" },
                  h("code", { class: "uv-condition" }, i.condition),
                  h(
                    "button",
                    {
                      type: "button",
                      class: "uv-secondary small",
                      onclick: async (e: Event) => {
                        await copyText(i.condition!);
                        (e.target as HTMLElement).textContent = o.say.copied;
                      },
                    },
                    o.say.copy,
                  ),
                  o.filter ? h("button", { type: "button", class: "uv-secondary small", title: large ? o.say.largeFilter : null, onclick: () => o.filter!(i.condition!) }, o.say.showRows) : null,
                )
              : null,
            i.drill && o.drill ? h("button", { type: "button", class: "uv-link", onclick: () => o.drill!(i) }, `${o.say.seeAll} →`) : null,
          ),
        );
      }),
    );
  };
  draw();
  return list;
}

