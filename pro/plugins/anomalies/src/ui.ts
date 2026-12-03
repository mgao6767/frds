// What the tab and the page share: a small way to build elements, how values
// and reasons read, what is worth pointing at, and the styles.

import { FIX_LANGUAGES, fixCode, fixLanguage, setFixLanguage } from "./fix.ts";
import { VALUE_CUT, type Analysis, type Issue, type Observation, type Shape, type ValueFinding } from "./types.ts";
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

export interface Insight {
  text: string;
  /** How much attention: 3 for likely mistakes, 1 for things to look at. */
  weight: 1 | 2 | 3;
  filter?: Filter;
  tab?: "values" | "observations" | "repeats";
}

/** The few things most worth looking at, most pressing first. */
export function insights(a: Analysis, settings: Settings, w: Words, locale: string): Insight[] {
  const out: Insight[] = [];
  // A group only when rows were grouped: a key of tiny groups compares with the column.
  const g = a.grouping && a.grouping.groups > 0 ? groupName(settings, locale) : null;
  // A key that many rows share is likely incomplete, not a sign of copies.
  if (a.repeatedKeys?.sets) {
    const share = a.repeatedKeys.rows / Math.max(1, a.rows);
    out.push(
      share > 0.2
        ? { text: w.insightKeyShared(a.repeatedKeys.key.map(vn), share), weight: 1, tab: "repeats" }
        : { text: w.insightRepeatedKeys(a.repeatedKeys.sets, a.repeatedKeys.key.map(vn)), weight: 3, tab: "repeats" },
    );
  }
  if (a.repeatedRows?.sets) out.push({ text: w.insightRepeatedRows(a.repeatedRows.rows), weight: 3, tab: "repeats" });
  const shifts = a.values.filter((f) => matches(f, { kind: "shift" }));
  if (shifts.length) {
    const ratios = new Map<number, number>();
    for (const f of shifts) {
      const r = (f.reason as { ratio: number }).ratio;
      ratios.set(r, (ratios.get(r) ?? 0) + 1);
    }
    const common = [...ratios].sort((x, y) => y[1] - x[1])[0][0];
    out.push({ text: w.insightShift(shifts.length, times(common, "en")), weight: 3, filter: { kind: "shift" }, tab: "values" });
  }
  const signs = new Map<string, number>();
  for (const f of a.values) if (f.reason.kind === "sign") signs.set(f.column, (signs.get(f.column) ?? 0) + 1);
  for (const [c, k] of [...signs].sort((x, y) => y[1] - x[1]).slice(0, 2)) out.push({ text: w.insightSign(k, vn(c)), weight: 3, filter: { kind: "sign", column: c }, tab: "values" });
  const spikes = a.values.filter((f) => f.reason.kind === "spike" && f.reason.ratio === null).length;
  if (spikes) out.push({ text: w.insightSpike(spikes), weight: 2, filter: { kind: "spike" }, tab: "values" });
  const pairs = a.values.filter((f) => f.reason.kind === "pair").length;
  if (pairs) out.push({ text: w.insightPair(pairs), weight: 2, filter: { kind: "pair" }, tab: "values" });
  if (a.observations?.length) out.push({ text: w.insightRows(a.observations.length, g), weight: 2, tab: "observations" });
  const top = a.byColumn[0];
  if (top && a.valuesTotal >= 5 && top.values / a.valuesTotal >= 0.25) {
    out.push({ text: w.insightColumn(vn(top.column), top.values, top.values / a.valuesTotal), weight: 1, filter: { column: top.column }, tab: "values" });
  }
  const tg = a.byGroup[0];
  const next = a.byGroup[1];
  if (g && tg && tg.values + tg.observations >= 3 && (!next || tg.values + tg.observations >= 2 * (next.values + next.observations))) {
    out.push({ text: w.insightGroup(g, tg.label, tg.values + tg.observations, tg.rows), weight: 1, filter: { group: tg.group }, tab: "values" });
  }
  return out.slice(0, 7);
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

export const CSS = `
.uv { --uv-hot: #d1453b; --uv-warm: #e08a1e; --uv-mild: #c9a227; --uv-ok: #2f9e5f; --uv-card: var(--bg-alt, #f6f7f9);
  font-size: 12.5px; color: var(--fg); }
:root[data-theme="dark"] .uv, .uv.dark { --uv-hot: #f0675d; --uv-warm: #f0a54a; --uv-mild: #d8bd4e; --uv-ok: #4cc477; }
.uv button { font: inherit; color: inherit; }
.uv .uv-muted { color: var(--muted); }
.uv .uv-scope { margin-left: 6px; font-size: 11px; padding: 0 5px; border-radius: 8px; border: 1px solid var(--border, rgba(127,127,127,0.35)); color: var(--muted); white-space: nowrap; vertical-align: 1px; }
.uv .uv-ask { display: grid; gap: 8px; padding: 14px; border: 1px solid var(--border, rgba(127,127,127,0.3)); border-radius: 8px; background: var(--uv-card); }
.uv .uv-ask-title { font-weight: 600; }
.uv .uv-choices { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
.uv .uv-choice { display: grid; gap: 2px; text-align: left; padding: 10px 12px; min-width: 200px; flex: 1; border-radius: 8px; border: 1px solid var(--border, rgba(127,127,127,0.35)); background: var(--bg, transparent); color: inherit; cursor: pointer; font: inherit; }
.uv .uv-choice:hover { border-color: var(--accent); }
.uv .uv-choice.primary { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
.uv .uv-whole { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.uv .uv-whole.error { color: var(--uv-hot); }
.uv .uv-whole > button { flex: none; width: auto; }
.uv .uv-progress { flex: 1; min-width: 120px; height: 6px; border-radius: 3px; background: var(--uv-card); border: 1px solid var(--border, rgba(127,127,127,0.25)); overflow: hidden; }
.uv .uv-progress > span { display: block; height: 100%; background: var(--accent); transition: width 0.3s; }
.uv code.uv-var { font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 0.92em; padding: 0 0.3em; border-radius: 3px; background: var(--uv-card); border: 1px solid var(--border, rgba(127,127,127,0.25)); color: inherit; white-space: nowrap; text-transform: none; letter-spacing: normal; font-weight: 500; }
.uv .uv-link { background: none; border: 0; padding: 0; color: var(--accent); cursor: pointer; }
.uv .uv-link:hover { text-decoration: underline; }
.uv .uv-primary { display: inline-flex; align-items: center; justify-content: center; gap: 6px; padding: 6px 12px; border-radius: 6px;
  border: 1px solid var(--accent); background: var(--accent); color: #fff; cursor: pointer; font-weight: 600; }
.uv .uv-primary:hover { filter: brightness(1.08); }

/* Segmented choices. */
.uv .uv-seg { display: inline-flex; border: 1px solid var(--border); border-radius: 7px; overflow: hidden; background: var(--bg); flex-wrap: wrap; }
.uv .uv-seg button { border: 0; background: none; padding: 5px 11px; cursor: pointer; white-space: nowrap; border-right: 1px solid var(--border); }
.uv .uv-seg button:last-child { border-right: 0; }
.uv .uv-seg button:hover { background: var(--bg-hover); }
.uv .uv-seg button.on { background: var(--bg-selected); color: var(--fg); font-weight: 600; }

/* Chips. */
.uv .uv-chip { display: inline-flex; align-items: center; gap: 4px; padding: 2px 4px 2px 9px; border-radius: 999px; background: var(--bg-selected); font-weight: 600; }
.uv .uv-chip button { border: 0; background: none; cursor: pointer; padding: 0 5px; border-radius: 999px; color: var(--muted); }
.uv .uv-chip button:hover { background: var(--bg-hover); color: var(--fg); }
.uv .uv-tag { font-size: 11px; color: var(--muted); border: 1px solid var(--border); border-radius: 4px; padding: 0 4px; margin-left: 4px; font-weight: 400; }
.uv select { font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 4px 6px; max-width: 100%; }

/* Strength. */
.uv .uv-level { display: inline-block; min-width: 52px; text-align: center; padding: 1px 7px; border-radius: 999px; font-size: 11.5px; font-weight: 600; flex: none; }
.uv .uv-level.high { background: color-mix(in srgb, var(--uv-hot) 18%, transparent); color: var(--uv-hot); }
.uv .uv-level.medium { background: color-mix(in srgb, var(--uv-warm) 18%, transparent); color: var(--uv-warm); }
.uv .uv-level.low { background: var(--bg-hover); color: var(--muted); }
.uv .uv-warn { padding: 8px 12px; border-radius: 7px; background: color-mix(in srgb, var(--uv-warm) 14%, transparent); border: 1px solid color-mix(in srgb, var(--uv-warm) 45%, transparent); }
.uv .uv-legend { display: flex; gap: 12px; flex-wrap: wrap; color: var(--muted); font-size: 11.5px; margin: -2px 0 8px; }
.uv .uv-legend span { display: inline-flex; align-items: center; gap: 5px; }
.uv .uv-legend .uv-dot { margin-top: 0; }
.uv .uv-insights li .go { margin-left: auto; color: var(--accent); white-space: nowrap; padding-left: 8px; }
.uv .uv-secondary { display: inline-flex; align-items: center; justify-content: center; gap: 6px; padding: 5px 12px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--fg); cursor: pointer; font-weight: 600; }
.uv .uv-secondary:hover { border-color: var(--accent); color: var(--accent); }

/* Insights. */
.uv .uv-insights { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.uv .uv-insights li { display: flex; gap: 9px; align-items: flex-start; padding: 8px 10px; border-radius: 7px; background: var(--uv-card); border: 1px solid transparent; line-height: 1.4; }
.uv .uv-insights li.act { cursor: pointer; }
.uv .uv-insights li.act:hover { border-color: var(--border); background: var(--bg-hover); }
.uv .uv-dot { width: 8px; height: 8px; border-radius: 50%; margin-top: 5px; flex: none; }
.uv .uv-dot.w3 { background: var(--uv-hot); }
.uv .uv-dot.w2 { background: var(--uv-warm); }
.uv .uv-dot.w1 { background: var(--accent); }
.uv .uv-dot.ok { background: var(--uv-ok); }

/* Lists of findings. */
.uv .uv-find { list-style: none; margin: 0; padding: 0; }
.uv .uv-find li { padding: 7px 10px; border-bottom: 1px solid var(--border); cursor: pointer; display: grid; gap: 2px; }
.uv .uv-find li:hover, .uv .uv-find li:focus { background: var(--bg-hover); outline: none; }
.uv .uv-find .top { display: flex; align-items: center; gap: 8px; min-width: 0; }
.uv .uv-find .what { font-family: var(--mono, monospace); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; min-width: 0; }
.uv .uv-find .where { color: var(--muted); white-space: nowrap; }
.uv .uv-find .why { color: var(--muted); line-height: 1.35; }

/* The tab beside the schema. */
.uv-panel { display: flex; flex-direction: column; min-height: 0; }
.uv-panel .uv-head { padding: 10px; display: grid; gap: 8px; border-bottom: 1px solid var(--border); }
.uv-panel .uv-status { color: var(--muted); line-height: 1.35; }
.uv-panel .uv-counts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
.uv-panel .uv-count { background: var(--uv-card); border-radius: 7px; padding: 6px 8px; cursor: pointer; border: 1px solid transparent; min-width: 0; text-align: left; }
.uv-panel .uv-count:hover { border-color: var(--border); }
.uv-panel .uv-count b { display: block; font-size: 17px; line-height: 1.2; }
.uv-panel .uv-count > span { color: var(--muted); font-size: 11px; display: flex; gap: 4px; align-items: center; line-height: 1.25; }
.uv-panel .uv-count .uv-dot { margin-top: 0; width: 6px; height: 6px; }
.uv-panel .uv-compare { display: grid; gap: 4px; }
.uv-panel .uv-compare select { width: 100%; }
.uv-panel .uv-section { padding: 10px 10px 4px; font-weight: 600; display: flex; justify-content: space-between; align-items: baseline; }
.uv-panel .uv-insights { padding: 0 10px; gap: 4px; }
.uv-panel .uv-insights li { padding: 6px 8px; }
.uv-panel .uv-secondary { width: 100%; }
.uv-panel .uv-legend { padding: 0 10px; }
.uv-panel .uv-pad { padding: 0 10px; }
.uv-panel .uv-issue-head { padding: 6px 8px; }

/* The page of its own. */
.uv-page { max-width: 1240px; margin: 0 auto; padding: 22px 28px 40px; display: grid; gap: 18px; }
.uv-page h1 { font-size: 20px; margin: 0; display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }
.uv-page h1 .uv-muted { font-weight: 400; font-size: 14px; }
.uv-page h2 { font-size: 13px; margin: 0 0 8px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }
.uv-page .uv-status { color: var(--muted); }
.uv-page .uv-card { background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.uv-page .uv-controls { display: grid; grid-template-columns: max-content 1fr; gap: 12px 18px; align-items: center; }
.uv-page .uv-controls > .lbl { color: var(--muted); }
.uv-page .uv-controls .ctl { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; min-width: 0; }
.uv-page .uv-controls .note { grid-column: 2; color: var(--muted); margin-top: -6px; }
.uv-page .uv-picks { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 4px 12px; grid-column: 1 / -1; padding: 10px; background: var(--uv-card); border-radius: 8px; }
.uv-page .uv-picks { grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); }
.uv-page .uv-picks-note { grid-column: 1 / -1; margin-bottom: 4px; }
.uv-page .uv-pick { display: flex; gap: 6px; align-items: center; min-width: 0; flex-wrap: wrap; }
.uv-page .uv-pick-why { flex-basis: 100%; padding-left: 22px; margin-top: -3px; font-size: 11px; color: var(--muted); }
.uv-page .uv-pick-name { flex: 1; min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.uv-page .uv-pick select { font-size: 12px; padding: 2px 4px; }
.uv-page .uv-pick select.set { border-color: var(--accent); }
.uv-page .uv-status-line { display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; }
.uv-page .uv-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.uv-page .uv-stat { text-align: left; background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; cursor: pointer; display: grid; gap: 2px; }
.uv-page .uv-stat:hover { border-color: var(--accent); }
.uv-page .uv-stat.on { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
.uv-page .uv-stat b { font-size: 26px; line-height: 1.1; font-weight: 650; }
.uv-page .uv-stat b.zero { color: var(--uv-ok); }
.uv-page .uv-stat b.none { color: var(--muted); font-size: 18px; font-weight: 500; line-height: 1.6; }
.uv-page .uv-stat .t { font-weight: 600; }
.uv-page .uv-stat .s { color: var(--muted); font-size: 12px; }
.uv-page .uv-two { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; align-items: start; }
.uv-page .uv-two.one { grid-template-columns: 1fr; }
.uv-page .uv-top { display: grid; gap: 6px; }
.uv-page .uv-bars { display: grid; gap: 3px; }
.uv-page .uv-bar { display: grid; grid-template-columns: minmax(70px, 38%) 1fr max-content; gap: 8px; align-items: center; padding: 3px 6px; border-radius: 5px; cursor: pointer; border: 0; background: none; text-align: left; }
.uv-page .uv-bar:hover, .uv-page .uv-bar.on { background: var(--bg-hover); }
.uv-page .uv-bar .n { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.uv-page .uv-bar .b { height: 8px; border-radius: 4px; background: var(--bg-hover); overflow: hidden; }
.uv-page .uv-bar .b > span { display: block; height: 100%; background: var(--uv-warm); border-radius: 4px; }
.uv-page .uv-bar .c { color: var(--muted); font-variant-numeric: tabular-nums; }
.uv-page .uv-tabs { display: flex; gap: 2px; border-bottom: 1px solid var(--border); align-items: flex-end; flex-wrap: wrap; }
.uv-page .uv-tabs > button { border: 0; background: none; padding: 7px 12px; cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -1px; color: var(--muted); }
.uv-page .uv-tabs > button.on { color: var(--fg); border-bottom-color: var(--accent); font-weight: 600; }
.uv-page .uv-tabs .uv-filter { margin-left: auto; margin-bottom: 5px; }
.uv-page table { width: 100%; border-collapse: collapse; }
.uv-page th { text-align: left; font-weight: 600; color: var(--muted); padding: 6px 8px; border-bottom: 1px solid var(--border); white-space: nowrap; }
.uv-page td { padding: 7px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
.uv-page tbody tr { cursor: pointer; }
.uv-page tbody tr:hover { background: var(--bg-hover); }
.uv-page td.mono { font-family: var(--mono, monospace); white-space: nowrap; }
.uv-page td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--muted); }
.uv-page td.row { font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--accent); }
.uv-page tbody tr:hover td.row { text-decoration: underline; }
.uv-page .uv-info { cursor: help; }
.uv-page td.why { color: var(--muted); }
.uv-page .uv-shares { display: flex; height: 8px; border-radius: 4px; overflow: hidden; width: 140px; background: var(--bg-hover); margin-top: 4px; }
.uv-page .uv-shares > span:nth-child(1) { background: var(--uv-hot); }
.uv-page .uv-shares > span:nth-child(2) { background: var(--uv-warm); }
.uv-page .uv-shares > span:nth-child(3) { background: var(--uv-mild); }
.uv-page .uv-cells { display: flex; gap: 4px; flex-wrap: wrap; }
.uv-page .uv-cells span { font-family: var(--mono, monospace); background: var(--uv-card); border-radius: 4px; padding: 1px 6px; }
.uv-page .uv-more { margin-top: 10px; }
.uv-page .uv-empty { padding: 18px 8px; color: var(--muted); }
@media (max-width: 900px) { .uv-page .uv-stats { grid-template-columns: repeat(2, 1fr); } .uv-page .uv-two { grid-template-columns: 1fr; } }
`;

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
  if (a.repeatedKeys && a.repeatedKeys.sets === 0 && a.repeatedKeys.key.length) out.push(say.fine.oneRowPer(vns(a.repeatedKeys.key, " × ")));
  if (a.repeatedRows && a.repeatedRows.sets === 0) out.push(say.fine.noCopies);
  if (used("measure") && !kinds.has("missing-code")) out.push(say.fine.noCodes);
  if (used("code") && !kinds.has("off-scale")) out.push(say.fine.onScale);
  if ((used("category") || used("text")) && !kinds.has("text-variants") && !kinds.has("misspelt")) out.push(say.fine.textConsistent);
  const timeType = p.roles.find((r) => r.name === p.shape.time)?.dtype ?? "";
  if (p.shape.time && /DATE|TIME/i.test(timeType) && !kinds.has("placeholder-date") && !a.issues.some((i) => i.kind === "values" && i.column === p.shape.time)) out.push(say.fine.datesInRange);
  // Copies of columns are looked for in the rows read only.
  const whole = s.whole?.phase === "done";
  if (!kinds.has("identical") && a.checked.length > 1 && !whole) out.push(say.fine.noDuplicateColumns);
  // Orders found to hold between columns: what the file keeps without being told.
  const rules = a.rules ?? [];
  if (rules.length) out.push(say.fine.orders(rulesText(rules, say), s.rows < s.total && !whole));
  // Read in blocks from a large file: said of the rows read, not of the file.
  return out.length ? say.fine.lead(out, s.rows < s.total && !whole) : null;
}

/**
 * Orders between columns in words. Where they make layers, each column of one
 * below each of the next (low below open and close, both below high), as one
 * chain: "low ≤ open / close ≤ high"; else each rule, the first few.
 */
export function rulesText(rules: [string, string][], say: Say): string {
  const nodes = [...new Set(rules.flat())];
  const level = new Map<string, number>();
  const at = (x: string, seen = 0): number => {
    if (level.has(x)) return level.get(x)!;
    const below = rules.filter(([, b]) => b === x).map(([a]) => a);
    const k = seen > nodes.length ? 0 : below.length ? 1 + Math.max(...below.map((b) => at(b, seen + 1))) : 0;
    level.set(x, k);
    return k;
  };
  nodes.forEach((x) => at(x));
  const layers: string[][] = [];
  for (const x of nodes) (layers[level.get(x)!] ??= []).push(x);
  const has = (a: string, b: string) => rules.some(([x, y]) => x === a && y === b);
  const full =
    layers.length > 1 &&
    layers.every((l) => l?.length) &&
    rules.length === layers.slice(1).reduce((k, l, i) => k + l.length * layers[i].length, 0) &&
    layers.slice(1).every((l, i) => l.every((b) => layers[i].every((a) => has(a, b))));
  if (full && (layers.length > 2 || rules.length === 1)) return layers.map((l) => l.map(vn).join(" / ")).join(" ≤ ");
  const shown = rules.slice(0, 3).map(([a, b]) => say.rule(vn(a), vn(b)));
  return shown.join(", ") + (rules.length > 3 ? ` … (+${rules.length - 3})` : "");
}

/** What could not be checked, and why: said, so a short list is not taken for a full one. */
export function notCheckedText(s: State, say: Say): string | null {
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
  if (x.gone.length) parts.push(say.sinceGone(n(x.gone.length), [...new Set(x.gone.map((g) => (say.kinds[g.kind] ?? g.kind) + (g.column && g.kind !== "order" ? ` · ${g.column}` : "")))].slice(0, 4).join(", ")));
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
      return say.order(n(i.count), rulesText(p.rules as [string, string][], say), n(p.compared));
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
  const key = i.kind === "values" ? String(p.reason) : i.kind === "repeated-keys" && i.weight === 1 ? "key-shared" : i.kind;
  const f = say.next[key];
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

export const ISSUE_CSS = `
.uv .uv-summary { display: grid; gap: 2px; line-height: 1.45; }
.uv .uv-summary .lead { font-size: 15px; color: var(--fg); }
.uv .uv-summary .more { color: var(--muted); }
.uv .uv-fine { color: var(--muted); line-height: 1.45; padding-left: 1.3em; text-indent: -1.3em; }
.uv .uv-fine::before { content: "✓"; color: var(--uv-ok); font-weight: 600; display: inline-block; width: 1.3em; text-indent: 0; }
.uv .uv-issues { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.uv .uv-context { margin-top: 10px; }
.uv-page .uv-remembered { grid-column: 1 / -1; }
.uv .uv-dismiss { display: flex; gap: 10px; align-items: baseline; margin-top: 6px; }
.uv .uv-scope.uv-new { color: var(--uv-ok); border-color: currentColor; }
.uv .uv-since { color: var(--muted); line-height: 1.45; }
.uv .uv-fix { margin-top: 8px; display: grid; gap: 6px; }
.uv .uv-seg.small button { padding: 2px 9px; font-size: 12px; }
.uv .uv-fix-head { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.uv .uv-fix-code { margin: 0; padding: 8px 10px; border-radius: 6px; background: var(--uv-card); font-family: var(--mono, ui-monospace, monospace); font-size: 12px; white-space: pre-wrap; word-break: break-word; }
.uv-page .uv-card-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.uv-page .uv-card-head h2 { margin: 0; }
.uv .uv-context > summary { cursor: pointer; color: var(--muted, #888); padding: 4px 2px; font-size: 0.95em; }
.uv .uv-context[open] > summary { margin-bottom: 6px; }
.uv .uv-issue { border-radius: 8px; background: var(--uv-card); border: 1px solid transparent; }
.uv .uv-issue.open { border-color: var(--border); background: var(--bg); }
.uv .uv-issue-head { display: flex; gap: 9px; align-items: flex-start; width: 100%; text-align: left; border: 0; background: none; padding: 8px 10px; cursor: pointer; line-height: 1.4; }
.uv .uv-issue-head:hover { background: var(--bg-hover); border-radius: 8px; }
.uv .uv-issue-head .go { margin-left: auto; color: var(--accent); padding-left: 8px; }
.uv .uv-issue-text { flex: 1; min-width: 0; }
.uv .uv-issue-body { padding: 2px 12px 12px 27px; display: grid; gap: 8px; }
.uv .uv-next { color: var(--fg); }
.uv .uv-next::before { content: "→ "; color: var(--accent); }
.uv .uv-examples { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.uv .uv-rowlink { border: 1px solid var(--border); background: var(--bg); border-radius: 5px; padding: 1px 7px; cursor: pointer; color: var(--accent); font-variant-numeric: tabular-nums; }
.uv .uv-rowlink:hover { border-color: var(--accent); }
.uv .uv-cond { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.uv .uv-cond code { font-family: var(--mono, monospace); background: var(--uv-card); border-radius: 5px; padding: 3px 7px; overflow-wrap: anywhere; max-width: 100%; }
.uv .uv-secondary.small { padding: 2px 9px; font-weight: 500; font-size: 12px; }
`;
