// Two datasets compared: what the engine found (src-tauri/src/compare_data.rs)
// drawn as a line of counts, the columns side by side, and the rows that
// changed or are only on one side, a page at a time.

import type { PageContext } from "../../../../src/plugins/types.ts";
import type { Words } from "./words.ts";

type ColChange = "same" | "added" | "dropped" | "retyped" | "relabelled";
interface Col {
  name: string;
  dtype: string;
  label: string | null;
}
interface Summary {
  missing: number;
  mean: number | null;
  min: string | null;
  max: string | null;
}
interface ColumnReport {
  name: string;
  left: Col | null;
  right: Col | null;
  change: ColChange;
  compared: "number" | "time" | "text" | null;
  changed: number | null;
  leftSummary: Summary | null;
  rightSummary: Summary | null;
}
interface Rows {
  total: number;
  kept: number;
  rows: (string | null)[][];
}
export interface DataPair {
  id: number;
  leftPath: string;
  rightPath: string;
  leftModified: number;
  rightModified: number;
  leftRows: number;
  rightRows: number;
  /** For a workbook, the sheet compared: the one shown in its tab, which may not be its first. */
  leftSheet?: string;
  rightSheet?: string;
  columns: ColumnReport[];
  key: string[] | null;
  keyChosen: boolean;
  shared: string[];
  counts: { onlyLeft: number; onlyRight: number; changed: number; same: number };
  tolerance: number | null;
  notes: ("no-key" | "key-repeats" | "nothing-paired")[];
  changedColumns: string[];
  leftColumns: string[];
  rightColumns: string[];
  changed: Rows;
  onlyLeft: Rows;
  onlyRight: Rows;
}

/** What the tab keeps about a dataset comparison. */
export interface DataState {
  /** Undefined: the default tolerance; null: exact. */
  tolerance?: number | null;
  key?: string[];
  tab?: "columns" | "changed" | "left" | "right";
  space?: boolean;
  case?: boolean;
}

export const DEFAULT_TOLERANCE = 1e-6;
/** Rows asked for at a time. */
const PAGE = 500;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function baseName(p: string): string {
  return p.split(/[\\/]/).pop() ?? p;
}

/** A number as people read it: whole numbers with separators, others to six significant figures. */
function fmtNumber(x: number | null, locale: string): string {
  if (x === null || !Number.isFinite(x)) return "";
  if (Number.isInteger(x)) return x.toLocaleString(locale);
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-4 || a >= 1e15)) return x.toExponential(4);
  return x.toLocaleString(locale, { maximumSignificantDigits: 6 });
}

/** The tolerance as written in the box: 1e-6, 0.001. */
export function fmtTolerance(t: number): string {
  return t !== 0 && t < 1e-3 ? t.toExponential() : String(t);
}

/** Reads what was typed in the tolerance box: a number at least 0, or null. */
export function parseTolerance(text: string): number | null {
  const t = Number(text.trim());
  return text.trim() !== "" && Number.isFinite(t) && t >= 0 ? t : null;
}

export interface DataView {
  ctx: PageContext;
  w: Words;
  root: HTMLElement;
  pair: DataPair;
  state: DataState;
  /** Whether the page still shows this comparison. */
  current: () => boolean;
  /** Keep a change and compare again. */
  update: (s: DataState) => void;
  /** Keep a change that needs no new comparison (the tab shown). */
  keep: (s: DataState) => void;
  /** The toolbar's other controls: swap, choose other files, compare as text. */
  tools: HTMLElement[];
  fmtDate: (ms: number) => string;
}

/** Draw a comparison of two datasets. */
export function drawData(v: DataView) {
  const { ctx, w, root, pair } = v;
  // What the tab keeps, with the tab shown as it changes.
  let s = v.state;
  const loc = ctx.locale;

  // The toolbar: how numbers and text are compared, and the page's tools.
  const bar = el("div", "cmp-bar");
  const exact = s.tolerance === null;
  const seg = el("div", "cmp-seg");
  const tolBox = el("input", "cmp-tol");
  tolBox.type = "text";
  tolBox.value = fmtTolerance(s.tolerance ?? DEFAULT_TOLERANCE);
  tolBox.title = w.toleranceHint;
  tolBox.disabled = exact;
  tolBox.setAttribute("aria-label", w.within);
  const setTolerance = () => {
    const t = parseTolerance(tolBox.value);
    if (t === null) {
      tolBox.classList.add("bad");
      tolBox.title = w.badTolerance;
      return;
    }
    if (t !== (s.tolerance ?? DEFAULT_TOLERANCE)) v.update({ ...s, tolerance: t });
  };
  tolBox.onkeydown = (e) => e.key === "Enter" && setTolerance();
  tolBox.onchange = setTolerance;
  for (const [on, label] of [
    [true, w.exact],
    [false, w.within],
  ] as const) {
    const b = el("button", on === exact ? "on" : undefined, label);
    b.onclick = () => {
      if (on === exact) return;
      v.update({ ...s, tolerance: on ? null : (parseTolerance(tolBox.value) ?? DEFAULT_TOLERANCE) });
    };
    seg.append(b);
  }
  seg.title = w.toleranceHint;
  const check = (label: string, on: boolean, set: (x: boolean) => DataState) => {
    const l = el("label", "cmp-check");
    const c = el("input");
    c.type = "checkbox";
    c.checked = on;
    c.onchange = () => v.update(set(c.checked));
    l.append(c, label);
    return l;
  };
  bar.append(el("span", "cmp-muted", w.numbers), seg, tolBox, check(w.ignoreSpace, !!s.space, (x) => ({ ...s, space: x })), check(w.ignoreCase, !!s.case, (x) => ({ ...s, case: x })), el("span", "cmp-spacer"), ...v.tools);
  root.append(bar);

  // Which file is which.
  const files = el("div", "cmp-files");
  const fileLine = (path: string, when: number, rows: number, sheet?: string) => {
    const d = el("div");
    d.title = path;
    const of = sheet ? `${w.sheet(sheet)} · ` : "";
    d.append(el("b", undefined, baseName(path)), el("span", "cmp-muted", `  ${of}${w.rowCount(rows)} · ${w.modified(v.fmtDate(when))}`));
    return d;
  };
  files.append(fileLine(pair.leftPath, pair.leftModified, pair.leftRows, pair.leftSheet), fileLine(pair.rightPath, pair.rightModified, pair.rightRows, pair.rightSheet));
  root.append(files);
  for (const n of pair.notes) root.append(el("div", "cmp-note", { "no-key": w.noKey, "key-repeats": w.keyRepeats, "nothing-paired": w.nothingPaired }[n]));

  // The line of counts, and how rows are paired.
  const sum = el("div", "cmp-summary");
  sum.append(el("span", "cmp-stat", w.rowsLine(pair.leftRows, pair.rightRows)));
  const keyLine = el("span", "cmp-stat");
  if (pair.key) {
    keyLine.append(`${w.pairedBy} `);
    pair.key.forEach((k, i) => keyLine.append(i ? ", " : "", el("code", "cmp-colname", k)));
  } else keyLine.append(w.wholeRows);
  const changeKey = el("button", "cmp-link", w.changeKey);
  keyLine.append(" ", changeKey);
  sum.append(keyLine, el("span", "cmp-stat", w.sameRows(pair.counts.same)));
  root.append(sum);

  // Choosing the columns that pair rows.
  const keyBox = el("div", "cmp-keybox");
  keyBox.hidden = true;
  const picked = new Set(pair.key ?? s.key ?? []);
  const boxes = el("div", "cmp-keycols");
  for (const c of pair.shared) {
    const l = el("label", "cmp-check");
    const x = el("input");
    x.type = "checkbox";
    x.checked = picked.has(c);
    x.onchange = () => (x.checked ? picked.add(c) : picked.delete(c));
    l.append(x, el("code", "cmp-colname", c));
    boxes.append(l);
  }
  const apply = el("button", "cmp-button", w.keyApply);
  apply.onclick = () => picked.size && v.update({ ...s, key: pair.shared.filter((c) => picked.has(c)) });
  const auto = el("button", "cmp-button", w.keyAuto);
  auto.onclick = () => v.update({ ...s, key: undefined });
  const keyTools = el("div", "cmp-row-tools");
  keyTools.append(apply, auto);
  keyBox.append(el("div", "cmp-muted", w.keyPick), boxes, keyTools);
  changeKey.onclick = () => (keyBox.hidden = !keyBox.hidden);
  root.append(keyBox);

  // What to look at: the columns, or rows of a kind.
  const tabs = el("div", "cmp-seg cmp-tabs");
  const body = el("div", "cmp-body");
  const kinds = [
    ["columns", w.columnsTab],
    ["changed", w.changedTab(pair.counts.changed)],
    ["left", w.onlyLeftTab(pair.counts.onlyLeft)],
    ["right", w.onlyRightTab(pair.counts.onlyRight)],
  ] as const;
  // Whole rows compared have no changed rows to show.
  const offered = kinds.filter(([k]) => k !== "changed" || pair.key);
  let tab = s.tab && offered.some(([k]) => k === s.tab) ? s.tab : "columns";
  const tabButtons = new Map<string, HTMLButtonElement>();
  for (const [k, label] of offered) {
    const b = el("button", k === tab ? "on" : undefined, label);
    b.onclick = () => {
      tab = k;
      tabButtons.forEach((x, n) => x.classList.toggle("on", n === k));
      s = { ...s, tab: k };
      v.keep(s);
      show();
    };
    tabButtons.set(k, b);
    tabs.append(b);
  }
  const tabRow = el("div", "cmp-row-tools cmp-tabrow");
  tabRow.append(tabs);
  root.append(tabRow, body);

  const show = () => {
    body.replaceChildren();
    if (tab === "columns") body.append(columnsTable());
    else body.append(rowsTable(tab));
  };

  function columnsTable(): HTMLElement {
    const wrap = el("div", "cmp-data");
    const same = !pair.counts.changed && !pair.counts.onlyLeft && !pair.counts.onlyRight && pair.columns.every((c) => c.change === "same");
    if (same) wrap.append(el("div", "cmp-empty", w.dataSame));
    const t = el("table", "cmp-table");
    const head = el("tr");
    for (const h of [w.colName, w.colType, w.colMissing, w.colMean, w.colRange, w.colChanged]) head.append(el("th", undefined, h));
    t.append(el("thead"));
    t.tHead!.append(head);
    const tb = el("tbody");
    const keyed = new Set(pair.key ?? []);
    // Changed columns first, then the rest as they are.
    const order = [...pair.columns].sort((a, b) => Number(isQuiet(a)) - Number(isQuiet(b)));
    for (const c of order) {
      const tr = el("tr", c.change === "added" ? "add" : c.change === "dropped" ? "del" : undefined);
      const name = el("td", "cmp-colcell");
      name.append(el("code", "cmp-colname", c.name));
      if (keyed.has(c.name)) name.append(el("span", "cmp-kind", w.keyBadge));
      if (c.change !== "same") name.append(el("span", `cmp-tag cmp-ch-${c.change}`, w.colChange[c.change]));
      const label = c.right?.label ?? c.left?.label;
      if (label) name.title = c.change === "relabelled" ? `${c.left?.label ?? ""} → ${c.right?.label ?? ""}` : label;
      tr.append(name);
      tr.append(pairCell(c.left?.dtype.toLowerCase() ?? null, c.right?.dtype.toLowerCase() ?? null));
      tr.append(pairCell(c.leftSummary ? c.leftSummary.missing.toLocaleString(loc) : null, c.rightSummary ? c.rightSummary.missing.toLocaleString(loc) : null));
      tr.append(pairCell(c.leftSummary ? fmtNumber(c.leftSummary.mean, loc) : null, c.rightSummary ? fmtNumber(c.rightSummary.mean, loc) : null));
      const range = (x: Summary | null) => (x && (x.min !== null || x.max !== null) ? `${x.min ?? ""} – ${x.max ?? ""}` : x ? "" : null);
      tr.append(pairCell(range(c.leftSummary), range(c.rightSummary)));
      const n = el("td", "cmp-numcell");
      if (c.changed !== null) {
        n.textContent = c.changed.toLocaleString(loc);
        if (c.changed > 0) {
          n.classList.add("cmp-hot");
          const go = el("button", "cmp-link", "→");
          go.title = w.changedTab(pair.counts.changed);
          go.onclick = () => tabButtons.get("changed")?.click();
          n.append(" ", go);
        }
      }
      tr.append(n);
      tb.append(tr);
    }
    t.append(tb);
    wrap.append(t);
    return wrap;
  }

  function isQuiet(c: ColumnReport): boolean {
    return c.change === "same" && !c.changed;
  }

  /** A value on each side: once when alike, else the left struck out and the right after it. */
  function pairCell(l: string | null, r: string | null): HTMLTableCellElement {
    const td = el("td");
    if (l === r || l === null || r === null) td.textContent = (l ?? r ?? "") as string;
    else td.append(el("span", "d", l), " ", el("span", "a", r));
    return td;
  }

  function rowsTable(kind: "changed" | "left" | "right"): HTMLElement {
    const wrap = el("div", "cmp-data");
    const rows = kind === "changed" ? pair.changed : kind === "left" ? pair.onlyLeft : pair.onlyRight;
    if (!rows.total) {
      wrap.append(el("div", "cmp-empty", w.noRows));
      return wrap;
    }
    if (rows.kept < rows.total) wrap.append(el("div", "cmp-note", w.capped(rows.kept, rows.total)));
    const t = el("table", "cmp-table cmp-rows");
    const head = el("tr");
    const nKey = kind === "changed" ? (pair.key?.length ?? 0) : 0;
    const names = kind === "changed" ? pair.changedColumns : kind === "left" ? pair.leftColumns : pair.rightColumns;
    names.forEach((n, i) => {
      const th = el("th");
      th.append(el("code", "cmp-colname", n));
      if (i < nKey) th.append(el("span", "cmp-kind", w.keyBadge));
      head.append(th);
    });
    t.append(el("thead"));
    t.tHead!.append(head);
    const tb = el("tbody");
    t.append(tb);
    const add = (page: (string | null)[][]) => {
      for (const r of page) {
        const tr = el("tr", kind === "left" ? "del" : kind === "right" ? "add" : undefined);
        if (kind !== "changed") {
          for (const x of r) tr.append(cell(x));
        } else {
          for (let i = 0; i < nKey; i++) tr.append(cell(r[i]));
          for (let i = nKey; i + 2 < r.length; i += 3) {
            const [l, rr, d] = [r[i], r[i + 1], r[i + 2]];
            const td = el("td");
            if (d) {
              td.classList.add("cmp-changed");
              td.append(l === null ? el("span", "cmp-missing d", "·") : el("span", "d", l), " ", rr === null ? el("span", "cmp-missing a", "·") : el("span", "a", rr));
            } else td.textContent = rr ?? "";
            tr.append(td);
          }
        }
        tb.append(tr);
      }
    };
    add(rows.rows);
    wrap.append(t);
    let shown = rows.rows.length;
    const kept = Math.min(rows.total, rows.kept);
    if (shown < kept) {
      const more = el("button", "cmp-fold", w.showMore(kept - shown));
      more.onclick = async () => {
        more.disabled = true;
        const got = await ctx.pro!.invoke<Rows | null>("pro_compare_data_rows", { id: pair.id, kind, from: shown, to: shown + PAGE });
        if (!v.current()) return;
        // No longer kept (four comparisons later): compare again.
        if (!got) return v.update(s);
        add(got.rows);
        shown += got.rows.length;
        if (shown < kept && got.rows.length) {
          more.disabled = false;
          more.textContent = w.showMore(kept - shown);
        } else more.remove();
      };
      wrap.append(more);
    }
    return wrap;
  }

  function cell(x: string | null): HTMLTableCellElement {
    return x === null ? el("td", "cmp-missing", "·") : el("td", undefined, x);
  }

  show();
}
