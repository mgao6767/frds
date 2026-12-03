// The "Unusual values" tab beside the schema of a dataset in frds.
//
// Reads the dataset's numeric columns (up to a budget of values), checks
// them cell by cell in a worker (see cells.ts), and lists the most unusual
// cells with the reason each stands out. Clicking one shows it in the grid.

import type { DatasetContext, PluginApi, ViewerHandle } from "../../../../src/plugins/types.ts";
import { guessGroup, looksLikeIdentifier, type Finding, type Result } from "./cells.ts";
import type { Atypical } from "./atypical.ts";
import { words, type Words } from "./words.ts";

/** Values read at most, so a wide or long file stays within memory. */
const BUDGET = 20_000_000;
const LIMIT = 200;

const NUMERIC = /^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|FLOAT|DOUBLE|REAL|DECIMAL.*|DATE|TIMESTAMP.*)$/i;

export function activate(api: PluginApi) {
  api.registerDatasetPanel?.({
    id: "unusual",
    title: words(undefined).title,
    titles: { "zh-CN": words("zh-CN").title },
    mount: (element, ctx) => mount(element, ctx),
  });
}

async function startWorker(ctx: DatasetContext): Promise<Worker> {
  // Workers must start from the app's own origin: from a Blob of the script.
  const code = await (await fetch(ctx.assetUrl("worker.js"))).text();
  const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
  const w = new Worker(url);
  URL.revokeObjectURL(url);
  return w;
}

function mount(element: HTMLElement, ctx: DatasetContext): ViewerHandle {
  const w = words(ctx.locale);
  const ds = ctx.dataset;
  element.classList.add("frds-unusual");
  element.innerHTML = "";
  const style = document.createElement("style");
  style.textContent = CSS;
  const head = document.createElement("div");
  head.className = "u-head";
  const status = document.createElement("div");
  status.className = "u-status";
  const picker = document.createElement("label");
  picker.className = "u-group";
  const select = document.createElement("select");
  const list = document.createElement("ol");
  list.className = "u-list";
  const second = document.createElement("div");
  second.className = "u-second";
  head.append(status, picker);
  element.append(style, head, list, second);
  status.textContent = w.reading;

  let worker: Worker | null = null;
  let disposed = false;
  const dtypes = new Map(ds.columns.map((c) => [c.name, c.dtype]));

  const show = (result: Result, ms: number, rows: number, group: string | null) => {
    list.replaceChildren();
    const of = rows < ds.rowCount ? w.firstRows(rows, ds.rowCount) : w.allRows(rows);
    status.textContent = `${w.checked(result.checked.length, of)} · ${w.found(result.findings.length)} · ${(ms / 1000).toFixed(1)} s`;
    if (result.findings.length === 0) {
      const li = document.createElement("li");
      li.className = "u-none";
      li.textContent = w.none;
      list.append(li);
    }
    for (const f of result.findings) {
      const li = document.createElement("li");
      li.tabIndex = 0;
      li.title = w.showHint;
      const top = document.createElement("div");
      top.className = "u-top";
      const cell = document.createElement("span");
      cell.className = "u-cell";
      cell.textContent = `${f.column} = ${format(f.value, dtypes.get(f.column) ?? "", ctx.locale)}`;
      const row = document.createElement("span");
      row.className = "u-row";
      row.textContent = w.row(f.row + 1);
      top.append(cell, row);
      const why = document.createElement("div");
      why.className = "u-why";
      why.textContent = reason(f, w, group, dtypes.get(f.column) ?? "", ctx.locale);
      li.append(top, why);
      const go = () => ctx.showCell(f.row, f.column);
      li.onclick = go;
      li.onkeydown = (e) => {
        if (e.key === "Enter") go();
      };
      list.append(li);
    }
  };

  const showAtypical = (rows: Atypical[], scored: number, ms: number) => {
    second.replaceChildren();
    const h = document.createElement("div");
    h.className = "u-section";
    h.textContent = w.atypicalTitle;
    const note = document.createElement("div");
    note.className = "u-note";
    note.textContent = `${w.atypicalNote(scored < ds.rowCount ? w.firstRows(scored, ds.rowCount) : w.allRows(scored))} · ${(ms / 1000).toFixed(1)} s`;
    const ol = document.createElement("ol");
    ol.className = "u-list";
    for (const r of rows) {
      const li = document.createElement("li");
      li.tabIndex = 0;
      li.title = w.showHint;
      const top = document.createElement("div");
      top.className = "u-top";
      const what = document.createElement("span");
      what.className = "u-cell";
      what.textContent = r.because.map((b) => `${b.column} = ${format(b.value, dtypes.get(b.column) ?? "", ctx.locale)}`).join(", ") || "—";
      const row = document.createElement("span");
      row.className = "u-row";
      row.textContent = w.row(r.row + 1);
      top.append(what, row);
      const why = document.createElement("div");
      why.className = "u-why";
      why.textContent = w.because(r.score, r.because.map((b) => [b.column, b.share] as [string, number]));
      li.append(top, why);
      const go = () => ctx.showCell(r.row, r.because[0]?.column);
      li.onclick = go;
      li.onkeydown = (e) => {
        if (e.key === "Enter") go();
      };
      ol.append(li);
    }
    second.append(h, note, ol);
  };

  (async () => {
    try {
      const numeric = ds.columns.filter((c) => NUMERIC.test(c.dtype));
      const texts = ds.columns.filter((c) => /^VARCHAR$/i.test(c.dtype) && /^(gvkey|cusip\d*|ncusip|ticker|tic|cik|isin|firm|company|.*_?id)$/i.test(c.name));
      const wanted = [...numeric, ...texts];
      if (numeric.length === 0) {
        status.textContent = w.noNumbers;
        return;
      }
      const rows = Math.max(1, Math.min(ds.rowCount, Math.floor(BUDGET / wanted.length)));
      const data = await ctx.readColumns(wanted.map((c) => c.name), { limit: rows });
      if (disposed) return;

      // Measurements are checked; identifiers and codes may group rows.
      const measured = numeric.filter((c) => !looksLikeIdentifier(c.name, c.dtype, data.numbers[c.name], data.rows));
      const keys: { name: string; keys: Float64Array }[] = numeric
        .filter((c) => !measured.includes(c) && !/DATE|TIME/i.test(c.dtype))
        .map((c) => ({ name: c.name, keys: data.numbers[c.name] }));
      for (const c of texts) {
        const codes = new Map<string, number>();
        keys.push({ name: c.name, keys: Float64Array.from(data.texts[c.name], (s) => (s === null ? NaN : (codes.get(s) ?? codes.set(s, codes.size).get(s)!))) });
      }
      const group = guessGroup(keys);

      select.append(new Option(w.wholeColumn, ""));
      for (const k of keys) select.append(new Option(w.sameGroup(k.name), k.name));
      select.value = group ?? "";
      picker.append(document.createTextNode(`${w.compareWith} `), select);

      worker = await startWorker(ctx);
      if (disposed) {
        worker.terminate();
        return;
      }
      // Moved, not copied: the panel needs neither again.
      const columns = measured.map((c) => ({ name: c.name, values: data.numbers[c.name] }));
      const transfer = [...columns.map((c) => c.values.buffer), ...keys.map((k) => k.keys.buffer)];
      worker.postMessage({ kind: "data", columns, groups: keys }, [...new Set(transfer)] as ArrayBuffer[]);
      const run = () => {
        status.textContent = w.checking;
        second.replaceChildren();
        worker!.postMessage({ kind: "check", group: select.value || null, limit: LIMIT });
      };
      worker.onmessage = (e) => {
        if (disposed) return;
        if (!e.data.ok) status.textContent = w.failed(e.data.error);
        else if (e.data.kind === "cells") {
          show(e.data.result, e.data.ms, data.rows, select.value || null);
          second.textContent = w.lookingAtRows;
        } else showAtypical(e.data.atypical.rows, e.data.atypical.scored, e.data.ms);
      };
      select.onchange = run;
      run();
    } catch (e) {
      if (!disposed) status.textContent = w.failed(e instanceof Error ? e.message : String(e));
    }
  })();

  return {
    dispose() {
      disposed = true;
      worker?.terminate();
      element.replaceChildren();
      element.classList.remove("frds-unusual");
    },
  };
}

/** A value as the grid would show it: dates as dates. */
function format(v: number, dtype: string, locale = "en"): string {
  if (/^DATE$/i.test(dtype)) return new Date(v * 86_400_000).toISOString().slice(0, 10);
  if (/^TIMESTAMP/i.test(dtype)) return new Date(v * 1000).toISOString().replace("T", " ").replace(/\.000Z$|Z$/, "");
  return v.toLocaleString(locale, { maximumSignificantDigits: 6 });
}

function reason(f: Finding, w: Words, group: string | null, dtype: string, locale?: string): string {
  const r = f.reason;
  const fmt = (x: number) => format(x, dtype, locale);
  switch (r.kind) {
    case "sign":
      return w.rareSign(f.column, r.share);
    case "column":
      return w.farFromColumn(f.column, fmt(r.low), fmt(r.high));
    case "group":
      return r.ratio !== null && !/DATE|TIME/i.test(dtype)
        ? w.timesGroup(r.ratio, group ?? "", fmt(r.median))
        : w.farFromGroup(group ?? "", fmt(r.low), fmt(r.high));
  }
}

const CSS = `
.frds-unusual { display: flex; flex-direction: column; min-height: 0; font-size: 12.5px; }
.frds-unusual .u-head { padding: 8px 10px; border-bottom: 1px solid var(--border); display: grid; gap: 6px; }
.frds-unusual .u-status { color: var(--muted); }
.frds-unusual .u-group select { max-width: 100%; }
.frds-unusual .u-list { list-style: none; margin: 0; padding: 0; overflow: auto; }
.frds-unusual .u-list li { padding: 7px 10px; border-bottom: 1px solid var(--border); cursor: pointer; }
.frds-unusual .u-list li:hover, .frds-unusual .u-list li:focus { background: var(--hover, rgba(127,127,127,0.08)); outline: none; }
.frds-unusual .u-top { display: flex; justify-content: space-between; gap: 8px; }
.frds-unusual .u-cell { font-family: var(--mono, monospace); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.frds-unusual .u-row { color: var(--muted); white-space: nowrap; }
.frds-unusual .u-why { color: var(--muted); margin-top: 2px; }
.frds-unusual .u-none { color: var(--muted); cursor: default; }
.frds-unusual .u-second { padding-bottom: 8px; color: var(--muted); }
.frds-unusual .u-section { padding: 10px 10px 2px; color: var(--fg); font-weight: 600; border-top: 1px solid var(--border); }
.frds-unusual .u-note { padding: 0 10px 6px; }
`;
