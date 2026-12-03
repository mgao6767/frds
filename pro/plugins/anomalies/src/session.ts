// One analysis per dataset, shared by the tab beside the schema and the page
// of its own: the data are read once, into one worker, and both show the
// same results and the same settings.

import type { DatasetContext } from "../../../../src/plugins/types.ts";
import type { Analysis, KeyColumn, Level } from "./analyse.ts";
import { guessGroup, looksLikeIdentifier } from "./cells.ts";

/** Values read at most, so a wide or long file stays within memory. */
const BUDGET = 20_000_000;

const NUMERIC = /^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|FLOAT|DOUBLE|REAL|DECIMAL.*|DATE|TIMESTAMP.*|BOOLEAN)$/i;
const TEXT_ID = /^(gvkey|cusip\d*|ncusip|ticker|tic|cik|isin|sedol|ric|firm|company|conm|name|.*_?id|.*code|country|industry|sector|region|exchange|currency)$/i;
const TIME_NAME = /^(date|datadate|month|ym|yyyymm|year|fyear|fyr|period|quarter|qtr|time|t|week|day)$/i;

export interface ColumnInfo {
  name: string;
  dtype: string;
  /** measure: checked; key: groups rows; time: orders them; text: other text, read when chosen. */
  role: "measure" | "key" | "time" | "text";
}

export interface Settings {
  within: string[];
  time: string | null;
  level: Level;
  /** Measured columns left out of the checks. */
  exclude: string[];
}

export interface State {
  phase: "reading" | "checking" | "rows" | "done" | "error";
  error?: string;
  /** Why the rows could not be looked at, when the values could. */
  rowsError?: string;
  rows: number;
  total: number;
  columns: ColumnInfo[];
  guessed: { within: string[]; time: string | null };
  settings: Settings;
  analysis: Analysis | null;
  ms: { values: number; observations: number };
  /** What a view asked the page to show: a filter and a list, with a number that changes each time. */
  focus: { filter: Record<string, unknown>; tab: string; nonce: number } | null;
}

type Listener = (s: State) => void;

export class Session {
  state: State;
  private listeners = new Set<Listener>();
  private worker: Worker | null = null;
  private run = 0;
  private loadedKeys = new Set<string>();
  private refs = 0;
  private closing: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private ctx: DatasetContext,
    private onClosed: () => void,
  ) {
    const ds = ctx.dataset;
    const columns: ColumnInfo[] = ds.columns.map((c) => ({
      name: c.name,
      dtype: c.dtype,
      role: /DATE|TIME/i.test(c.dtype) ? "time" : NUMERIC.test(c.dtype) ? "measure" : TEXT_ID.test(c.name) ? "key" : "text",
    }));
    this.state = {
      phase: "reading",
      rows: 0,
      total: ds.rowCount,
      columns,
      guessed: { within: [], time: null },
      settings: { within: [], time: null, level: "balanced", exclude: [] },
      analysis: null,
      ms: { values: 0, observations: 0 },
      focus: null,
    };
    this.start().catch((e) => this.set({ phase: "error", error: e instanceof Error ? e.message : String(e) }));
  }

  subscribe(l: Listener): () => void {
    this.refs++;
    if (this.closing) clearTimeout(this.closing);
    this.closing = null;
    this.listeners.add(l);
    l(this.state);
    return () => {
      this.listeners.delete(l);
      // Kept a little while, so moving from the tab to the page reads nothing again.
      if (--this.refs === 0) this.closing = setTimeout(() => this.close(), 60_000);
    };
  }

  private set(patch: Partial<State>) {
    this.state = { ...this.state, ...patch };
    for (const l of this.listeners) l(this.state);
  }

  private close() {
    this.worker?.terminate();
    this.worker = null;
    this.onClosed();
  }

  private async start() {
    const ds = this.ctx.dataset;
    const cols = this.state.columns;
    const numeric = cols.filter((c) => c.role === "measure" || c.role === "time");
    const textKeys = cols.filter((c) => c.role === "key");
    const wanted = [...numeric, ...textKeys];
    if (numeric.length === 0) {
      this.set({ phase: "error", error: "no-numbers" });
      return;
    }
    const rows = Math.max(1, Math.min(ds.rowCount, Math.floor(BUDGET / wanted.length)));
    this.rowLimit = rows;
    const data = await this.ctx.readColumns(wanted.map((c) => c.name), { limit: rows });

    // Whole numbers that are identifiers or codes group rows; they are not measured.
    for (const c of cols) {
      if (c.role === "measure" && looksLikeIdentifier(c.name, c.dtype, data.numbers[c.name], data.rows)) c.role = "key";
    }
    const measured = cols
      .filter((c) => c.role === "measure" || c.role === "time")
      .map((c) => ({ name: c.name, dtype: c.dtype, values: data.numbers[c.name] }));
    const keys: KeyColumn[] = [];
    for (const c of cols.filter((c) => c.role === "key")) {
      if (data.numbers[c.name]) keys.push({ name: c.name, dtype: c.dtype, values: data.numbers[c.name] });
      else if (data.texts[c.name]) keys.push(codeText(c.name, c.dtype, data.texts[c.name]));
    }
    for (const k of keys) this.loadedKeys.add(k.name);

    const within = guessGroup(keys.filter((k) => !/DATE|TIME/i.test(k.dtype)).map((k) => ({ name: k.name, keys: k.values })));
    const time =
      cols.find((c) => c.role === "time")?.name ??
      cols.find((c) => TIME_NAME.test(c.name) && (c.role === "measure" || c.role === "key"))?.name ??
      null;
    const guessed = { within: within ? [within] : [], time };

    this.worker = await startWorker(this.ctx);
    // Moved, not copied: the window needs neither again.
    const transfer = new Set<ArrayBuffer>([...measured.map((m) => m.values.buffer as ArrayBuffer), ...keys.map((k) => k.values.buffer as ArrayBuffer)]);
    this.worker.postMessage({ kind: "data", measured, keys }, [...transfer]);
    this.worker.onmessage = (e) => this.received(e.data);
    this.set({ rows: data.rows, columns: [...cols], guessed, settings: { ...this.state.settings, within: guessed.within, time } });
    this.analyse();
  }

  private rowLimit = 0;

  /** Ask the page to show a filter and a list. */
  setFocus(filter: Record<string, unknown>, tab: string) {
    this.set({ focus: { filter, tab, nonce: Date.now() } });
  }

  /** Change the settings and analyse again. */
  async change(patch: Partial<Settings>) {
    const settings = { ...this.state.settings, ...patch };
    this.set({ settings });
    if (!this.worker) return;
    // Text columns are read when first chosen as keys.
    const missing = [...settings.within, ...(settings.time ? [settings.time] : [])].filter(
      (n) => !this.loadedKeys.has(n) && this.state.columns.find((c) => c.name === n)?.role === "text",
    );
    if (missing.length) {
      this.set({ phase: "reading" });
      const data = await this.ctx.readColumns(missing, { limit: this.rowLimit });
      const keys = missing.map((n) => codeText(n, "VARCHAR", data.texts[n] ?? []));
      for (const n of missing) this.loadedKeys.add(n);
      this.worker.postMessage({ kind: "keys", keys }, keys.map((k) => k.values.buffer as ArrayBuffer));
    }
    this.analyse();
  }

  private analyse() {
    this.run++;
    this.set({ phase: "checking" });
    const wholeRows = this.state.columns.every((c) => c.role !== "text" || this.loadedKeys.has(c.name));
    this.worker!.postMessage({ kind: "run", id: this.run, options: this.state.settings, wholeRows });
  }

  private received(m: { kind: "values" | "observations"; id: number; ok: boolean; analysis?: Analysis; error?: string; ms: number }) {
    if (m.id !== this.run) return;
    if (!m.ok && m.kind === "observations") return this.set({ phase: "done", rowsError: m.error });
    if (!m.ok) return this.set({ phase: "error", error: m.error });
    if (m.kind === "values") this.set({ phase: "rows", rowsError: undefined, analysis: m.analysis!, ms: { values: m.ms, observations: 0 } });
    else this.set({ phase: "done", analysis: m.analysis!, ms: { ...this.state.ms, observations: m.ms } });
  }
}

/** Text as codes, with the text of each code. */
function codeText(name: string, dtype: string, texts: (string | null)[]): KeyColumn {
  const codes = new Map<string, number>();
  const labels: string[] = [];
  const values = Float64Array.from(texts, (s) => {
    if (s === null) return NaN;
    let c = codes.get(s);
    if (c === undefined) {
      c = labels.length;
      codes.set(s, c);
      labels.push(s);
    }
    return c;
  });
  return { name, dtype, values, labels };
}

async function startWorker(ctx: DatasetContext): Promise<Worker> {
  // Workers must start from the app's own origin: from a Blob of the script.
  const code = await (await fetch(ctx.assetUrl("worker.js"))).text();
  const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
  const w = new Worker(url);
  URL.revokeObjectURL(url);
  return w;
}

const sessions = new Map<string, Session>();

/** The dataset's session, started by the first view to ask. */
export function session(ctx: DatasetContext): Session {
  const key = ctx.dataset.path.toLowerCase();
  let s = sessions.get(key);
  if (!s) {
    s = new Session(ctx, () => sessions.delete(key));
    sessions.set(key, s);
  }
  return s;
}
