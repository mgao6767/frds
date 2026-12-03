// One analysis per dataset, shared by the tab beside the schema and the page
// of its own: the data are read once, into one worker, and both show the
// same results and the same settings.

import type { ColumnData, ColumnScan, DatasetContext } from "../../../../src/plugins/types.ts";
import type { Level } from "./analyse.ts";
import type { Examined, Plan } from "./examine.ts";
import type { InColumn, Role } from "./plan.ts";

/** Values read at most, so a wide or long file stays within memory; a text value counts as four. */
const BUDGET = 20_000_000;
/**
 * Values read to settle what counts as unusual before checking every row:
 * fewer than a quick check reads, as every row is then checked anyway, so
 * the check of every row stays light on memory throughout.
 */
const CALIBRATION_BUDGET = 20_000_000;
/**
 * Rows read at most for that: memory grows with rows more than with values
 * (keys, groups and repeats are counted per row), so a narrow file of many
 * rows is held to fewer, while a wide one reads as many as a quick check.
 */
const CALIBRATION_ROWS = 500_000;
const TEXT_COST = 4;
/** Text columns read at most at first; others are read when chosen as keys. */
const MOST_TEXT = 60;
/** Blocks of rows read from across a file too large to read whole, when it can find them directly. */
const BLOCKS = 8;
/** Values a check reads before it asks first: more take long enough that the person should choose. */
const ASK_ABOVE = 8_000_000;
/** Values in each chunk of a whole-file check: memory stays near two chunks however large the file. */
const CHUNK_VALUES = 1_000_000;
/**
 * About how long checking takes, in seconds per row and per value, for
 * estimates before anything is measured: on the rows read (rows that don't
 * fit included), and on every row after them. From a narrow panel of 6
 * million rows and a SAS file of 163 columns and 33 million.
 */
const QUICK_SECONDS = { row: 5e-6, value: 0.7e-6 };
const WHOLE_SECONDS = { row: 2e-6, value: 0.1e-6 };

/** A limit, unless tests set a smaller one (in the window's storage, under `frds.dataCheck.<key>`). */
function limit(key: string, usual: number): number {
  try {
    const v = Number(localStorage.getItem(`frds.dataCheck.${key}`));
    return v > 0 ? v : usual;
  } catch {
    return usual;
  }
}
const askAbove = () => limit("askAbove", ASK_ABOVE);

const NUMERIC = /^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|FLOAT|DOUBLE|REAL|DECIMAL.*|DATE|TIMESTAMP.*|BOOLEAN)$/i;

export interface ColumnInfo {
  name: string;
  dtype: string;
  /** What the column holds, once worked out; "unread" for text not read (yet). */
  role: Role | "unread";
}

export interface Settings {
  within: string[];
  time: string | null;
  level: Level;
  /** Measured columns left out of the checks. */
  exclude: string[];
  /** What a column holds, where the person said otherwise than the guess. */
  roles: Record<string, Role>;
}

export interface State {
  phase: "ask" | "reading" | "checking" | "rows" | "done" | "error";
  /**
   * Asked before a long check: about how many seconds each kind would take
   * (null while measuring, or where there is no such kind), and whether the
   * whole file fits in one read.
   */
  ask: { quick: number | null; whole: number | null; fits: boolean } | null;
  /** Every row, checked a chunk at a time after the rows read. */
  whole: { phase: "running"; done: number; started: number } | { phase: "done"; seconds: number; together: boolean } | { phase: "failed"; error: string } | null;
  /** About how many seconds checking every row would take, from how long the rows read took. */
  wholeSeconds: number | null;
  error?: string;
  /** Why the rows could not be looked at, when the values could. */
  rowsError?: string;
  rows: number;
  total: number;
  /** In how many blocks, spread across the file, the rows were read (1: from its start). */
  blocks: number;
  columns: ColumnInfo[];
  guessed: { within: string[]; time: string | null };
  settings: Settings;
  analysis: Examined | null;
  /** What the dataset is, once worked out. */
  plan: Plan | null;
  ms: { values: number; observations: number };
  /** What a view asked the page to show: a filter and a list, with a number that changes each time. */
  focus: { filter: Record<string, unknown>; tab: string; nonce: number } | null;
}

type Listener = (s: State) => void;

/** What the worker says to a stream message (see worker.ts). */
type StreamReply = { kind: "stream-ready" | "stream-ack" | "stream-done" | "stream-error"; contiguous?: boolean; done?: number; analysis?: Examined; error?: string };

export class Session {
  state: State;
  private listeners = new Set<Listener>();
  private worker: Worker | null = null;
  private run = 0;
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
      role: /DATE|TIME/i.test(c.dtype) ? "time" : NUMERIC.test(c.dtype) ? "measure" : "unread",
    }));
    this.state = {
      phase: "reading",
      ask: null,
      whole: null,
      wholeSeconds: null,
      rows: 0,
      total: ds.rowCount,
      blocks: 1,
      columns,
      guessed: { within: [], time: null },
      settings: { within: [], time: null, level: "balanced", exclude: [], roles: {} },
      analysis: null,
      plan: null,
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
    // A whole-file check keeps going with nothing showing it; it is stopped from a view.
    if (this.state.whole?.phase === "running") {
      this.closing = setTimeout(() => this.close(), 60_000);
      return;
    }
    this.scan?.close();
    this.worker?.terminate();
    this.worker = null;
    this.onClosed();
  }

  private async start() {
    const ds = this.ctx.dataset;
    const cols = this.state.columns;
    const numeric = cols.filter((c) => c.role !== "unread");
    const text = cols.filter((c) => c.role === "unread").slice(0, MOST_TEXT);
    if (numeric.length + text.length === 0) {
      this.set({ phase: "error", error: "no-numbers" });
      return;
    }
    const cost = numeric.length + TEXT_COST * text.length;
    const quickRows = Math.floor(limit("budget", BUDGET) / cost);
    const calibrationRows = Math.min(Math.floor(limit("calibration", CALIBRATION_BUDGET) / cost), CALIBRATION_ROWS);
    const rows = Math.max(1, Math.min(ds.rowCount, this.wantWhole ? calibrationRows : quickRows));
    this.rowLimit = rows;
    const names = [...numeric, ...text].map((c) => c.name);
    // A long check waits to be asked for.
    if (!this.decided && ds.rowCount * cost > askAbove()) return this.prepareAsk(names, cost, rows, Math.min(ds.rowCount, calibrationRows));
    this.decided = true;
    const t0 = performance.now();
    const data = await this.read(names, rows);
    this.readSeconds = (performance.now() - t0) / 1000;
    for (const c of text) this.loaded.add(c.name);
    const columns = this.columnsOf(data, [...numeric, ...text]);

    this.worker = await startWorker(this.ctx);
    this.worker.onmessage = (e) => this.received(e.data);
    // Moved, not copied: the window needs the numbers no more.
    this.worker.postMessage({ kind: "data", rows: data.rows, columns }, columns.filter((c) => c.numbers).map((c) => c.numbers!.buffer as ArrayBuffer));
    this.set({ rows: data.rows, blocks: this.starts.length });
  }

  private loaded = new Set<string>();

  /** Whether the person chose the kind of check (or none was needed). */
  private decided = false;
  /** Whether every row is to be checked once the rows read are. */
  private wantWhole = false;
  private readSeconds = 0;

  /** Ask before a long check, with about how long each kind would take, from a short read. */
  private async prepareAsk(names: string[], cost: number, rows: number, calibration: number) {
    const ds = this.ctx.dataset;
    const fits = rows >= ds.rowCount;
    const canWhole = !fits && !!this.ctx.scanColumns;
    this.set({ phase: "ask", ask: { quick: null, whole: null, fits } });
    // Timed on a second read: the first opens the file and fills the disk's cache.
    const probe = Math.min(ds.rowCount, 20_000);
    await this.ctx.readColumns(names, { limit: Math.min(probe, 2_000) });
    const t0 = performance.now();
    await this.ctx.readColumns(names, { limit: probe });
    const read = (performance.now() - t0) / 1000 / probe;
    if (this.state.phase !== "ask") return;
    // Every row is checked after the rows read, which settle what counts as unusual.
    const quickPerRow = read + QUICK_SECONDS.row + cost * QUICK_SECONDS.value;
    const quick = rows * quickPerRow;
    const whole = calibration * quickPerRow + ds.rowCount * (read + WHOLE_SECONDS.row + cost * WHOLE_SECONDS.value);
    this.set({ ask: { fits, quick, whole: canWhole ? whole : null } });
  }

  /** Go ahead with the check asked about: the rows that fit at once, or every row after them. */
  go(kind: "quick" | "whole") {
    if (this.decided) return;
    this.decided = true;
    this.wantWhole = kind === "whole";
    this.set({ phase: "reading", ask: null });
    this.start().catch((e) => this.set({ phase: "error", error: e instanceof Error ? e.message : String(e) }));
  }

  private wholeRun = 0;
  private scan: ColumnScan | null = null;
  /** The worker's answer to the last stream message. */
  private waiting: ((m: StreamReply) => void) | null = null;

  private tell(m: Record<string, unknown>, transfer: Transferable[] = []): Promise<StreamReply> {
    return new Promise((resolve) => {
      this.waiting = resolve;
      this.worker!.postMessage(m, transfer);
    });
  }

  /**
   * Check every row of a file too large to read at once, a chunk at a time,
   * by the standard the rows read settled (see stream.ts). Only one chunk is
   * on its way at a time.
   */
  async checkWhole() {
    if (!this.worker || !this.ctx.scanColumns || this.state.whole?.phase === "running" || this.state.phase !== "done") return;
    const run = ++this.wholeRun;
    const started = Date.now();
    this.set({ whole: { phase: "running", done: 0, started } });
    try {
      const cols = this.state.columns.filter((c) => c.role !== "unread");
      const cost = cols.reduce((s, c) => s + (NUMERIC.test(c.dtype) ? 1 : TEXT_COST), 0);
      const ready = await this.tell({ kind: "stream-start", options: { ...this.state.settings }, rowOf: this.rowOf });
      if (ready.kind === "stream-error") throw new Error(ready.error);
      const together = !!ready.contiguous;
      const scan = (this.scan = await this.ctx.scanColumns(
        cols.map((c) => c.name),
        { chunk: Math.max(1000, Math.floor(CHUNK_VALUES / cost)) },
      ));
      let shown = 0;
      for (;;) {
        const c = await scan.next();
        if (run !== this.wholeRun) return scan.close();
        if (!c) break;
        const columns = this.columnsOf(c, cols);
        const ack = await this.tell({ kind: "stream-chunk", rows: c.rows, columns }, columns.filter((x) => x.numbers).map((x) => x.numbers!.buffer as ArrayBuffer));
        if (run !== this.wholeRun) return scan.close();
        if (ack.kind === "stream-error") throw new Error(ack.error);
        if (performance.now() - shown > 400) {
          shown = performance.now();
          this.set({ whole: { phase: "running", done: ack.done ?? 0, started } });
        }
      }
      const end = await this.tell({ kind: "stream-end", level: this.state.settings.level });
      if (run !== this.wholeRun) return;
      if (end.kind === "stream-error") throw new Error(end.error);
      this.set({ analysis: end.analysis!, whole: { phase: "done", seconds: (Date.now() - started) / 1000, together } });
    } catch (e) {
      if (run === this.wholeRun) this.set({ whole: { phase: "failed", error: e instanceof Error ? e.message : String(e) } });
    } finally {
      if (run === this.wholeRun) this.scan = null;
    }
  }

  /** Stop checking every row, and show the rows read again. */
  stopWhole() {
    this.wholeRun++;
    this.scan?.close();
    this.scan = null;
    if (this.state.whole) this.set({ whole: null, analysis: this.sampleAnalysis ?? this.state.analysis });
  }

  /** The last findings from the rows read, shown again when a whole-file check stops. */
  private sampleAnalysis: Examined | null = null;

  private columnsOf(data: ColumnData, cols: ColumnInfo[]): InColumn[] {
    return cols
      .map((c): InColumn | null =>
        data.numbers[c.name] ? { name: c.name, dtype: c.dtype, numbers: data.numbers[c.name] } : data.texts[c.name] ? { name: c.name, dtype: c.dtype, texts: data.texts[c.name] } : null,
      )
      .filter((c): c is InColumn => !!c);
  }

  private rowLimit = 0;

  /** Settings kept when the file is read again. */
  private keepSettings = false;

  /** Read the file again (it may have changed on disk) and check it with the same settings. */
  async reload() {
    this.stopWhole();
    this.worker?.terminate();
    this.worker = null;
    this.loaded.clear();
    this.starts = [[0, Infinity]];
    this.rowOf = null;
    this.run++;
    this.keepSettings = true;
    this.set({ phase: "reading", analysis: null, plan: null, rowsError: undefined });
    this.start().catch((e) => this.set({ phase: "error", error: e instanceof Error ? e.message : String(e) }));
  }

  /** Ask the page to show a filter and a list. */
  setFocus(filter: Record<string, unknown>, tab: string) {
    this.set({ focus: { filter, tab, nonce: Date.now() } });
  }

  /** Change the settings and analyse again. */
  async change(patch: Partial<Settings>) {
    const settings = { ...this.state.settings, ...patch };
    if (this.state.whole?.phase === "running") this.stopWhole();
    // How many to show is settled again from what every row gave, without reading again.
    if (this.state.whole?.phase === "done" && Object.keys(patch).every((k) => k === "level")) {
      this.set({ settings });
      const end = await this.tell({ kind: "stream-end", level: settings.level });
      if (end.kind === "stream-done") this.set({ analysis: end.analysis! });
      return;
    }
    this.set({ settings, whole: null });
    if (!this.worker) return;
    // Text columns not read at first are read when chosen as keys.
    const missing = [...settings.within, ...(settings.time ? [settings.time] : [])].filter(
      (n) => !this.loaded.has(n) && this.state.columns.find((c) => c.name === n)?.role === "unread",
    );
    if (missing.length) {
      this.set({ phase: "reading" });
      const data = await this.read(missing, this.rowLimit);
      for (const n of missing) this.loaded.add(n);
      this.pendingRun = true;
      this.worker.postMessage({ kind: "more", columns: this.columnsOf(data, this.state.columns.filter((c) => missing.includes(c.name))) });
      return;
    }
    this.analyse();
  }

  /** A run waiting for the worker to take in more columns. */
  private pendingRun = false;

  /** Where each block read starts, in the file's rows, and how long it is. */
  private starts: [number, number][] = [[0, Infinity]];

  /**
   * Up to `rows` rows of `names`: from the start of the file, or, from a file
   * too large to read whole that finds rows directly, in blocks spread
   * across it, so a file sorted by firm is not judged on its first few.
   */
  private async read(names: string[], rows: number): Promise<ColumnData> {
    const total = this.ctx.dataset.rowCount;
    if (this.starts.length === 1 && this.starts[0][1] === Infinity) {
      this.starts = [[0, rows]];
      // A file held in DuckDB finds any row at once; a large file only if it can find it directly.
      if (total > rows * 1.5 && !this.ctx.dataset.counting) {
        try {
          await this.ctx.readColumns(names.slice(0, 1), { offset: Math.floor(total / 2), limit: 1, direct: true });
          const per = Math.floor(rows / BLOCKS);
          this.starts = Array.from({ length: BLOCKS }, (_, k) => [Math.floor((k * (total - per)) / (BLOCKS - 1)), per]);
        } catch {
          // Read from the start, as the file cannot find rows directly.
        }
      }
    }
    if (this.starts.length === 1) return this.ctx.readColumns(names, { limit: rows });
    const parts: ColumnData[] = [];
    for (const [offset, limit] of this.starts) parts.push(await this.ctx.readColumns(names, { offset, limit, direct: offset > 0 && !!this.ctx.dataset.large }));
    const n = parts.reduce((t, p) => t + p.rows, 0);
    const out: ColumnData = { rows: n, numbers: {}, texts: {} };
    for (const name of names) {
      if (parts[0].numbers[name]) {
        const all = new Float64Array(n);
        let at = 0;
        for (const p of parts) {
          all.set(p.numbers[name], at);
          at += p.rows;
        }
        out.numbers[name] = all;
      } else if (parts[0].texts[name]) {
        out.texts[name] = parts.flatMap((p) => p.texts[name]);
      }
    }
    this.rowOf = new Float64Array(n);
    let at = 0;
    parts.forEach((p, k) => {
      for (let i = 0; i < p.rows; i++) this.rowOf![at + i] = this.starts[k][0] + i;
      at += p.rows;
    });
    return out;
  }

  /** The file's row of each row read, when they were read in blocks. */
  private rowOf: Float64Array | null = null;

  /** Findings with the file's row numbers. */
  private inFile(a: Examined): Examined {
    const map = this.rowOf;
    if (!map) return a;
    const r = (i: number) => map[i];
    const sets = (x: Examined["repeatedKeys"]) => x && { ...x, examples: x.examples.map((s) => s.map(r)) };
    return {
      ...a,
      values: a.values.map((f) => ({ ...f, row: r(f.row) })),
      observations: a.observations && a.observations.map((o) => ({ ...o, row: r(o.row) })),
      repeatedKeys: sets(a.repeatedKeys),
      repeatedRows: sets(a.repeatedRows),
      issues: a.issues.map((i) => ({ ...i, rows: i.rows.map(r) })),
    };
  }

  private analyse() {
    this.run++;
    this.set({ phase: "checking" });
    // Rows equal in every column read are copies only if every column was read.
    const wholeRows = this.state.columns.every((c) => c.role !== "unread" || this.loaded.has(c.name));
    this.worker!.postMessage({ kind: "run", id: this.run, options: { ...this.state.settings, wholeRows, sampled: this.starts.length > 1 } });
  }

  private received(m: { kind: "plan" | "values" | "observations" | StreamReply["kind"]; id: number; ok: boolean; plan?: Plan; analysis?: Examined; error?: string; ms: number }) {
    if (m.kind.startsWith("stream-")) {
      const w = this.waiting;
      this.waiting = null;
      w?.(m as unknown as StreamReply);
      return;
    }
    if (m.kind === "plan") {
      if (!m.plan) return this.set({ phase: "error", error: m.error });
      const role = new Map(m.plan.roles.map((r) => [r.name, r.role]));
      const columns = this.state.columns.map((c) => ({ ...c, role: role.get(c.name) ?? c.role }));
      if (this.state.plan === null && !this.keepSettings) {
        // The first time: settings from what the dataset is.
        const s = m.plan.shape;
        // Rows compared within their entity, wherever one repeats on several rows.
        const within = s.entity ? [s.entity] : [];
        const guessed = { within, time: s.time };
        this.set({ plan: m.plan, columns, guessed, settings: { ...this.state.settings, within, time: s.time } });
        this.analyse();
      } else {
        this.set({ plan: m.plan, columns });
        if (this.keepSettings) {
          this.keepSettings = false;
          this.analyse();
        } else if (this.pendingRun) {
          this.pendingRun = false;
          this.analyse();
        }
      }
      return;
    }
    if (m.id !== this.run) return;
    if (!m.ok && m.kind === "observations") return this.set({ phase: "done", rowsError: m.error });
    if (!m.ok) return this.set({ phase: "error", error: m.error });
    if (m.kind === "values") {
      // Every row would take about as long per row as the rows read did, less the rows that don't fit.
      const wholeSeconds = this.state.total > this.state.rows && this.state.rows ? ((this.readSeconds + m.ms / 1000) * this.state.total) / this.state.rows : null;
      this.set({ phase: "rows", rowsError: undefined, analysis: this.inFile(m.analysis!), ms: { values: m.ms, observations: 0 }, wholeSeconds });
    } else {
      this.sampleAnalysis = this.inFile(m.analysis!);
      this.set({ phase: "done", analysis: this.sampleAnalysis, ms: { ...this.state.ms, observations: m.ms } });
      if (this.wantWhole) {
        this.wantWhole = false;
        this.checkWhole();
      }
    }
  }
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
  // By path: a file changed on disk is read again with "Check again", keeping the settings.
  const key = ctx.dataset.path.toLowerCase();
  let s = sessions.get(key);
  if (!s) {
    s = new Session(ctx, () => sessions.delete(key));
    sessions.set(key, s);
  }
  return s;
}
