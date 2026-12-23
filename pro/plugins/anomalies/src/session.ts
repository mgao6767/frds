// One check per dataset, shared by the tab beside the schema and the page of
// its own. The checking is done by frds Pro's engine (pro/engine, in Rust),
// which reads the dataset itself on all processors: this keeps what it said,
// the settings the person chose, and what each view should show.

import type { DatasetContext } from "../../../../src/plugins/types.ts";
import { COSTLY, type Examined, type Level, type Plan, type Role } from "./types.ts";

/** Values a check reads before it asks first: more take long enough that the person should choose. */
const ASK_ABOVE = 8_000_000;

/** A limit, unless tests set a smaller one (in the window's storage, under `frds.dataCheck.<key>`). */
function limit(key: string, usual: number): number {
  try {
    const v = Number(localStorage.getItem(`frds.dataCheck.${key}`));
    return v > 0 ? v : usual;
  } catch {
    return usual;
  }
}

/** What the person chose for a file and the issues they marked fine, kept in the window's storage by path. */
interface Remembered {
  /** Without `off` where the file's rules were never chosen: it takes the default for every file, as that is now. */
  settings?: Omit<Settings, "off"> & { off?: string[] };
  dismissed?: (Mark | string)[];
  /** The last check finished of each kind (the rows read, every row): to tell what changed since. */
  last?: { sample?: Snapshot; whole?: Snapshot };
}

/** What a finished check found, kept to compare the next one with. */
export interface Snapshot {
  at: number;
  rows: number;
  /** The file's rows then: rows read from a file of another size are other rows. */
  total?: number;
  level: Level;
  within: string[];
  time: string | null;
  /** Rules turned off then: an issue of one is not "no longer found". */
  off?: string[];
  issues: { key: string; kind: string; column: string | null; count: number }[];
}

/** What changed since the last check of the same kind, with the same settings. */
export interface Since {
  at: number;
  rows: [number, number];
  /** Issues not found last time, by key. */
  fresh: string[];
  /** Issues found last time and not now. */
  gone: { kind: string; column: string | null; count: number }[];
  /** Issues found both times that count more now: key, and the count then. */
  grew: [string, number][];
}

const REMEMBERED = "frds.dataCheck.files";
const DEFAULT_OFF = "frds.dataCheck.off";

/** The rules off for every file whose own were not chosen: what the person set, else the costly ones. */
export function defaultOff(): string[] {
  try {
    const v = JSON.parse(localStorage.getItem(DEFAULT_OFF) ?? "null");
    if (Array.isArray(v)) return v.filter((x) => typeof x === "string");
  } catch {
    /* storage unavailable */
  }
  return [...COSTLY];
}

function setDefaultOff(off: string[]) {
  try {
    localStorage.setItem(DEFAULT_OFF, JSON.stringify(off));
  } catch {
    /* storage unavailable: the default holds as it was */
  }
}

export const sameRules = (a: string[], b: string[]) => a.length === b.length && a.every((x) => b.includes(x));
/** Files remembered at most; the least recently checked are forgotten first. */
const MOST_REMEMBERED = 200;

function recall(path: string): Remembered {
  try {
    const all = JSON.parse(localStorage.getItem(REMEMBERED) ?? "{}") as Record<string, Remembered>;
    return all[path] ?? {};
  } catch {
    return {};
  }
}

function remember(path: string, r: Remembered) {
  try {
    const all = JSON.parse(localStorage.getItem(REMEMBERED) ?? "{}") as Record<string, Remembered>;
    delete all[path];
    all[path] = r;
    const keys = Object.keys(all);
    for (const k of keys.slice(0, Math.max(0, keys.length - MOST_REMEMBERED))) delete all[k];
    localStorage.setItem(REMEMBERED, JSON.stringify(all));
  } catch {
    // Storage full or unavailable: the choice holds for this session only.
  }
}

/** An issue marked fine: which, how many it counted then, and at what level (null: any). */
export interface Mark {
  key: string;
  count: number;
  level: Level | null;
}

type Counted = { kind: string; column?: string | null; p: unknown; count: number };

/** The mark an issue is under, if it is still the issue marked: at another level counts differ, so any count passes. */
function markOf(s: State, i: Counted): Mark | undefined {
  const key = issueKey(i);
  return s.dismissed.find((m) => m.key === key);
}

/** Whether an issue is hidden as marked fine: unless it has grown since, at the level it was marked. */
export function isMarked(s: State, i: Counted): boolean {
  const m = markOf(s, i);
  return !!m && (m.level === null || m.level !== s.settings.level || i.count <= m.count);
}

/** How many an issue counted when marked fine, where it has grown since: shown again, saying so. */
export function grownFrom(s: State, i: Counted): number | null {
  const m = markOf(s, i);
  return m && !isMarked(s, i) ? m.count : null;
}

/** The issues not marked fine, in order: what the views list and number. */
export function shownIssues(s: State): Examined["issues"] {
  return (s.analysis?.issues ?? []).filter((i) => !isMarked(s, i));
}

/** An issue as the same issue on a later check: what kind, where, and why. */
export function issueKey(i: { kind: string; column?: string | null; p: unknown }): string {
  const p = i.p as { reason?: string; columns?: string[]; value?: number; orders?: [string, string][] };
  // Orders broken are told apart by their orders: two can start from the same column.
  const cols = p.orders ? p.orders.map(([a, b]) => `${a}<=${b}`) : (p.columns ?? [i.column ?? ""]);
  return [i.kind, cols.join("+"), p.reason ?? "", p.value ?? ""].join("|");
}

const NUMERIC = /^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|FLOAT|DOUBLE|REAL|DECIMAL.*|DATE|TIMESTAMP.*|BOOLEAN)$/i;

export interface ColumnInfo {
  name: string;
  dtype: string;
  /** What the column holds, once worked out; "unread" before. */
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
  /** Rules turned off, by id. */
  off: string[];
}

export interface State {
  phase: "ask" | "reading" | "checking" | "rows" | "done" | "error";
  /** Asked before a long check: about how many seconds each kind would take (null while measuring), and whether the file fits in one read. */
  ask: { quick: number | null; whole: number | null; fits: boolean } | null;
  /** Every row, checked after the rows read. */
  whole: { phase: "running"; done: number; started: number } | { phase: "done"; seconds: number; together: boolean } | { phase: "failed"; error: string } | null;
  /** About how many seconds checking every row would take, from how long the rows read took. */
  wholeSeconds: number | null;
  error?: string;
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
  /** Issues the person marked fine, by `issueKey`: kept for the file, shown apart. */
  dismissed: Mark[];
  /** Whether the settings are the person's, kept for this file, rather than guessed. */
  remembered: boolean;
  /** What changed since the file was last checked the same way, if it was. */
  since: Since | null;
}

type Listener = (s: State) => void;
type Event = { id: number; kind: string; [k: string]: unknown };

export class Session {
  state: State;
  private listeners = new Set<Listener>();
  private refs = 0;
  private closing: ReturnType<typeof setTimeout> | null = null;
  /** Forgotten: a view still showing it lets go of it without ending another. */
  private ended = false;
  private ctx: DatasetContext;
  private onClosed: () => void;
  /** The engine's number for the check under way. */
  private id: number | null = null;
  /** Whether the person chose the kind of check (or none was needed). */
  private decided = false;
  /** Whether settings were chosen yet, rather than the engine's guesses. */
  private chosen = false;
  private readSeconds = 0;
  /** About how long every row takes, from the file's size and its disk: offered after a quick check too. */
  private wholeEstimate: number | null = null;
  /** The rules off when the check of every row began: the work of every other rule was done by it. */
  private passOff: string[] = [];
  /** The findings from the rows read, shown again when a check of every row stops. */
  private sampleAnalysis: Examined | null = null;

  /** What the check is remembered by: the file, and for a workbook the sheet shown. */
  private get path(): string {
    return datasetKey(this.ctx.dataset);
  }

  /** The last checks of this file, as found when the session started: what each result is compared with. */
  private previous: { sample?: Snapshot; whole?: Snapshot } = {};
  /** The last checks finished, this session or before: kept for the next. */
  private last: { sample?: Snapshot; whole?: Snapshot } = {};

  private save() {
    const { off, ...rest } = this.state.settings;
    remember(this.path, { settings: this.chosenByPerson ? (this.offChosen ? { ...rest, off } : rest) : undefined, dismissed: this.state.dismissed, last: this.last });
  }

  /** A check finished: what changed since the same kind of check before, and this one kept for the next. */
  private finished(analysis: Examined, kind: "sample" | "whole", rows: number) {
    const { level, within, time, off } = this.state.settings;
    const now: Snapshot = {
      at: Date.now(),
      rows,
      total: this.state.total,
      level,
      within,
      time,
      off: [...off].sort(),
      issues: analysis.issues.map((i) => ({ key: issueKey(i), kind: i.kind, column: i.column ?? null, count: i.count })),
    };
    const before = this.previous[kind];
    // Rows read are the same rows only from a file the same size.
    const same = before && (kind === "whole" || before.total === this.state.total) && before.level === level && before.time === time && JSON.stringify(before.within) === JSON.stringify(within) && JSON.stringify(before.off ?? []) === JSON.stringify(now.off);
    let since: Since | null = null;
    if (same) {
      const then = new Map(before.issues.map((i) => [i.key, i]));
      const keys = new Set(now.issues.map((i) => i.key));
      since = {
        at: before.at,
        rows: [before.rows, rows],
        fresh: now.issues.filter((i) => !then.has(i.key)).map((i) => i.key),
        gone: before.issues.filter((i) => !keys.has(i.key)).map(({ kind, column, count }) => ({ kind, column, count })),
        grew: now.issues.filter((i) => (then.get(i.key)?.count ?? Infinity) < i.count).map((i) => [i.key, then.get(i.key)!.count] as [string, number]),
      };
    }
    this.last = { ...this.last, [kind]: now };
    this.set({ since });
    this.save();
  }

  /** Whether the settings were changed by the person, rather than guessed: only those are remembered. */
  private chosenByPerson = false;
  /** Whether the rules were chosen for this file: else it follows the default for every file. */
  private offChosen = false;

  /** Mark an issue fine for this file, with how many it counts now, or show it again. */
  dismiss(i: Counted, fine: boolean) {
    const key = issueKey(i);
    const rest = this.state.dismissed.filter((m) => m.key !== key);
    const dismissed = fine ? [...rest, { key, count: i.count, level: this.state.settings.level }] : rest;
    this.set({ dismissed });
    this.save();
  }

  constructor(ctx: DatasetContext, onClosed: () => void) {
    this.ctx = ctx;
    this.onClosed = onClosed;
    const ds = ctx.dataset;
    this.state = {
      phase: "reading",
      ask: null,
      whole: null,
      wholeSeconds: null,
      rows: 0,
      total: ds.rowCount,
      blocks: 1,
      columns: ds.columns.map((c) => ({ name: c.name, dtype: c.dtype, role: /DATE|TIME/i.test(c.dtype) ? "time" : NUMERIC.test(c.dtype) ? "measure" : "unread" })),
      guessed: { within: [], time: null },
      settings: { within: [], time: null, level: "balanced", exclude: [], roles: {}, off: defaultOff() },
      analysis: null,
      plan: null,
      ms: { values: 0, observations: 0 },
      focus: null,
      dismissed: [],
      remembered: false,
      since: null,
    };
    // What the person chose for this file before, and what they marked fine.
    const before = recall(this.path);
    if (before.settings) {
      // A file whose rules were not chosen takes the default for every file.
      this.offChosen = !!before.settings.off;
      this.state.settings = { ...before.settings, off: before.settings.off ?? defaultOff() };
      this.chosen = true;
      this.chosenByPerson = true;
      this.state.remembered = true;
    }
    this.previous = before.last ?? {};
    this.last = { ...this.previous };
    // Marks kept before counts were: any count, any level.
    this.state.dismissed = (before.dismissed ?? []).map((m) => (typeof m === "string" ? { key: m, count: Number.MAX_SAFE_INTEGER, level: null } : m));
    this.start().catch((e) => this.fail(e));
  }

  subscribe(l: Listener): () => void {
    this.refs++;
    if (this.closing) clearTimeout(this.closing);
    this.closing = null;
    this.listeners.add(l);
    l(this.state);
    return () => {
      this.listeners.delete(l);
      // Kept a little while, so moving from the tab to the page checks nothing again.
      if (--this.refs === 0 && !this.ended) this.closing = setTimeout(() => this.close(), 60_000);
    };
  }

  private set(patch: Partial<State>) {
    this.state = { ...this.state, ...patch };
    for (const l of this.listeners) l(this.state);
  }

  private fail(e: unknown) {
    this.set({ phase: "error", error: e instanceof Error ? e.message : String(e) });
  }

  private close() {
    if (this.ended) return;
    // A check of every row keeps going with nothing showing it; it is stopped from a view.
    if (this.state.whole?.phase === "running") {
      this.closing = setTimeout(() => this.close(), 60_000);
      return;
    }
    this.end();
  }

  /** Forget the check now, as when another sheet of the workbook is chosen: frds has let go of
   * what it read, so a view that comes back to this sheet starts a check of its own. */
  end() {
    if (this.closing) clearTimeout(this.closing);
    this.closing = null;
    if (this.ended) return;
    this.ended = true;
    if (this.id !== null) this.ctx.pro?.close(this.id);
    this.id = null;
    this.onClosed();
  }

  private async start() {
    if (!this.ctx.pro) return this.fail("needs frds Pro");
    if (!this.decided) {
      this.set({ phase: "ask", ask: { quick: null, whole: null, fits: true } });
      const e = await this.ctx.pro.estimate(this.state.settings.off);
      this.wholeEstimate = e.whole;
      if (e.values > limit("askAbove", ASK_ABOVE)) {
        this.set({ ask: { quick: e.quick, whole: e.whole, fits: e.fits } });
        return;
      }
      this.decided = true;
    }
    this.run(false);
  }

  /** Go ahead with the check asked about: the rows that fit at once, or every row after them. */
  go(kind: "quick" | "whole") {
    if (this.decided) return;
    this.decided = true;
    this.set({ ask: null });
    this.run(kind === "whole");
  }

  private request(): Record<string, unknown> | null {
    // The rules are sent whatever else is guessed: the default for every file is the window's to know.
    return this.chosen ? { ...this.state.settings } : { off: this.state.settings.off };
  }

  private async run(whole: boolean) {
    if (this.id !== null) this.ctx.pro!.close(this.id);
    this.id = null;
    if (whole) this.passOff = [...this.state.settings.off];
    this.set({ phase: "reading", analysis: null, whole: whole ? { phase: "running", done: 0, started: Date.now() } : null });
    try {
      this.id = await this.ctx.pro!.check(this.request(), whole, (e) => this.received(e));
    } catch (e) {
      this.fail(e);
    }
  }

  private received(e: Event) {
    if (this.id !== null && e.id !== this.id) return;
    switch (e.kind) {
      case "plan": {
        const plan = e.plan as Plan;
        const role = new Map(plan.roles.map((r) => [r.name, r.role]));
        this.readSeconds = Number(e.readSeconds ?? 0);
        this.set({
          plan,
          phase: "checking",
          rows: Number(e.rows),
          total: Number(e.total),
          blocks: Number(e.blocks),
          columns: this.state.columns.map((c) => ({ ...c, role: role.get(c.name) ?? c.role })),
          // What the dataset suggests, whatever the person chose: offered as the guess.
          guessed: { within: plan.shape.within ?? [], time: plan.shape.time },
        });
        return;
      }
      case "sample": {
        const analysis = e.analysis as Examined;
        const seconds = Number(e.seconds ?? 0);
        const s = e.settings as { within: string[]; time: string | null };
        const patch: Partial<State> = { analysis, phase: "done", ms: { values: seconds * 1000, observations: 0 } };
        // The settings the engine used, unless the person chose others (now, or for this file before).
        if (!this.chosen) {
          patch.settings = { ...this.state.settings, within: s.within, time: s.time };
          this.chosen = true;
        }
        // Every row would take about as long per row as the rows read did.
        const { rows, total } = this.state;
        patch.wholeSeconds = total > rows && rows ? (this.wholeEstimate ?? ((this.readSeconds + seconds) * total) / rows) : null;
        this.sampleAnalysis = analysis;
        this.set(patch);
        // Only rows read: a check of every row to follow is compared when it is done.
        if (this.state.whole?.phase !== "running") this.finished(analysis, this.state.rows >= this.state.total ? "whole" : "sample", this.state.rows);
        return;
      }
      case "progress":
        if (this.state.whole?.phase === "running") this.set({ whole: { ...this.state.whole, done: Number(e.done) } });
        return;
      case "whole":
        // A pass the settings were changed under, done as they were: what it found is not what is asked now.
        if (!e.level && this.state.whole?.phase !== "running") return;
        this.set(
          e.level
            ? { analysis: e.analysis as Examined }
            : {
                analysis: e.analysis as Examined,
                whole: { phase: "done", seconds: Number(e.seconds), together: !!e.together },
                // What the file is, as every row has it rather than the sample.
                ...(e.shape && this.state.plan ? { plan: { ...this.state.plan, shape: e.shape as Plan["shape"] } } : {}),
              },
        );
        this.finished(e.analysis as Examined, "whole", this.state.total);
        return;
      case "error": {
        const error = String(e.error);
        if (this.state.whole?.phase === "running") {
          // Stopped, or failed: the rows read are still checked.
          this.set(error === "stopped" ? { whole: null, analysis: this.sampleAnalysis } : { whole: { phase: "failed", error } });
          if (!this.sampleAnalysis) this.set({ phase: "error", error: error === "stopped" ? undefined : error });
          return;
        }
        // The end of a pass already let go, by a change of settings.
        if (error === "stopped") return;
        this.set({ phase: "error", error });
      }
    }
  }

  /** Check every row, after the rows read. */
  checkWhole() {
    if (this.state.whole?.phase === "running" || !this.ctx.pro) return;
    this.run(true);
  }

  /** Stop checking every row, and show the rows read again. */
  stopWhole() {
    if (this.id !== null) this.ctx.pro?.stop(this.id);
  }

  /** Check the file again from the start (it may have changed on disk), with the same settings. */
  async reload() {
    // Compared with the check just before this one.
    this.previous = { ...this.last };
    this.run(false);
  }

  /** Ask the page to show a filter and a list. */
  setFocus(filter: Record<string, unknown>, tab: string) {
    this.set({ focus: { filter, tab, nonce: Date.now() } });
  }

  /** Forget the settings chosen for this file: back to the guesses, checked again. */
  async forget() {
    const { within, time } = this.state.guessed;
    await this.change({ within, time, level: "balanced", exclude: [], roles: {}, off: defaultOff() });
    this.chosenByPerson = false;
    this.offChosen = false;
    this.set({ remembered: false });
    this.save();
  }

  /** Make this file's rules the default for every file: this one then follows it, as the others do. */
  async makeDefault() {
    setDefaultOff([...this.state.settings.off]);
    this.offChosen = false;
    this.set({ settings: { ...this.state.settings } });
    this.save();
  }

  /** Back to the rules every file has by default. */
  async useDefault() {
    await this.change({ off: defaultOff() });
    this.offChosen = false;
    this.save();
  }

  /** Change the settings and check again, reading nothing again. */
  async change(patch: Partial<Settings>) {
    const settings = { ...this.state.settings, ...patch };
    if (patch.off) this.offChosen = true;
    this.chosen = true;
    this.chosenByPerson = true;
    if (this.state.whole?.phase === "running") this.stopWhole();
    // After every row, a new level or rules turned off are applied to what every row gave, with nothing
    // read again; a rule turned on needs its work done.
    // A rule turned back on, that was on when the pass ran, had its work done by the pass.
    const onlyOff = !patch.off || this.passOff.every((id) => patch.off!.includes(id));
    const levelOnly = this.state.whole?.phase === "done" && Object.keys(patch).every((k) => k === "level" || k === "off") && onlyOff;
    this.set(levelOnly ? { settings, remembered: true } : { settings, whole: null, phase: "checking", remembered: true });
    this.save();
    if (this.id === null || !this.ctx.pro) return;
    try {
      await this.ctx.pro.recheck(this.id, { ...settings }, levelOnly);
    } catch (e) {
      this.fail(e);
    }
  }
}

const sessions = new Map<string, Session>();

/** A dataset's name for its check: its path, and for a workbook the sheet shown, as another sheet
 * is another dataset whose settings, marks and last checks are its own. */
export function datasetKey(dataset: { path: string; sheet?: string }): string {
  const path = dataset.path.toLowerCase();
  // A line break is in no path, so the two cannot run together.
  return dataset.sheet ? `${path}\n${dataset.sheet}` : path;
}

// Another sheet of a workbook chosen: frds lets go of the checks of the file, and so are its
// sessions, for every sheet, so that none goes on with a check frds no longer has.
if (typeof window !== "undefined") {
  window.addEventListener("frds:sheet-choosing", (e) => {
    const path = (e as CustomEvent<{ path: string }>).detail.path.toLowerCase();
    for (const [key, s] of [...sessions]) if (key === path || key.startsWith(`${path}\n`)) s.end();
  });
}

/** The dataset's session, started by the first view to ask. */
export function session(ctx: DatasetContext): Session {
  // By path, and sheet: a file changed on disk is checked again with "Check again", keeping the settings.
  const key = datasetKey(ctx.dataset);
  let s = sessions.get(key);
  if (!s) {
    const made: Session = new Session(ctx, () => {
      // Only this one: a session of the same sheet started after it ended is kept.
      if (sessions.get(key) === made) sessions.delete(key);
    });
    s = made;
    sessions.set(key, s);
  }
  return s;
}
