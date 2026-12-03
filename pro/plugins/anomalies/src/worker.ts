// Runs the examination off the window's thread. The data come once (text
// columns may follow); the worker says what the dataset is, then each run
// sends the column checks and values first, and the rows after, which take
// longer. A run superseded by a newer one is abandoned between its parts.

import { analyseObservations, type Level, type Options } from "./analyse.ts";
import { examineValues, finish, planOf, type Data, type Examined, type Plan } from "./examine.ts";
import type { InColumn, Role } from "./plan.ts";
import { calibrate, Stream } from "./stream.ts";

export type Request =
  | { kind: "data"; rows: number; columns: InColumn[] }
  | { kind: "more"; columns: InColumn[] }
  | { kind: "run"; id: number; options: Options & { exclude: string[]; sampled?: boolean; roles?: Record<string, Role> } }
  // Every row, a chunk at a time, judged by what the last run settled (see stream.ts).
  | { kind: "stream-start"; options: Options & { exclude: string[]; roles?: Record<string, Role> }; rowOf: Float64Array | null }
  | { kind: "stream-chunk"; rows: number; columns: InColumn[] }
  | { kind: "stream-end"; level: Level };

let data: Data = { rows: 0, columns: [] };
let plan: Plan | null = null;
let latest = 0;
/** The last run's findings, rows and all, in the rows read: what one pass over the file cannot give. */
let lastDone: Examined | null = null;
let stream: Stream | null = null;
let streamRowOf: Float64Array | null = null;

function withRoles(options: { roles?: Record<string, Role> }): Plan {
  const roles = options.roles ?? {};
  return { ...plan!, roles: plan!.roles.map((r) => ({ ...r, role: roles[r.name] ?? r.role })) };
}

self.onmessage = (e: MessageEvent<Request>) => {
  const m = e.data;
  if (m.kind === "data" || m.kind === "more") {
    data = m.kind === "data" ? { rows: m.rows, columns: m.columns } : { ...data, columns: [...data.columns.filter((c) => !m.columns.some((x) => x.name === c.name)), ...m.columns] };
    try {
      const next = planOf(data);
      // Columns added later keep the shape first found, so the settings made on it still hold.
      plan = plan && m.kind === "more" ? { roles: next.roles, shape: plan.shape } : next;
      self.postMessage({ kind: "plan", plan });
    } catch (err) {
      self.postMessage({ kind: "plan", error: err instanceof Error ? err.message : String(err) });
    }
    return;
  }
  if (m.kind === "stream-start" || m.kind === "stream-chunk" || m.kind === "stream-end") {
    try {
      if (m.kind === "stream-start") {
        const planned = withRoles(m.options);
        streamRowOf = m.rowOf;
        stream = new Stream(planned, m.options, calibrate(data, planned, m.options));
        self.postMessage({ kind: "stream-ready", contiguous: stream.cal.contiguous });
      } else if (m.kind === "stream-chunk") {
        stream!.add(m.columns, m.rows, false);
        self.postMessage({ kind: "stream-ack", done: stream!.done });
      } else {
        stream!.flush();
        const times = new Set(plan!.roles.filter((r) => r.role === "time").map((r) => r.name));
        self.postMessage({ kind: "stream-done", analysis: stream!.result(lastDone!, m.level, streamRowOf, times) });
      }
    } catch (err) {
      self.postMessage({ kind: "stream-error", error: err instanceof Error ? err.message : String(err) });
    }
    return;
  }
  latest = m.id;
  stream = null;
  // Roles the person set, over the guesses.
  const planned = withRoles(m.options);
  const times = new Set(planned.roles.filter((r) => r.role === "time").map((r) => r.name));
  try {
    const t0 = performance.now();
    const { first, checked, issues } = examineValues(data, planned, m.options);
    self.postMessage({ kind: "values", id: m.id, ok: true, analysis: finish(first, issues, times), ms: performance.now() - t0 });
    // Let a newer run, already waiting, go first.
    setTimeout(() => {
      if (m.id !== latest) return;
      try {
        const t1 = performance.now();
        const done = analyseObservations(first, checked, m.options);
        lastDone = finish(done, issues, times);
        self.postMessage({ kind: "observations", id: m.id, ok: true, analysis: lastDone, ms: performance.now() - t1 });
      } catch (err) {
        self.postMessage({ kind: "observations", id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
      }
    }, 0);
  } catch (err) {
    self.postMessage({ kind: "values", id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
