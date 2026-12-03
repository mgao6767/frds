// Runs the examination off the window's thread. The data come once (text
// columns may follow); the worker says what the dataset is, then each run
// sends the column checks and values first, and the rows after, which take
// longer. A run superseded by a newer one is abandoned between its parts.

import { analyseObservations, type Options } from "./analyse.ts";
import { examineValues, finish, planOf, type Data, type Plan } from "./examine.ts";
import type { InColumn, Role } from "./plan.ts";

export type Request =
  | { kind: "data"; rows: number; columns: InColumn[] }
  | { kind: "more"; columns: InColumn[] }
  | { kind: "run"; id: number; options: Options & { exclude: string[]; sampled?: boolean; roles?: Record<string, Role> } };

let data: Data = { rows: 0, columns: [] };
let plan: Plan | null = null;
let latest = 0;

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
  latest = m.id;
  // Roles the person set, over the guesses.
  const roles = m.options.roles ?? {};
  const planned = { ...plan!, roles: plan!.roles.map((r) => ({ ...r, role: roles[r.name] ?? r.role })) };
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
        self.postMessage({ kind: "observations", id: m.id, ok: true, analysis: finish(done, issues, times), ms: performance.now() - t1 });
      } catch (err) {
        self.postMessage({ kind: "observations", id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
      }
    }, 0);
  } catch (err) {
    self.postMessage({ kind: "values", id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
