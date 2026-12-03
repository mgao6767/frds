// Runs the analysis off the window's thread. The data comes once (more key
// columns may follow); each run sends the values first, then the
// observations, which take longer. A run superseded by a newer one is
// abandoned between its two parts.

import { analyseObservations, analyseValues, forWindow, type KeyColumn, type Options } from "./analyse.ts";
import type { Input } from "./cells.ts";

export type Request =
  | { kind: "data"; measured: { name: string; dtype: string; values: Float64Array }[]; keys: KeyColumn[] }
  | { kind: "keys"; keys: KeyColumn[] }
  | { kind: "run"; id: number; options: Options & { exclude: string[] }; wholeRows: boolean };

const measured = new Map<string, { name: string; dtype: string; values: Float64Array }>();
const keys = new Map<string, KeyColumn>();
let latest = 0;

/** A column to group or order by: a key column, or a measured one. */
function keyColumn(name: string): KeyColumn | null {
  const k = keys.get(name);
  if (k) return k;
  const m = measured.get(name);
  return m ? { name, dtype: m.dtype, values: m.values } : null;
}

self.onmessage = (e: MessageEvent<Request>) => {
  const m = e.data;
  if (m.kind === "data") {
    measured.clear();
    keys.clear();
    for (const c of m.measured) measured.set(c.name, c);
    for (const k of m.keys) keys.set(k.name, k);
    return;
  }
  if (m.kind === "keys") {
    for (const k of m.keys) keys.set(k.name, k);
    return;
  }
  latest = m.id;
  const { exclude, ...options } = m.options;
  const columns: Input[] = [...measured.values()].filter((c) => !exclude.includes(c.name)).map((c) => ({ name: c.name, values: c.values }));
  // The time column is checked like any other value (a date ninety years
  // off is worth finding), whether or not it is a measured column.
  const time = options.time ? keyColumn(options.time) : null;
  if (time && !columns.some((c) => c.name === time.name) && !exclude.includes(time.name) && !time.labels) columns.push({ name: time.name, values: time.values });
  const keyList = [...options.within, ...(options.time ? [options.time] : [])].map(keyColumn).filter((k): k is KeyColumn => !!k);
  // Rows are equal in full only if every column is here, and none left out.
  const opts = { ...options, wholeRows: m.wholeRows && exclude.length === 0 };
  try {
    const t0 = performance.now();
    // Whole rows: every key column too, not only those grouping or ordering.
    const first = analyseValues(columns, opts.wholeRows ? [...keyList, ...[...keys.values()].filter((k) => !keyList.includes(k))] : keyList, opts);
    self.postMessage({ kind: "values", id: m.id, ok: true, analysis: forWindow(first), ms: performance.now() - t0 });
    // Let a newer run, already waiting, go first.
    setTimeout(() => {
      if (m.id !== latest) return;
      try {
        const t1 = performance.now();
        const done = analyseObservations(first, columns, opts);
        self.postMessage({ kind: "observations", id: m.id, ok: true, analysis: forWindow(done), ms: performance.now() - t1 });
      } catch (err) {
        self.postMessage({ kind: "observations", id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
      }
    }, 0);
  } catch (err) {
    self.postMessage({ kind: "values", id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
