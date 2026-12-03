// Runs the checks off the window's thread. The data comes once; a new
// grouping only runs the checks again.

import { atypicalRows } from "./atypical.ts";
import { unusualCells, type Input } from "./cells.ts";

let columns: Input[] = [];
const groups = new Map<string, Float64Array>();

export type Request =
  | { kind: "data"; columns: Input[]; groups: { name: string; keys: Float64Array }[] }
  | { kind: "check"; group: string | null; limit: number };

self.onmessage = (e: MessageEvent<Request>) => {
  const m = e.data;
  if (m.kind === "data") {
    columns = m.columns;
    groups.clear();
    for (const g of m.groups) groups.set(g.name, g.keys);
    return;
  }
  const t0 = performance.now();
  const group = m.group ? (groups.get(m.group) ?? null) : null;
  try {
    const result = unusualCells(columns, group, m.limit);
    self.postMessage({ kind: "cells", ok: true, result, ms: performance.now() - t0 });
    // Then the rows least like the others, leaving out rows already listed.
    const t1 = performance.now();
    const checked = columns.filter((c) => result.checked.includes(c.name));
    const atypical = atypicalRows(checked, group, 20, new Set(result.findings.map((f) => f.row)));
    self.postMessage({ kind: "atypical", ok: true, atypical, ms: performance.now() - t1 });
  } catch (err) {
    self.postMessage({ kind: "cells", ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
