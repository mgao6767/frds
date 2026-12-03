// The TypeScript engine's findings on the bench datasets, frozen as fixtures
// for the Rust engine (pro/engine/tests/oracle): each dataset's columns, what
// the TS engine took it to be, and every issue it listed (kind, column,
// reason, count, weight). The Rust engine must say the same.
//
//   node bench/oracle.ts

import { mkdirSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { examineAll, planOf, type Data } from "../plugins/anomalies/src/examine.ts";
import { makeCrsp } from "./crsp.ts";
import { makePanel } from "./panel.ts";
import { SHAPES, type Dataset } from "./shapes.ts";

const out = new URL("../engine/tests/oracle/", import.meta.url);
mkdirSync(out, { recursive: true });

function data(ds: Dataset): Data {
  const n = ds.columns[0].values.length;
  return { rows: n, columns: ds.columns.map((c) => (c.values instanceof Float64Array ? { name: c.name, dtype: c.dtype, numbers: c.values } : { name: c.name, dtype: c.dtype, texts: c.values })) };
}

function panel(seed: number, plant: boolean): Data {
  const p = makePanel(300, 60, seed, plant, true);
  return data({ shape: "series", planted: [], columns: p.names.map((nm, j) => ({ name: nm, dtype: nm === "date" ? "DATE" : /permno|sic|exchcd|const/.test(nm) ? "BIGINT" : "DOUBLE", values: p.cols[j] })) });
}

const sets: [string, Data][] = [];
for (const [k, f] of Object.entries(SHAPES)) for (const plant of [false, true]) sets.push([`${k}-${plant ? "planted" : "clean"}`, data(f(1, plant))]);
for (const plant of [false, true]) sets.push([`panel-${plant ? "planted" : "clean"}`, panel(1, plant)]);
for (const plant of [false, true]) sets.push([`crsp-${plant ? "planted" : "clean"}`, makeCrsp(2, "date", plant, 300).d]);

for (const [name, d] of sets) {
  const plan = planOf(d);
  const s = plan.shape;
  const opts = { within: s.entity ? [s.entity] : [], time: s.time, level: "balanced" as const, exclude: [] };
  const e = examineAll(d, plan, opts);
  const fixture = {
    name,
    rows: d.rows,
    columns: d.columns.map((c) => ({ name: c.name, dtype: c.dtype, numbers: c.numbers ? Array.from(c.numbers, (x) => (Number.isFinite(x) ? x : null)) : undefined, texts: c.texts })),
    expected: {
      roles: Object.fromEntries(plan.roles.map((r) => [r.name, r.role])),
      shape: { kind: s.kind, entity: s.entity, time: s.time, frequency: s.frequency, key: s.key },
      issues: e.issues.map((i) => ({ kind: i.kind, column: i.column ?? null, reason: (i.p as { reason?: string })?.reason ?? null, count: i.count, weight: i.weight })),
    },
  };
  const gz = gzipSync(JSON.stringify(fixture));
  writeFileSync(new URL(`${name}.json.gz`, out), gz);
  console.log(`${name}: ${d.rows} rows, ${e.issues.length} issues, ${(gz.length / 1024).toFixed(0)} KB`);
}
