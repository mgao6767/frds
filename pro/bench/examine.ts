// Every fixture (bench/shapes.ts, and the firm-month panel), clean and with
// planted errors, examined as the plugin would with its own guesses: what it
// takes the dataset to be, and the issues it lists.
//
//   node bench/examine.ts [seed]

import { examineAll, planOf, type Data } from "../plugins/anomalies/src/examine.ts";
import { makePanel } from "./panel.ts";
import { SHAPES, type Dataset } from "./shapes.ts";

const seed = Number(process.argv[2] ?? 1);
const sets: [string, () => Dataset][] = Object.entries(SHAPES).map(([k, f]) => [k, () => f(seed, true)]);
function panel(plant: boolean): Dataset {
  const p = makePanel(2000, 60, seed, plant, true);
  return { shape: "series", planted: [], columns: p.names.map((nm, j) => ({ name: nm, dtype: nm === "date" ? "DATE" : /permno|sic|exchcd|const/.test(nm) ? "BIGINT" : "DOUBLE", values: p.cols[j] })) };
}
const all: [string, Dataset][] = [];
for (const [k, f] of Object.entries(SHAPES)) {
  all.push([`${k} clean`, f(seed, false)]);
  all.push([`${k} planted`, f(seed, true)]);
}
all.push(["panel clean", panel(false)], ["panel planted", panel(true)]);
void sets;
for (const [label, ds] of all) {
  const n = ds.columns[0].values.length;
  const d: Data = { rows: n, columns: ds.columns.map((c) => (c.values instanceof Float64Array ? { name: c.name, dtype: c.dtype, numbers: c.values } : { name: c.name, dtype: c.dtype, texts: c.values })) };
  const t = performance.now();
  const plan = planOf(d);
  const s = plan.shape;
  const opts = { within: (s.kind === "panel" || s.kind === "events") && s.entity ? [s.entity] : [], time: s.time, level: "balanced" as const, exclude: [] };
  const e = examineAll(d, plan, opts);
  console.log(`\n${label} (${n} rows, ${((performance.now() - t) / 1000).toFixed(1)} s): ${s.kind}, entity ${s.entity}, time ${s.time} ${s.frequency ?? ""}, key ${s.key?.join("+") ?? "-"}`);
  for (const i of e.issues) {
    const extra = i.kind === "values" ? ` ${(i.p as { reason: string }).reason}${(i.p as { ratio: number | null }).ratio ? ` ×${(i.p as { ratio: number }).ratio}` : ""}` : "";
    console.log(`   w${i.weight} ${i.kind}${extra} ${i.column ?? ""}: ${i.count}`);
  }
  for (const p of ds.planted) console.log(`   planted: ${p.kind} @${p.column} (${p.rows.length})`);
}
