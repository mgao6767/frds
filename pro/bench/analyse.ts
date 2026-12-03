// The whole analysis (plugins/anomalies/src/analyse.ts) on planted panels,
// cell-level and row-level errors together, and on the same panels without
// errors: what each kind of planted error is found as, and how much a clean
// panel lists, at each level.
//
//   node bench/analyse.ts [fewer|balanced|more] [seeds, e.g. 4,5]

import { analyseObservations, analyseValues, type KeyColumn, type Level } from "../plugins/anomalies/src/analyse.ts";
import { looksLikeIdentifier } from "../plugins/anomalies/src/cells.ts";
import { makePanel } from "./panel.ts";

const dtype = (name: string) => (name === "date" ? "DATE" : "DOUBLE");
const level = (process.argv[2] ?? "balanced") as Level;
for (const seed of (process.argv[3] ?? "1,2,3").split(",").map(Number)) {
  for (const plant of [true, false]) {
    const { names, cols, planted } = makePanel(2000, 60, seed, plant, true);
    const col = (n: string) => cols[names.indexOf(n)];
    const measured = names.filter((n) => !looksLikeIdentifier(n, dtype(n), col(n), col(n).length)).map((name) => ({ name, values: col(name) }));
    const keys: KeyColumn[] = ["permno", "date", "sic", "exchcd"].map((name) => ({ name, dtype: dtype(name), values: col(name) }));
    const opts = { within: ["permno"], time: "date", level };
    const t0 = performance.now();
    const first = analyseValues(measured, keys, opts);
    const t1 = performance.now();
    const a = analyseObservations(first, measured, opts);
    const t2 = performance.now();
    const valueRows = new Map<number, string[]>();
    for (const f of a.values) valueRows.set(f.row, [...(valueRows.get(f.row) ?? []), f.column]);
    const obsRows = new Map(a.observations!.map((o) => [o.row, o]));
    const repeated = new Set(a.repeatedKeys?.examples.flat() ?? []);
    const timing = `values ${((t1 - t0) / 1000).toFixed(1)} s, rows ${((t2 - t1) / 1000).toFixed(1)} s`;
    if (!plant) {
      console.log(`seed ${seed} clean  : ${a.valuesTotal} values, ${a.observations!.length} observations, ${a.repeatedKeys?.sets} repeated keys, ${a.repeatedRows?.sets} repeated rows | ${timing}`);
      continue;
    }
    const kinds = new Map<string, { n: number; value: number; obs: number; rep: number; any: number }>();
    for (const p of planted) {
      const k = kinds.get(p.kind) ?? { n: 0, value: 0, obs: 0, rep: 0, any: 0 };
      k.n++;
      const v = (valueRows.get(p.row) ?? []).some((c) => p.vars.includes(c));
      const o = obsRows.has(p.row);
      const r = repeated.has(p.row);
      k.value += +v;
      k.obs += +o;
      k.rep += +r;
      k.any += +(v || o || r);
      kinds.set(p.kind, k);
    }
    const truth = new Set(planted.map((p) => p.row));
    const otherValues = a.values.filter((f) => !truth.has(f.row)).length;
    const otherObs = a.observations!.filter((o) => !truth.has(o.row)).length;
    console.log(`seed ${seed} planted: ${a.valuesTotal} values (${otherValues} not planted), ${a.observations!.length} observations (${otherObs} not planted), ${a.repeatedKeys?.sets} repeated keys | ${timing}`);
    for (const [kind, k] of kinds) console.log(`   ${kind.padEnd(24)} found ${k.any}/${k.n}: as value ${k.value}, as observation ${k.obs}, as repeated key ${k.rep}`);
  }
}
