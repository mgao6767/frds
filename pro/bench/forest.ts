// The forest's scores on planted and clean panels: where to cut so a clean
// panel lists little.
import { fit, score } from "../plugins/anomalies/src/iforest.ts";
import { prepare } from "../plugins/anomalies/src/prepare.ts";
import { looksLikeIdentifier } from "../plugins/anomalies/src/cells.ts";
import { makePanel } from "./panel.ts";
const dtype = (n: string) => (n === "date" ? "DATE" : "DOUBLE");
for (const seed of [1, 2, 3]) {
  for (const plant of [true, false]) {
    const { names, cols, planted } = makePanel(2000, 60, seed, plant);
    const col = (n: string) => cols[names.indexOf(n)];
    const inputs = names.filter((n) => !looksLikeIdentifier(n, dtype(n), col(n), col(n).length)).map((name) => ({ name, values: col(name) }));
    const p = prepare(inputs, { robust: true, group: col("permno") });
    const f = fit(p.columns, col("permno").length, { trees: 100, seed: 1 });
    const t = performance.now();
    const s = score(f, p.columns);
    const ms = performance.now() - t;
    const truth = new Set(planted.map((x) => x.row));
    const line = [0.6, 0.65, 0.7, 0.75].map((c) => {
      const above = [...s.keys()].filter((i) => s[i] > c);
      return `>${c}: ${above.length} (${above.filter((i) => truth.has(i)).length} planted)`;
    });
    console.log(`seed ${seed} ${plant ? "planted" : "clean  "} max ${Math.max(...s).toFixed(3)} | ${line.join(" | ")} | score ${ms.toFixed(0)} ms`);
  }
}
