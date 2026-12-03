// The shipped cell checks (plugins/anomalies/src/cells.ts) on five planted
// panels and on the same five without errors: how many planted rows are
// found and rightly explained, and how many findings a clean panel gets, at
// several cut-offs of the score.
//
//   node bench/cells.ts

import { looksLikeIdentifier, unusualCells } from "../plugins/anomalies/src/cells.ts";
import { makePanel } from "./panel.ts";

const cuts = [1, 1.5, 2, 3, 5];
const dtype = (name: string) => (name === "date" ? "DATE" : "DOUBLE");
const rows: string[] = [];
for (let seed = 1; seed <= 5; seed++) {
  for (const plant of [true, false]) {
    const { names, cols, planted } = makePanel(2000, 60, seed, plant);
    const col = (n: string) => cols[names.indexOf(n)];
    const inputs = names.filter((n) => !looksLikeIdentifier(n, dtype(n), col(n), col(n).length)).map((name) => ({ name, values: col(name) }));
    const { findings } = unusualCells(inputs, col("permno"), 100_000, 0);
    const truth = new Map(planted.map((p) => [p.row, p]));
    const parts = cuts.map((c) => {
      const above = findings.filter((f) => f.score > c);
      const hits = above.filter((f) => truth.has(f.row));
      const right = hits.filter((f) => truth.get(f.row)!.vars.includes(f.column)).length;
      return plant ? `>${c}: ${hits.length}/200 found (${right} right), ${above.length - hits.length} other` : `>${c}: ${above.length}`;
    });
    const top200 = findings.slice(0, 200).filter((f) => truth.has(f.row)).length;
    rows.push(`seed ${seed} ${plant ? "planted" : "clean  "} ${plant ? `top 200: ${top200}/200 | ` : "listed  "}${parts.join(" | ")}`);
  }
}
console.log(rows.join("\n"));
