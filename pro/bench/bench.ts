// How well anomalies are found and explained on the synthetic panel.
//
//   node bench/bench.ts [isotree-scores.csv]
//
// For each way of preparing the columns: how many of the 200 planted rows
// are among the 200 highest scores (and the 1,000 highest), and, for planted
// rows in the top 1,000, how often the variable blamed first is one the
// error touched, by TreeSHAP and by the cheaper path count.

import { readFileSync } from "node:fs";
import { fit, pathAttribution, score, shap } from "../plugins/anomalies/src/iforest.ts";
import { prepare } from "../plugins/anomalies/src/prepare.ts";
import { makePanel, type Planted } from "./panel.ts";

const { names, cols, planted } = makePanel(2000, 60);
const n = cols[0].length;
const truth = new Map<number, Planted>(planted.map((p) => [p.row, p]));

function found(scores: Float64Array | number[], top: number): number {
  const order = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a]);
  return order.slice(0, top).filter((i) => truth.has(i)).length;
}

function byKind(scores: Float64Array | number[], top: number): string {
  const order = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a]);
  const inTop = new Set(order.slice(0, top));
  const kinds = new Map<string, [number, number]>();
  for (const p of planted) {
    const k = kinds.get(p.kind) ?? [0, 0];
    k[1]++;
    if (inTop.has(p.row)) k[0]++;
    kinds.set(p.kind, k);
  }
  return [...kinds].map(([k, [a, b]]) => `${k} ${a}/${b}`).join(", ");
}

const variants: [string, { robust: boolean; drop: string[]; group?: boolean }][] = [
  ["raw, all columns", { robust: false, drop: [] }],
  ["robust, all columns", { robust: true, drop: [] }],
  ["robust, no identifiers", { robust: true, drop: ["permno", "sic", "exchcd"] }],
  ["within each firm, no identifiers", { robust: true, drop: ["permno", "sic", "exchcd"], group: true }],
];
for (const [label, v] of variants) {
  const input = names.map((name, i) => ({ name, values: cols[i] })).filter((c) => !v.drop.includes(c.name));
  const t0 = performance.now();
  const p = prepare(input, { robust: v.robust, group: v.group ? cols[names.indexOf("permno")] : undefined });
  const forest = fit(p.columns, n, { trees: 200, seed: 1 });
  const t1 = performance.now();
  const s = score(forest, p.columns);
  const t2 = performance.now();
  // Explanations for the planted rows among the 1,000 highest.
  const order = Array.from(s.keys()).sort((a, b) => s[b] - s[a]).slice(0, 1000);
  let explained = 0;
  let shapHits = 0;
  let pathHits = 0;
  const t3 = performance.now();
  for (const row of order) {
    const truthRow = truth.get(row);
    if (!truthRow) continue;
    explained++;
    const phi = shap(forest, p.columns, row);
    const blamedShap = p.names[phi.indexOf(Math.min(...phi))];
    const path = pathAttribution(forest, p.columns, row);
    const blamedPath = p.names[path.indexOf(Math.max(...path))];
    if (truthRow.vars.includes(blamedShap)) shapHits++;
    if (truthRow.vars.includes(blamedPath)) pathHits++;
  }
  const t4 = performance.now();
  console.log(`\n${label} (${p.names.length} columns; skipped ${p.skipped.map((s) => `${s.name} (${s.why})`).join(", ") || "none"})`);
  console.log(`  found: ${found(s, 200)}/200 in the top 200, ${found(s, 1000)}/200 in the top 1,000`);
  console.log(`  top 200 by kind: ${byKind(s, 200)}`);
  console.log(`  blamed the planted variable: TreeSHAP ${shapHits}/${explained}, path count ${pathHits}/${explained}`);
  console.log(
    `  fit ${(t1 - t0).toFixed(0)} ms, score ${n} rows ${(t2 - t1).toFixed(0)} ms (${((n / (t2 - t1)) * 1000 / 1e6).toFixed(2)} M rows/s), explain ${explained} rows ${(t4 - t3).toFixed(0)} ms`,
  );
}

// Cell by cell: how rare each value's distance is among its column's, both
// against the whole column and against its firm; a row is as unusual as its
// rarest cell, which is also its explanation.
{
  const drop = ["permno", "sic", "exchcd"];
  const input = names.map((name, i) => ({ name, values: cols[i] })).filter((c) => !drop.includes(c.name));
  const t0 = performance.now();
  const global = prepare(input, { robust: true });
  const within = prepare(input, { robust: true, group: cols[names.indexOf("permno")] });
  const rowScore = new Float64Array(n);
  const blame = new Int32Array(n).fill(-1);
  for (const view of [global, within]) {
    view.columns.forEach((col, j) => {
      // Rank of |distance|: the share of the column at least as far out.
      const order = Array.from(col.keys()).filter((i) => !Number.isNaN(col[i])).sort((a, b) => Math.abs(col[b]) - Math.abs(col[a]));
      order.forEach((i, rank) => {
        const surprise = -Math.log10((rank + 1) / order.length);
        if (surprise > rowScore[i]) {
          rowScore[i] = surprise;
          blame[i] = j;
        }
      });
    });
  }
  const t1 = performance.now();
  const order = Array.from(rowScore.keys()).sort((a, b) => rowScore[b] - rowScore[a]).slice(0, 1000);
  let hits = 0;
  let explained = 0;
  for (const row of order) {
    const p = truth.get(row);
    if (!p) continue;
    explained++;
    if (p.vars.includes(global.names[blame[row]])) hits++;
  }
  console.log(`
cell by cell, against the column and against the firm`);
  console.log(`  found: ${found(rowScore, 200)}/200 in the top 200, ${found(rowScore, 1000)}/200 in the top 1,000`);
  console.log(`  top 200 by kind: ${byKind(rowScore, 200)}`);
  console.log(`  blamed the planted variable: ${hits}/${explained}; ${(t1 - t0).toFixed(0)} ms`);
}

// Cell by cell, by how far: each value's robust distance (against the
// column, and against its firm) over the column's 99.9th percentile of such
// distances, so a column's ordinary extremes score about 1 and only values
// well beyond them score more; and a sign the column almost never has (a
// negative price) as surprising as its rarity.
{
  const drop = ["permno", "sic", "exchcd"];
  const input = names.map((name, i) => ({ name, values: cols[i] })).filter((c) => !drop.includes(c.name));
  const t0 = performance.now();
  const group = cols[names.indexOf("permno")];
  const rowScore = new Float64Array(n);
  const blame = new Int32Array(n).fill(-1);
  const consider = (j: number, i: number, s: number) => {
    if (s > rowScore[i]) {
      rowScore[i] = s;
      blame[i] = j;
    }
  };
  const robust = prepare(input, { robust: false });
  robust.columns.forEach((v, j) => {
    // Distances against the column and against the firm, unbent.
    const sorted = Float64Array.from(v.filter((x) => !Number.isNaN(x))).sort();
    const med = sorted[Math.floor(sorted.length / 2)];
    const dev = Float64Array.from(sorted, (x) => Math.abs(x - med)).sort();
    const scale = dev[Math.floor(dev.length / 2)] * 1.4826 || 1;
    const views: Float64Array[] = [Float64Array.from(v, (x) => (x - med) / scale)];
    const byFirm = new Map<number, number[]>();
    for (let i = 0; i < n; i++) if (!Number.isNaN(v[i])) (byFirm.get(group[i]) ?? byFirm.set(group[i], []).get(group[i])!).push(i);
    const w = new Float64Array(n).fill(NaN);
    for (const idx of byFirm.values()) {
      const xs = Float64Array.from(idx, (i) => v[i]).sort();
      const m = xs[Math.floor(xs.length / 2)];
      const d = Float64Array.from(xs, (x) => Math.abs(x - m)).sort();
      const sc = Math.max(d[Math.floor(d.length / 2)] * 1.4826, scale * 0.05);
      for (const i of idx) w[i] = (v[i] - m) / sc;
    }
    views.push(w);
    for (const view of views) {
      const abs = Float64Array.from(view.filter((x) => !Number.isNaN(x)), Math.abs).sort();
      const q = abs[Math.floor(abs.length * 0.999)] || 1;
      for (let i = 0; i < n; i++) if (!Number.isNaN(view[i])) consider(j, i, Math.abs(view[i]) / q);
    }
    // A sign the column almost never has.
    const negatives = sorted.filter((x) => x < 0).length;
    const share = negatives / sorted.length;
    if (share > 0 && share < 0.001) for (let i = 0; i < n; i++) if (v[i] < 0) consider(j, i, 1 + -Math.log10(share));
  });
  const t1 = performance.now();
  const order = Array.from(rowScore.keys()).sort((a, b) => rowScore[b] - rowScore[a]).slice(0, 1000);
  let hits = 0;
  let explained = 0;
  for (const row of order) {
    const p = truth.get(row);
    if (!p) continue;
    explained++;
    if (p.vars.includes(robust.names[blame[row]])) hits++;
  }
  console.log(`
cell by cell, by how far beyond the column's own extremes, and by rare sign`);
  console.log(`  found: ${found(rowScore, 200)}/200 in the top 200, ${found(rowScore, 1000)}/200 in the top 1,000`);
  console.log(`  top 200 by kind: ${byKind(rowScore, 200)}`);
  console.log(`  blamed the planted variable: ${hits}/${explained}; ${(t1 - t0).toFixed(0)} ms`);
}

const isotree = process.argv[2];
if (isotree) {
  const lines = readFileSync(isotree, "utf8").trim().split(/\r?\n/).slice(1);
  const s = lines.map(Number);
  console.log(`\nisotree (R), its defaults on all columns`);
  console.log(`  found: ${found(s, 200)}/200 in the top 200, ${found(s, 1000)}/200 in the top 1,000`);
  console.log(`  top 200 by kind: ${byKind(s, 200)}`);
}
