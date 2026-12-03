// Does the forest find planted rows the cell checks miss?
import { fit, score } from "../plugins/anomalies/src/iforest.ts";
import { prepare } from "../plugins/anomalies/src/prepare.ts";
import { makePanel } from "./panel.ts";
const { names, cols, planted } = makePanel(2000, 60);
const n = cols[0].length;
const drop = ["permno", "sic", "exchcd"];
const input = names.map((name, i) => ({ name, values: cols[i] })).filter((c) => !drop.includes(c.name));
const group = cols[names.indexOf("permno")];
// Cell scores as in bench.ts (distance over the column's 99.9th percentile, against column and firm; rare sign).
const raw = prepare(input, { robust: false });
const cell = new Float64Array(n);
raw.columns.forEach((v) => {
  const sorted = Float64Array.from(v.filter((x) => !Number.isNaN(x))).sort();
  const med = sorted[Math.floor(sorted.length / 2)];
  const dev = Float64Array.from(sorted, (x) => Math.abs(x - med)).sort();
  const scale = dev[Math.floor(dev.length / 2)] * 1.4826 || 1;
  const views = [Float64Array.from(v, (x) => (x - med) / scale)];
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
    for (let i = 0; i < n; i++) if (!Number.isNaN(view[i])) cell[i] = Math.max(cell[i], Math.abs(view[i]) / q);
  }
  const share = sorted.filter((x) => x < 0).length / sorted.length;
  if (share > 0 && share < 0.001) for (let i = 0; i < n; i++) if (v[i] < 0) cell[i] = Math.max(cell[i], 1 - Math.log10(share));
});
const top = (s: Float64Array, k: number) => new Set(Array.from(s.keys()).sort((a, b) => s[b] - s[a]).slice(0, k));
const cellTop = top(cell, 200);
for (const [label, p] of [["forest, within firm", prepare(input, { robust: true, group })], ["forest, whole columns", prepare(input, { robust: true })]] as const) {
  const forest = fit(p.columns, n, { trees: 200, seed: 1 });
  const fTop = top(score(forest, p.columns), 200);
  const extra = planted.filter((x) => fTop.has(x.row) && !cellTop.has(x.row));
  const kinds = new Map<string, number>();
  for (const x of extra) kinds.set(x.kind, (kinds.get(x.kind) ?? 0) + 1);
  console.log(`${label}: top 200 holds ${planted.filter((x) => fTop.has(x.row)).length} planted; ${extra.length} the cell checks' top 200 missed (${[...kinds].map(([k, v]) => `${k} ${v}`).join(", ") || "none"})`);
}
console.log(`cell checks alone: ${planted.filter((x) => cellTop.has(x.row)).length}/200`);
