// Rows least like the others: an Isolation Forest over the checked columns,
// each value on the robust log-like scale and, in a panel, measured against
// its own entity (prepare.ts), plus, for each pair of strongly correlated
// columns, how far the pair is from its usual relationship; each row's score
// is split among the variables by exact TreeSHAP (iforest.ts).
//
// The forest's scores do not tell an error from a rare but real row: on the
// synthetic panels of bench/forest.ts, panels without errors have as many
// high scores as panels with them. So this is shown as "least like the
// others", for a look, beside the cell checks, which do find errors.

import { fit, score, shap } from "./iforest.ts";
import { prepare } from "./prepare.ts";
import type { Input } from "./cells.ts";

export interface Atypical {
  row: number;
  /** The forest's anomaly score in (0, 1); around 0.5 is ordinary. */
  score: number;
  /** The variables that made the row stand out, largest share first. */
  because: { column: string; value: number; share: number }[];
}

/** Rows scored at most, from the start: scoring every row of a huge file would take minutes. */
export const MAX_ROWS = 300_000;

export interface Forest {
  /** Each row's score in (0, 1), NaN past the rows scored. */
  scores: Float64Array;
  /** Rows scored, from the start. */
  scored: number;
  /** The variables that made a row stand out, largest share first. */
  explain(row: number): { column: string; value: number; share: number }[];
}

/** An Isolation Forest over `columns` (each against its entity when `group` is given). */
export function forestScores(columns: Input[], group: Float64Array | null): Forest | null {
  const total = columns[0]?.values.length ?? 0;
  const n = Math.min(total, MAX_ROWS);
  if (n < 50 || columns.length < 2) return null;
  const slice = columns.map((c) => ({ name: c.name, values: c.values.subarray(0, n) }));
  const p = prepare(slice, { robust: true, group: group ? group.subarray(0, n) : undefined });
  if (p.columns.length < 2) return null;
  // A forest that splits on one variable at a time cannot see a row that
  // breaks a relationship between two: each value is ordinary. So each pair
  // of strongly correlated columns adds a feature, how far the pair is from
  // its usual relationship, and its share is reported against both names.
  const features = [...p.columns];
  const names: string[][] = p.names.map((x) => [x]);
  for (const { a, b, r, mean, sd } of correlatedPairs(p.columns, 0.6, 10)) {
    const xa = p.columns[a];
    const xb = p.columns[b];
    const k = Math.sqrt(Math.max(1 - r * r, 1e-6));
    // The standardized residual of a on b: how far a is from what b says.
    features.push(Float64Array.from(xa, (v, i) => ((v - mean[a]) / sd[a] - r * ((xb[i] - mean[b]) / sd[b])) / k));
    names.push([p.names[a], p.names[b]]);
  }
  const forest = fit(features, n, { trees: 100, seed: 1021 });
  const s = score(forest, features);
  const scores = new Float64Array(total).fill(NaN);
  scores.set(s);
  const original = new Map(slice.map((c) => [c.name, c.values]));
  const explain = (row: number) => {
    const phi = shap(forest, features, row);
    // Negative values shortened the row's paths: they made it stand out. A
    // pair's share goes half to each of its columns.
    let sum = 0;
    for (const v of phi) if (v < 0) sum -= v;
    const share = new Map<string, number>();
    phi.forEach((v, j) => {
      if (v >= 0 || sum <= 0) return;
      for (const column of names[j]) share.set(column, (share.get(column) ?? 0) + -v / sum / names[j].length);
    });
    // The largest share always, as in wide data every share is small; the
    // next two if they are at least a tenth.
    return [...share]
      .map(([column, sh]) => ({ column, value: original.get(column)![row], share: sh }))
      .sort((a, b) => b.share - a.share)
      .filter((b, i) => b.share > 0 && (i === 0 || b.share >= 0.1))
      .slice(0, 3);
  };
  return { scores, scored: n, explain };
}

export function atypicalRows(columns: Input[], group: Float64Array | null, count = 20, skip = new Set<number>()): { rows: Atypical[]; scored: number } {
  const f = forestScores(columns, group);
  if (!f) return { rows: [], scored: Math.min(columns[0]?.values.length ?? 0, MAX_ROWS) };
  const order = Array.from({ length: f.scored }, (_, i) => i)
    .filter((i) => !skip.has(i))
    .sort((a, b) => f.scores[b] - f.scores[a])
    .slice(0, count);
  return { rows: order.map((row) => ({ row, score: f.scores[row], because: f.explain(row) })), scored: f.scored };
}

/**
 * Pairs of columns whose correlation (on a sample of rows) is at least `min`
 * in size, strongest first, with each column's mean and standard deviation.
 */
function correlatedPairs(columns: Float64Array[], min: number, most: number): { a: number; b: number; r: number; mean: number[]; sd: number[] }[] {
  const n = columns[0].length;
  const step = Math.max(1, Math.floor(n / 20_000));
  const idx: number[] = [];
  for (let i = 0; i < n; i += step) if (columns.every((c) => Number.isFinite(c[i]))) idx.push(i);
  if (idx.length < 30) return [];
  const mean: number[] = [];
  const sd: number[] = [];
  const std = columns.map((c, j) => {
    const vals = idx.map((i) => c[i]);
    mean[j] = vals.reduce((x, y) => x + y, 0) / vals.length;
    sd[j] = Math.sqrt(vals.reduce((x, y) => x + (y - mean[j]) ** 2, 0) / vals.length) || 1;
    return vals.map((v) => (v - mean[j]) / sd[j]);
  });
  const pairs: { a: number; b: number; r: number; mean: number[]; sd: number[] }[] = [];
  for (let a = 0; a < columns.length; a++) {
    for (let b = a + 1; b < columns.length; b++) {
      let r = 0;
      for (let k = 0; k < idx.length; k++) r += std[a][k] * std[b][k];
      r /= idx.length;
      if (Math.abs(r) >= min && Math.abs(r) < 0.999) pairs.push({ a, b, r, mean, sd });
    }
  }
  return pairs.sort((x, y) => Math.abs(y.r) - Math.abs(x.r)).slice(0, most);
}
