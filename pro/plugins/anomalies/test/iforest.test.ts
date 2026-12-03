// node --test plugins/anomalies/test/
import { test } from "node:test";
import assert from "node:assert/strict";
import { expectedPathLength, fit, pathLength, rng, score, shap, type Forest, type Tree } from "../src/iforest.ts";

function data(rows: number, features: number, seed: number): Float64Array[] {
  const r = rng(seed);
  return Array.from({ length: features }, (_, f) => Float64Array.from({ length: rows }, () => (f === 2 && r() < 0.1 ? NaN : r() * 10 + f)));
}

/** f_S(x): the path length when only the variables in S are known (path-dependent). */
function conditional(tree: Tree, cols: Float64Array[], row: number, known: Set<number>, j = 0): number {
  if (tree.feature[j] < 0) return tree.value[j];
  const f = tree.feature[j];
  if (known.has(f)) {
    const v = cols[f][row];
    const go = Number.isNaN(v) ? (tree.missingLeft[j] ? tree.left[j] : tree.right[j]) : v < tree.threshold[j] ? tree.left[j] : tree.right[j];
    return conditional(tree, cols, row, known, go);
  }
  const l = tree.left[j];
  const r = tree.right[j];
  return (tree.cover[l] * conditional(tree, cols, row, known, l) + tree.cover[r] * conditional(tree, cols, row, known, r)) / tree.cover[j];
}

function bruteShap(forest: Forest, cols: Float64Array[], row: number): number[] {
  const m = cols.length;
  const fact = (n: number): number => (n <= 1 ? 1 : n * fact(n - 1));
  const phi = new Array(m).fill(0);
  for (const tree of forest.trees) {
    for (let i = 0; i < m; i++) {
      for (let mask = 0; mask < 1 << m; mask++) {
        if (mask & (1 << i)) continue;
        const s = new Set<number>();
        for (let k = 0; k < m; k++) if (mask & (1 << k)) s.add(k);
        const w = (fact(s.size) * fact(m - s.size - 1)) / fact(m);
        const with_ = new Set(s).add(i);
        phi[i] += w * (conditional(tree, cols, row, with_) - conditional(tree, cols, row, s));
      }
    }
  }
  return phi.map((p) => p / forest.trees.length);
}

test("TreeSHAP equals exact Shapley values and adds up", () => {
  const cols = data(500, 5, 7);
  const forest = fit(cols, 500, { trees: 20, sampleSize: 64, seed: 3 });
  const e = expectedPathLength(forest);
  for (const row of [0, 17, 123, 499]) {
    const phi = shap(forest, cols, row);
    const exact = bruteShap(forest, cols, row);
    for (let i = 0; i < 5; i++) assert.ok(Math.abs(phi[i] - exact[i]) < 1e-9, `row ${row} var ${i}: ${phi[i]} vs ${exact[i]}`);
    const h = forest.trees.reduce((s, t) => s + pathLength(t, cols, row), 0) / forest.trees.length;
    const sum = phi.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - (h - e)) < 1e-9, `sum ${sum} vs ${h - e}`);
  }
});

test("an obvious outlier scores high, and its variable is blamed", () => {
  const cols = data(2000, 4, 11);
  cols[1][42] = 500; // far outside 1..11
  const forest = fit(cols, 2000, { seed: 5 });
  const s = score(forest, cols);
  const rank = [...s].filter((v) => v > s[42]).length;
  assert.equal(rank, 0, "the planted row scores highest");
  assert.ok(s[42] > 0.6);
  const phi = shap(forest, cols, 42);
  const most = phi.indexOf(Math.min(...phi));
  assert.equal(most, 1);
});
