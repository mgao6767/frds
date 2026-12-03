// Isolation Forest (Liu, Ting and Zhou, 2008) with axis-parallel splits, so
// that every split names one variable and an anomaly can be explained by the
// variables that isolated it.
//
// Data are columns of numbers; NaN is a missing value. At each split a
// missing value goes with the larger side, so being missing never isolates a
// row by itself (isotree's "impute" behaviour).

/** One tree, as flat arrays. A node is a leaf when `feature[i] < 0`. */
export interface Tree {
  feature: Int32Array;
  threshold: Float64Array;
  left: Int32Array;
  right: Int32Array;
  /** Whether missing values go left. */
  missingLeft: Uint8Array;
  /** Training rows that reached the node. */
  cover: Float64Array;
  /** A leaf's path length: its depth plus the expected length below it. */
  value: Float64Array;
}

export interface Forest {
  trees: Tree[];
  /** Rows each tree was grown on. */
  sampleSize: number;
  /** The expected path length of a tree of `sampleSize` rows, c(ψ). */
  norm: number;
  features: number;
}

export interface FitOptions {
  trees?: number;
  sampleSize?: number;
  seed?: number;
}

const EULER = 0.5772156649015329;

/** The average path length of an unsuccessful search in a binary search tree of n points. */
export function c(n: number): number {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  return 2 * (Math.log(n - 1) + EULER) - (2 * (n - 1)) / n;
}

/** A small, fast seeded generator (mulberry32). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Grow a forest on `columns`, each holding the same `rows` values. */
export function fit(columns: Float64Array[], rows: number, opts: FitOptions = {}): Forest {
  const trees = opts.trees ?? 200;
  const psi = Math.min(opts.sampleSize ?? 256, rows);
  const random = rng(opts.seed ?? 1021);
  const limit = Math.ceil(Math.log2(Math.max(psi, 2)));
  const out: Tree[] = [];
  for (let t = 0; t < trees; t++) {
    // A sample without replacement (partial Fisher-Yates over an index map).
    const picked = new Int32Array(psi);
    const swaps = new Map<number, number>();
    for (let i = 0; i < psi; i++) {
      const j = i + Math.floor(random() * (rows - i));
      const vj = swaps.get(j) ?? j;
      swaps.set(j, swaps.get(i) ?? i);
      picked[i] = vj;
    }
    out.push(grow(columns, picked, limit, random));
  }
  return { trees: out, sampleSize: psi, norm: c(psi), features: columns.length };
}

function grow(columns: Float64Array[], sample: Int32Array, limit: number, random: () => number): Tree {
  const feature: number[] = [];
  const threshold: number[] = [];
  const left: number[] = [];
  const right: number[] = [];
  const missingLeft: number[] = [];
  const cover: number[] = [];
  const value: number[] = [];
  const push = (count: number, length: number): number => {
    feature.push(-1);
    threshold.push(0);
    left.push(-1);
    right.push(-1);
    missingLeft.push(0);
    cover.push(count);
    value.push(length);
    return feature.length - 1;
  };
  const split = (id: number, f: number, t: number, l: number, r: number, missingGoesLeft: boolean) => {
    feature[id] = f;
    threshold[id] = t;
    left[id] = l;
    right[id] = r;
    missingLeft[id] = missingGoesLeft ? 1 : 0;
    value[id] = 0;
  };
  const node = (idx: Int32Array, depth: number): number => {
    const id = push(idx.length, depth + c(idx.length));
    if (depth >= limit || idx.length <= 1) return id;
    // A variable chosen at random among those that still vary here.
    const candidates: [number, number, number][] = [];
    for (let f = 0; f < columns.length; f++) {
      const col = columns[f];
      let lo = Infinity;
      let hi = -Infinity;
      for (let k = 0; k < idx.length; k++) {
        const v = col[idx[k]];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      if (hi > lo) candidates.push([f, lo, hi]);
    }
    if (candidates.length === 0) return id;
    const [f, lo, hi] = candidates[Math.floor(random() * candidates.length)];
    let t = lo + random() * (hi - lo);
    if (t <= lo) t = (lo + hi) / 2;
    const col = columns[f];
    const l: number[] = [];
    const r: number[] = [];
    const missing: number[] = [];
    for (let k = 0; k < idx.length; k++) {
      const v = col[idx[k]];
      if (Number.isNaN(v)) missing.push(idx[k]);
      else if (v < t) l.push(idx[k]);
      else r.push(idx[k]);
    }
    const goLeft = l.length >= r.length;
    if (goLeft) l.push(...missing);
    else r.push(...missing);
    // A value farther than the node's range from the split, which the rows
    // grown on never came near, is isolated here, as isotree's range
    // penalty does. Written as two more splits on the same variable, with
    // leaves no training row reaches, so TreeSHAP stays exact.
    const width = hi - lo;
    const below = push(0, depth + 1);
    const guard = push(idx.length, 0);
    const above = push(0, depth + 1);
    const inner = push(idx.length, 0);
    split(id, f, t - width, below, guard, false);
    split(guard, f, t + width, inner, above, true);
    const lchild = node(Int32Array.from(l), depth + 1);
    const rchild = node(Int32Array.from(r), depth + 1);
    split(inner, f, t, lchild, rchild, goLeft);
    return id;
  };
  node(sample, 0);
  return {
    feature: Int32Array.from(feature),
    threshold: Float64Array.from(threshold),
    left: Int32Array.from(left),
    right: Int32Array.from(right),
    missingLeft: Uint8Array.from(missingLeft),
    cover: Float64Array.from(cover),
    value: Float64Array.from(value),
  };
}

/** The child of internal node `i` that a row with value `v` goes to. */
function next(tree: Tree, i: number, v: number): number {
  if (Number.isNaN(v)) return tree.missingLeft[i] ? tree.left[i] : tree.right[i];
  return v < tree.threshold[i] ? tree.left[i] : tree.right[i];
}

/** The path length of row `row` in `tree`. */
export function pathLength(tree: Tree, columns: Float64Array[], row: number): number {
  let i = 0;
  while (tree.feature[i] >= 0) i = next(tree, i, columns[tree.feature[i]][row]);
  return tree.value[i];
}

/** Anomaly scores in (0, 1) of rows `from..to`: near 1 is anomalous, below 0.5 normal. */
export function score(forest: Forest, columns: Float64Array[], from = 0, to = columns[0]?.length ?? 0): Float64Array {
  const out = new Float64Array(to - from);
  const n = forest.trees.length;
  for (let row = from; row < to; row++) {
    let h = 0;
    for (const tree of forest.trees) h += pathLength(tree, columns, row);
    out[row - from] = Math.pow(2, -h / n / forest.norm);
  }
  return out;
}

/** The mean path length over the forest of the rows the trees were grown on: E[f]. */
export function expectedPathLength(forest: Forest): number {
  let total = 0;
  for (const tree of forest.trees) {
    let e = 0;
    for (let i = 0; i < tree.feature.length; i++) if (tree.feature[i] < 0) e += (tree.value[i] * tree.cover[i]) / tree.cover[0];
    total += e;
  }
  return total / forest.trees.length;
}

/**
 * Each variable's share in isolating a row, read off its paths (in the
 * spirit of DIFFI): a split on a variable counts more the shorter the path it
 * lies on. Cheap; a baseline for `shap`.
 */
export function pathAttribution(forest: Forest, columns: Float64Array[], row: number): Float64Array {
  const out = new Float64Array(forest.features);
  for (const tree of forest.trees) {
    const seen: number[] = [];
    let i = 0;
    while (tree.feature[i] >= 0) {
      seen.push(tree.feature[i]);
      i = next(tree, i, columns[tree.feature[i]][row]);
    }
    const weight = 1 / Math.max(tree.value[i], 1);
    for (const f of seen) out[f] += weight / seen.length;
  }
  return out;
}

/**
 * Shapley values of the path length of `row`, by variable, summed over the
 * forest and divided by its size (TreeSHAP, path-dependent; Lundberg, Erion
 * and Lee, 2018). They add up to the row's mean path length minus
 * `expectedPathLength`; a negative value is a variable that shortened the
 * path, that is, made the row look anomalous.
 */
export function shap(forest: Forest, columns: Float64Array[], row: number): Float64Array {
  const phi = new Float64Array(forest.features);
  for (const tree of forest.trees) treeShap(tree, columns, row, phi);
  for (let f = 0; f < phi.length; f++) phi[f] /= forest.trees.length;
  return phi;
}

interface PathEl {
  d: number;
  z: number;
  o: number;
  w: number;
}

function extend(m: PathEl[], pz: number, po: number, pi: number): PathEl[] {
  const l = m.length;
  const out = m.map((e) => ({ ...e }));
  out.push({ d: pi, z: pz, o: po, w: l === 0 ? 1 : 0 });
  for (let i = l - 1; i >= 0; i--) {
    out[i + 1].w += (po * out[i].w * (i + 1)) / (l + 1);
    out[i].w = (pz * out[i].w * (l - i)) / (l + 1);
  }
  return out;
}

function unwind(m: PathEl[], i: number): PathEl[] {
  const l = m.length - 1;
  const out = m.map((e) => ({ ...e }));
  let n = out[l].w;
  const { o, z } = out[i];
  for (let j = l - 1; j >= 0; j--) {
    if (o !== 0) {
      const t = out[j].w;
      out[j].w = (n * (l + 1)) / ((j + 1) * o);
      n = t - (out[j].w * z * (l - j)) / (l + 1);
    } else {
      out[j].w = (out[j].w * (l + 1)) / (z * (l - j));
    }
  }
  for (let j = i; j < l; j++) {
    out[j].d = out[j + 1].d;
    out[j].z = out[j + 1].z;
    out[j].o = out[j + 1].o;
  }
  out.pop();
  return out;
}

function treeShap(tree: Tree, columns: Float64Array[], row: number, phi: Float64Array): void {
  const recurse = (j: number, m: PathEl[], pz: number, po: number, pi: number) => {
    // A branch with no weight either way, such as a leaf no training row
    // reached on a path the row does not take, adds nothing, and its zero
    // weights cannot be unwound.
    if (pz === 0 && po === 0) return;
    m = extend(m, pz, po, pi);
    if (tree.feature[j] < 0) {
      for (let i = 1; i < m.length; i++) {
        const w = unwind(m, i).reduce((s, e) => s + e.w, 0);
        phi[m[i].d] += w * (m[i].o - m[i].z) * tree.value[j];
      }
      return;
    }
    const f = tree.feature[j];
    const hot = next(tree, j, columns[f][row]);
    const cold = hot === tree.left[j] ? tree.right[j] : tree.left[j];
    let iz = 1;
    let io = 1;
    const k = m.findIndex((e, idx) => idx > 0 && e.d === f);
    if (k > 0) {
      iz = m[k].z;
      io = m[k].o;
      m = unwind(m, k);
    }
    recurse(hot, m, (iz * tree.cover[hot]) / tree.cover[j], io, f);
    recurse(cold, m, (iz * tree.cover[cold]) / tree.cover[j], 0, f);
  };
  recurse(0, [], 1, 1, -1);
}
