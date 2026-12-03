//! Rows least like the others: an Isolation Forest (Liu, Ting and Zhou, 2008)
//! over the checked columns, each value on a robust log-like scale and, in a
//! panel, measured against its own entity, plus, for each pair of strongly
//! correlated columns, how far the pair is from its usual relationship. Each
//! row's score is split among the variables by exact TreeSHAP.
//!
//! Splits are axis-parallel, so every split names one variable. At each split
//! a missing value goes with the larger side, so being missing never isolates
//! a row by itself (isotree's "impute" behaviour).

use std::collections::HashMap;

use indexmap::IndexMap;
use rayon::prelude::*;

use crate::analyse::Because;
use crate::cells::Input;
use crate::stats::{num_key, quantile_between, sorted};

/// One tree, as flat arrays. A node is a leaf when `feature[i] < 0`.
#[derive(Clone, Debug, Default)]
pub struct Tree {
    pub feature: Vec<i32>,
    pub threshold: Vec<f64>,
    pub left: Vec<i32>,
    pub right: Vec<i32>,
    /// Whether missing values go left.
    pub missing_left: Vec<bool>,
    /// Training rows that reached the node.
    pub cover: Vec<f64>,
    /// A leaf's path length: its depth plus the expected length below it.
    pub value: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Forest {
    pub trees: Vec<Tree>,
    pub sample_size: usize,
    /// The expected path length of a tree of `sample_size` rows, c(ψ).
    pub norm: f64,
    pub features: usize,
}

const EULER: f64 = 0.577_215_664_901_532_9;

/// The average path length of an unsuccessful search in a binary search tree of n points.
pub fn c(n: usize) -> f64 {
    match n {
        0 | 1 => 0.0,
        2 => 1.0,
        _ => 2.0 * (((n - 1) as f64).ln() + EULER) - (2.0 * (n - 1) as f64) / n as f64,
    }
}

/// A small, fast seeded generator (mulberry32), as the TypeScript engine had it.
pub struct Rng(u32);

impl Rng {
    pub fn new(seed: u32) -> Rng {
        Rng(seed)
    }

    pub fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        (t ^ (t >> 14)) as f64 / 4_294_967_296.0
    }
}

/// Grow a forest on `columns`, each holding the same `rows` values.
pub fn fit(columns: &[Vec<f64>], rows: usize, trees: usize, sample_size: usize, seed: u32) -> Forest {
    let psi = sample_size.min(rows);
    let mut random = Rng::new(seed);
    let limit = (psi.max(2) as f64).log2().ceil() as usize;
    let mut out = Vec::with_capacity(trees);
    for _ in 0..trees {
        // A sample without replacement (partial Fisher-Yates over an index map).
        let mut picked = vec![0usize; psi];
        let mut swaps: HashMap<usize, usize> = HashMap::new();
        for (i, slot) in picked.iter_mut().enumerate() {
            let j = i + (random.next_f64() * (rows - i) as f64).floor() as usize;
            let vj = swaps.get(&j).copied().unwrap_or(j);
            let vi = swaps.get(&i).copied().unwrap_or(i);
            swaps.insert(j, vi);
            *slot = vj;
        }
        out.push(grow(columns, picked, limit, &mut random));
    }
    Forest { trees: out, sample_size: psi, norm: c(psi), features: columns.len() }
}

fn grow(columns: &[Vec<f64>], sample: Vec<usize>, limit: usize, random: &mut Rng) -> Tree {
    let mut t = Tree::default();
    fn push(t: &mut Tree, count: usize, length: f64) -> usize {
        t.feature.push(-1);
        t.threshold.push(0.0);
        t.left.push(-1);
        t.right.push(-1);
        t.missing_left.push(false);
        t.cover.push(count as f64);
        t.value.push(length);
        t.feature.len() - 1
    }
    fn split(t: &mut Tree, id: usize, f: usize, th: f64, l: usize, r: usize, missing_left: bool) {
        t.feature[id] = f as i32;
        t.threshold[id] = th;
        t.left[id] = l as i32;
        t.right[id] = r as i32;
        t.missing_left[id] = missing_left;
        t.value[id] = 0.0;
    }
    fn node(t: &mut Tree, columns: &[Vec<f64>], idx: Vec<usize>, depth: usize, limit: usize, random: &mut Rng) -> usize {
        let id = push(t, idx.len(), depth as f64 + c(idx.len()));
        if depth >= limit || idx.len() <= 1 {
            return id;
        }
        // A variable chosen at random among those that still vary here.
        let mut candidates: Vec<(usize, f64, f64)> = Vec::new();
        for (f, col) in columns.iter().enumerate() {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &k in &idx {
                let v = col[k];
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            if hi > lo {
                candidates.push((f, lo, hi));
            }
        }
        if candidates.is_empty() {
            return id;
        }
        let (f, lo, hi) = candidates[(random.next_f64() * candidates.len() as f64).floor() as usize];
        let mut th = lo + random.next_f64() * (hi - lo);
        if th <= lo {
            th = (lo + hi) / 2.0;
        }
        let col = &columns[f];
        let (mut l, mut r, mut missing) = (Vec::new(), Vec::new(), Vec::new());
        for &k in &idx {
            let v = col[k];
            if v.is_nan() {
                missing.push(k);
            } else if v < th {
                l.push(k);
            } else {
                r.push(k);
            }
        }
        let go_left = l.len() >= r.len();
        if go_left {
            l.extend(missing);
        } else {
            r.extend(missing);
        }
        // A value farther than the node's range from the split, which the rows
        // grown on never came near, is isolated here (isotree's range penalty),
        // written as two more splits with leaves no training row reaches.
        let width = hi - lo;
        let below = push(t, 0, depth as f64 + 1.0);
        let guard = push(t, idx.len(), 0.0);
        let above = push(t, 0, depth as f64 + 1.0);
        let inner = push(t, idx.len(), 0.0);
        split(t, id, f, th - width, below, guard, false);
        split(t, guard, f, th + width, inner, above, true);
        let lchild = node(t, columns, l, depth + 1, limit, random);
        let rchild = node(t, columns, r, depth + 1, limit, random);
        split(t, inner, f, th, lchild, rchild, go_left);
        id
    }
    node(&mut t, columns, sample, 0, limit, random);
    t
}

/// The child of internal node `i` that a row with value `v` goes to.
fn next(tree: &Tree, i: usize, v: f64) -> usize {
    if v.is_nan() {
        return if tree.missing_left[i] { tree.left[i] } else { tree.right[i] } as usize;
    }
    (if v < tree.threshold[i] { tree.left[i] } else { tree.right[i] }) as usize
}

/// The path length of a row (its values by feature) in `tree`.
fn path_length(tree: &Tree, row: &dyn Fn(usize) -> f64) -> f64 {
    let mut i = 0;
    while tree.feature[i] >= 0 {
        i = next(tree, i, row(tree.feature[i] as usize));
    }
    tree.value[i]
}

/// Anomaly scores in (0, 1) of each row: near 1 is anomalous, below 0.5 normal. On all threads.
pub fn score(forest: &Forest, columns: &[Vec<f64>], rows: usize) -> Vec<f64> {
    let n = forest.trees.len() as f64;
    (0..rows)
        .into_par_iter()
        .map(|r| {
            let at = |f: usize| columns[f][r];
            let h: f64 = forest.trees.iter().map(|t| path_length(t, &at)).sum();
            2f64.powf(-h / n / forest.norm)
        })
        .collect()
}

#[derive(Clone, Copy)]
struct PathEl {
    d: i64,
    z: f64,
    o: f64,
    w: f64,
}

fn extend(m: &[PathEl], pz: f64, po: f64, pi: i64) -> Vec<PathEl> {
    let l = m.len();
    let mut out = m.to_vec();
    out.push(PathEl { d: pi, z: pz, o: po, w: if l == 0 { 1.0 } else { 0.0 } });
    for i in (0..l).rev() {
        out[i + 1].w += po * out[i].w * (i + 1) as f64 / (l + 1) as f64;
        out[i].w = pz * out[i].w * (l - i) as f64 / (l + 1) as f64;
    }
    out
}

fn unwind(m: &[PathEl], i: usize) -> Vec<PathEl> {
    let l = m.len() - 1;
    let mut out = m.to_vec();
    let mut n = out[l].w;
    let (o, z) = (out[i].o, out[i].z);
    for j in (0..l).rev() {
        if o != 0.0 {
            let t = out[j].w;
            out[j].w = n * (l + 1) as f64 / ((j + 1) as f64 * o);
            n = t - out[j].w * z * (l - j) as f64 / (l + 1) as f64;
        } else {
            out[j].w = out[j].w * (l + 1) as f64 / (z * (l - j) as f64);
        }
    }
    for j in i..l {
        out[j].d = out[j + 1].d;
        out[j].z = out[j + 1].z;
        out[j].o = out[j + 1].o;
    }
    out.pop();
    out
}

fn tree_shap(tree: &Tree, row: &dyn Fn(usize) -> f64, phi: &mut [f64]) {
    fn recurse(tree: &Tree, row: &dyn Fn(usize) -> f64, phi: &mut [f64], j: usize, m: &[PathEl], pz: f64, po: f64, pi: i64) {
        // A branch with no weight either way adds nothing, and its zero weights cannot be unwound.
        if pz == 0.0 && po == 0.0 {
            return;
        }
        let mut m = extend(m, pz, po, pi);
        if tree.feature[j] < 0 {
            for i in 1..m.len() {
                let w: f64 = unwind(&m, i).iter().map(|e| e.w).sum();
                phi[m[i].d as usize] += w * (m[i].o - m[i].z) * tree.value[j];
            }
            return;
        }
        let f = tree.feature[j] as usize;
        let hot = next(tree, j, row(f));
        let cold = if hot == tree.left[j] as usize { tree.right[j] } else { tree.left[j] } as usize;
        let (mut iz, mut io) = (1.0, 1.0);
        if let Some(k) = (1..m.len()).find(|&k| m[k].d == f as i64) {
            iz = m[k].z;
            io = m[k].o;
            m = unwind(&m, k);
        }
        recurse(tree, row, phi, hot, &m, iz * tree.cover[hot] / tree.cover[j], io, f as i64);
        recurse(tree, row, phi, cold, &m, iz * tree.cover[cold] / tree.cover[j], 0.0, f as i64);
    }
    recurse(tree, row, phi, 0, &[], 1.0, 1.0, -1);
}

/// Shapley values of a row's path length, by variable, over the forest
/// (TreeSHAP, path-dependent). Negative values shortened the path.
pub fn shap(forest: &Forest, row: &dyn Fn(usize) -> f64) -> Vec<f64> {
    let mut phi = vec![0.0; forest.features];
    for t in &forest.trees {
        tree_shap(t, row, &mut phi);
    }
    for p in phi.iter_mut() {
        *p /= forest.trees.len() as f64;
    }
    phi
}

/// The mean path length over the forest of the rows the trees were grown on.
pub fn expected_path_length(forest: &Forest) -> f64 {
    let total: f64 = forest
        .trees
        .iter()
        .map(|t| (0..t.feature.len()).filter(|&i| t.feature[i] < 0).map(|i| t.value[i] * t.cover[i] / t.cover[0]).sum::<f64>())
        .sum();
    total / forest.trees.len() as f64
}

/// The columns used in the forest, on a robust log-like scale:
/// asinh((x - median) / scale), each against its entity when there is one.
pub struct Prepared {
    pub columns: Vec<Vec<f64>>,
    pub names: Vec<String>,
}

pub fn prepare(input: &[Input], group: Option<&[f64]>) -> Prepared {
    let mut out = Prepared { columns: vec![], names: vec![] };
    for col in input {
        let v = col.values;
        let step = (v.len() / 20_000).max(1);
        let seen: Vec<f64> = (0..v.len()).step_by(step).map(|i| v[i]).filter(|x| !x.is_nan()).collect();
        if seen.is_empty() {
            continue;
        }
        let s = sorted(seen.iter().copied());
        let mut constant = s[0] == s[s.len() - 1];
        if constant {
            // The sample may have missed the rare different value.
            constant = !v.iter().any(|&x| !x.is_nan() && x != s[0]);
        }
        if constant {
            continue;
        }
        let centre = quantile_between(&s, 0.5);
        let dev = sorted(seen.iter().map(|x| (x - centre).abs()));
        let mut scale = quantile_between(&dev, 0.5) * 1.4826;
        if !(scale > 0.0) {
            scale = (quantile_between(&s, 0.95) - quantile_between(&s, 0.05)) / 3.29;
        }
        if !(scale > 0.0) {
            scale = (s[s.len() - 1] - s[0]) / 2.0;
            if scale == 0.0 || scale.is_nan() {
                scale = 1.0;
            }
        }
        let values = match group {
            Some(g) => within_group(v, g, scale),
            None => v.iter().map(|x| ((x - centre) / scale).asinh()).collect(),
        };
        out.columns.push(values);
        out.names.push(col.name.to_string());
    }
    out
}

/// Each value's distance from its group's median, in units of the group's
/// spread (never far below the column's), on the asinh scale. A group of a
/// single row is 0.
fn within_group(v: &[f64], group: &[f64], column_scale: f64) -> Vec<f64> {
    let mut rows: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, &g) in group.iter().enumerate() {
        rows.entry(num_key(g)).or_default().push(i);
    }
    let mut out = vec![0.0; v.len()];
    for idx in rows.values() {
        let vals: Vec<f64> = idx.iter().map(|&i| v[i]).filter(|x| !x.is_nan()).collect();
        if vals.len() < 2 {
            for &i in idx {
                out[i] = if v[i].is_nan() { f64::NAN } else { 0.0 };
            }
            continue;
        }
        let s = sorted(vals.iter().copied());
        let med = quantile_between(&s, 0.5);
        let dev = sorted(vals.iter().map(|x| (x - med).abs()));
        let mut scale = (quantile_between(&dev, 0.5) * 1.4826).max(column_scale * 0.05);
        if scale == 0.0 || scale.is_nan() {
            scale = if column_scale != 0.0 { column_scale } else { 1.0 };
        }
        for &i in idx {
            out[i] = ((v[i] - med) / scale).asinh();
        }
    }
    out
}

/// Rows scored at most, from the start: scoring every row of a huge file in the sample would take long.
pub const MAX_ROWS: usize = 300_000;

pub struct Scores {
    /// Each row's score in (0, 1), NaN past the rows scored.
    pub scores: Vec<f64>,
    /// Rows scored, from the start.
    pub scored: usize,
    forest: Forest,
    features: Vec<Vec<f64>>,
    names: Vec<Vec<String>>,
    original: HashMap<String, Vec<f64>>,
}

impl Scores {
    /// The variables that made a row stand out, largest share first.
    pub fn explain(&self, row: usize) -> Vec<Because> {
        let at = |f: usize| self.features[f][row];
        let phi = shap(&self.forest, &at);
        // Negative values shortened the row's paths; a pair's share goes half to each of its columns.
        let sum: f64 = phi.iter().filter(|&&v| v < 0.0).map(|v| -v).sum();
        let mut share: IndexMap<String, f64> = IndexMap::new();
        for (j, &v) in phi.iter().enumerate() {
            if v >= 0.0 || sum <= 0.0 {
                continue;
            }
            for column in &self.names[j] {
                *share.entry(column.clone()).or_insert(0.0) += -v / sum / self.names[j].len() as f64;
            }
        }
        let mut list: Vec<Because> = share.into_iter().map(|(column, sh)| Because { value: self.original[&column][row], column, share: sh }).collect();
        list.sort_by(|a, b| b.share.total_cmp(&a.share));
        // The largest share always, as in wide data every share is small; the next two if at least a tenth.
        list.into_iter().enumerate().filter(|(i, b)| b.share > 0.0 && (*i == 0 || b.share >= 0.1)).map(|(_, b)| b).take(3).collect()
    }
}

/// An Isolation Forest over `columns` (each against its entity when `group` is given).
pub fn forest_scores(columns: &[Input], group: Option<&[f64]>) -> Option<Scores> {
    let total = columns.first().map_or(0, |c| c.values.len());
    let n = total.min(MAX_ROWS);
    if n < 50 || columns.len() < 2 {
        return None;
    }
    let slice: Vec<Input> = columns.iter().map(|c| Input { name: c.name, values: &c.values[..n] }).collect();
    let p = prepare(&slice, group.map(|g| &g[..n]));
    if p.columns.len() < 2 {
        return None;
    }
    // Each pair of strongly correlated columns adds a feature: how far the pair is from its usual relationship.
    let mut features = p.columns.clone();
    let mut names: Vec<Vec<String>> = p.names.iter().map(|x| vec![x.clone()]).collect();
    for (a, b, r, mean, sd) in correlated_pairs(&p.columns, 0.6, 10) {
        let (xa, xb) = (&p.columns[a], &p.columns[b]);
        let k = (1.0 - r * r).max(1e-6).sqrt();
        features.push(xa.iter().zip(xb).map(|(va, vb)| ((va - mean[a]) / sd[a] - r * ((vb - mean[b]) / sd[b])) / k).collect());
        names.push(vec![p.names[a].clone(), p.names[b].clone()]);
    }
    let forest = fit(&features, n, 100, 256, 1021);
    let s = score(&forest, &features, n);
    let mut scores = vec![f64::NAN; total];
    scores[..n].copy_from_slice(&s);
    let original = slice.iter().map(|c| (c.name.to_string(), c.values.to_vec())).collect();
    Some(Scores { scores, scored: n, forest, features, names, original })
}

/// Pairs of columns whose correlation (on a sample of rows) is at least `min`
/// in size, strongest first, with each column's mean and standard deviation.
#[allow(clippy::type_complexity)]
fn correlated_pairs(columns: &[Vec<f64>], min: f64, most: usize) -> Vec<(usize, usize, f64, Vec<f64>, Vec<f64>)> {
    let n = columns[0].len();
    let step = (n / 20_000).max(1);
    let idx: Vec<usize> = (0..n).step_by(step).filter(|&i| columns.iter().all(|c| c[i].is_finite())).collect();
    if idx.len() < 30 {
        return vec![];
    }
    let mut mean = vec![0.0; columns.len()];
    let mut sd = vec![0.0; columns.len()];
    let std: Vec<Vec<f64>> = columns
        .iter()
        .enumerate()
        .map(|(j, c)| {
            let vals: Vec<f64> = idx.iter().map(|&i| c[i]).collect();
            mean[j] = vals.iter().sum::<f64>() / vals.len() as f64;
            let s = (vals.iter().map(|y| (y - mean[j]).powi(2)).sum::<f64>() / vals.len() as f64).sqrt();
            sd[j] = if s == 0.0 || s.is_nan() { 1.0 } else { s };
            vals.iter().map(|v| (v - mean[j]) / sd[j]).collect()
        })
        .collect();
    let mut pairs = Vec::new();
    for a in 0..columns.len() {
        for b in a + 1..columns.len() {
            let r = (0..idx.len()).map(|k| std[a][k] * std[b][k]).sum::<f64>() / idx.len() as f64;
            if r.abs() >= min && r.abs() < 0.999 {
                pairs.push((a, b, r, mean.clone(), sd.clone()));
            }
        }
    }
    pairs.sort_by(|x, y| y.2.abs().total_cmp(&x.2.abs()));
    pairs.truncate(most);
    pairs
}
