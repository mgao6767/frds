//! Fellegi and Sunter's model. For each level of each comparison, `u` is how
//! often unrelated pairs show it (counted on pairs drawn at random) and `m`
//! how often true links do (fitted by EM on the candidate pairs, no labels
//! needed). A level's weight is log2(m / u).

use std::collections::BTreeMap;

/// `n` pairs drawn at random, the same every run.
pub fn random_pairs(na: usize, nb: usize, n: usize) -> Vec<(usize, usize)> {
    let total = na as u128 * nb as u128;
    if total <= n as u128 {
        return (0..na).flat_map(|i| (0..nb).map(move |j| (i, j))).collect();
    }
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    (0..n).map(|_| ((next() % na as u64) as usize, (next() % nb as u64) as usize)).collect()
}

pub struct Fit {
    pub m: Vec<Vec<f64>>,
    pub u: Vec<Vec<f64>>,
    pub prior_bits: f64,
    pub share: f64,
}

/// Counts of each pattern of levels.
fn patterns(pairs: &[Vec<Option<u8>>]) -> Vec<(Vec<Option<u8>>, f64)> {
    let mut counts: BTreeMap<&[Option<u8>], f64> = BTreeMap::new();
    for p in pairs {
        *counts.entry(p.as_slice()).or_default() += 1.0;
    }
    counts.into_iter().map(|(k, v)| (k.to_vec(), v)).collect()
}

/// How often each level shows among pairs known or almost sure to be links,
/// with a half count added to each level; `None` with fewer than `min` such
/// pairs carrying a value.
pub fn counted(pairs: &[Vec<Option<u8>>], k: usize, n: usize, min: usize) -> Option<Vec<f64>> {
    let mut c = vec![0.5; n];
    let mut seen = 0;
    for p in pairs {
        if let Some(l) = p[k] {
            c[l as usize] += 1.0;
            seen += 1;
        }
    }
    if seen < min {
        return None;
    }
    let t: f64 = c.iter().sum();
    Some(c.iter().map(|x| x / t).collect())
}

/// Fits `m` and the share of links among the candidates, with `u` from the
/// random pairs. A comparison whose `m` is given in `fixed` keeps it: EM left
/// free on every comparison tends to find "names partly alike" instead of
/// "the same firm", so `m` for the comparisons other than the name is counted
/// on the anchors (names the same on both sides, held by one firm each) and
/// EM learns only what the name's levels say.
///
/// `prior` pulls a free comparison's `m` toward a shape, with the weight of
/// that many pairs, so EM refines it but cannot run away with it.
///
/// `all_pairs` is how many pairs the two tables make. The share of links is a
/// share of all of them, as `u` is counted on all of them; the pairs never
/// made candidates are taken as unrelated.
///
/// `exhaustive` names, for a comparison, levels that only candidate pairs can
/// reach (names much alike share a rare word, and so are always candidates).
/// Their `u` is counted on the candidates judged unrelated, over all pairs:
/// random pairs almost never show such a level, so a sample cannot say how
/// rare it is. The other levels share what is left, as the sample has them.
pub fn fit(
    candidates: &[Vec<Option<u8>>],
    random: &[Vec<Option<u8>>],
    sizes: &[usize],
    fixed: &[Option<Vec<f64>>],
    prior: &[Option<(Vec<f64>, f64)>],
    all_pairs: f64,
    exhaustive: &[(usize, Vec<usize>)],
) -> Fit {
    // u: how often each level turns up among random pairs, with half a count
    // added so no level is impossible.
    let sampled: Vec<Vec<f64>> = sizes
        .iter()
        .enumerate()
        .map(|(k, &n)| {
            let mut c = vec![0.5; n];
            for p in random {
                if let Some(l) = p[k] {
                    c[l as usize] += 1.0;
                }
            }
            let t: f64 = c.iter().sum();
            c.iter().map(|x| x / t).collect()
        })
        .collect();
    let mut u = sampled.clone();
    // m starts leaning to agreement: the first level most likely, then less
    // for each level down.
    let mut m: Vec<Vec<f64>> = sizes
        .iter()
        .enumerate()
        .map(|(k, &n)| {
            if let Some(Some(f)) = fixed.get(k) {
                return f.clone();
            }
            let raw: Vec<f64> = (0..n).map(|l| 0.5f64.powi(l as i32 + 1)).collect();
            let t: f64 = raw.iter().sum();
            raw.iter().map(|x| x / t).collect()
        })
        .collect();
    let pats = patterns(candidates);
    let total: f64 = pats.iter().map(|(_, c)| c).sum();
    let all_pairs = all_pairs.max(total);
    let mut share = (total / all_pairs * 0.1).clamp(1e-12, 0.5);
    if total == 0.0 {
        return Fit { prior_bits: (share / (1.0 - share)).log2(), m, u, share };
    }
    for _ in 0..200 {
        // E: the chance each pattern is a link.
        let post: Vec<f64> = pats
            .iter()
            .map(|(p, _)| {
                let mut lm = share.ln();
                let mut lu = (1.0 - share).ln();
                for (k, l) in p.iter().enumerate() {
                    if let Some(l) = l {
                        lm += m[k][*l as usize].ln();
                        lu += u[k][*l as usize].ln();
                    }
                }
                1.0 / (1.0 + (lu - lm).exp())
            })
            .collect();
        // M: m and the share from those chances.
        let mut next: Vec<Vec<f64>> = sizes
            .iter()
            .enumerate()
            .map(|(k, &n)| match prior.get(k) {
                Some(Some((shape, weight))) => shape.iter().map(|x| 1e-4 + x * weight).collect(),
                _ => vec![1e-4; n],
            })
            .collect();
        let mut links = 0.0;
        for ((p, c), w) in pats.iter().zip(&post) {
            links += c * w;
            for (k, l) in p.iter().enumerate() {
                if let Some(l) = l {
                    next[k][*l as usize] += c * w;
                }
            }
        }
        for (k, row) in next.iter_mut().enumerate() {
            if let Some(Some(f)) = fixed.get(k) {
                row.clone_from(f);
                continue;
            }
            let t: f64 = row.iter().sum();
            row.iter_mut().for_each(|x| *x /= t);
        }
        for (k, levels) in exhaustive {
            let mut c = vec![0.0; sizes[*k]];
            for ((p, n), w) in pats.iter().zip(&post) {
                if let Some(l) = p[*k] {
                    c[l as usize] += n * (1.0 - w);
                }
            }
            let unrelated = (all_pairs - links).max(1.0);
            let mut taken = 0.0;
            for &l in levels {
                u[*k][l] = (c[l] + 0.5) / unrelated;
                taken += u[*k][l];
            }
            let rest: f64 = (0..sizes[*k]).filter(|l| !levels.contains(l)).map(|l| sampled[*k][l]).sum();
            for l in (0..sizes[*k]).filter(|l| !levels.contains(l)) {
                u[*k][l] = sampled[*k][l] / rest * (1.0 - taken).max(1e-9);
            }
        }
        let new_share = (links / all_pairs).clamp(1e-12, 1.0 - 1e-6);
        let change = next.iter().zip(&m).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold((new_share - share).abs(), f64::max);
        m = next;
        share = new_share;
        if change < 1e-7 {
            break;
        }
    }
    Fit { prior_bits: (share / (1.0 - share)).log2(), m, u, share }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn em_finds_the_links_without_labels() {
        // One comparison, two levels: links agree 90% of the time, others 10%.
        let mut cands = vec![];
        for i in 0..1000 {
            let link = i < 300;
            let agree = if link { i % 10 != 0 } else { i % 10 == 0 };
            cands.push(vec![Some(if agree { 0 } else { 1 }), Some(if link { (i % 5 != 0) as u8 ^ 1 } else { (i % 7 == 0) as u8 ^ 1 })]);
        }
        let random: Vec<Vec<Option<u8>>> = (0..1000).map(|i| vec![Some(if i % 10 == 0 { 0 } else { 1 }), Some(if i % 7 == 0 { 0 } else { 1 })]).collect();
        let f = fit(&cands, &random, &[2, 2], &[], &[], 1000.0, &[]);
        assert!((f.share - 0.3).abs() < 0.1, "{}", f.share);
        assert!(f.m[0][0] > 0.8);
        assert_eq!(random_pairs(10, 10, 5), random_pairs(10, 10, 5));
    }
}
