//! The user's answers: which pairs to ask about, and what the answers do.
//!
//! An answer is kept as it is: a pair confirmed is a link, a pair rejected
//! is none, and the record's next candidate comes up.
//!
//! Answers do not reweigh the comparisons. Tried as a logistic fit of the
//! answers on each comparison's weight, held near EM's: the doubtful pairs
//! are mostly names alike that are not the same firm, so the fit learned to
//! trust names less; ranking gained a little (Abt-Buy best F1 +1.6) and the
//! probabilities lost their meaning (its F1 at 0.5 fell 5 points). Kept as
//! answers alone, every bench gains and none falls.

use crate::Link;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Applies the answers to every scored pair.
pub fn apply(all: &mut Vec<Link>, confirmed: &[(usize, usize)], rejected: &[(usize, usize)]) {
    if confirmed.is_empty() && rejected.is_empty() {
        return;
    }
    let mut answer: HashMap<(usize, usize), bool> = HashMap::new();
    for &p in confirmed {
        answer.insert(p, true);
    }
    for &p in rejected {
        answer.insert(p, false);
    }
    all.retain(|l| answer.get(&(l.a, l.b)) != Some(&false));
    for l in all.iter_mut() {
        if answer.get(&(l.a, l.b)) == Some(&true) {
            l.bits = 64.0;
            l.probability = 1.0;
        }
    }
}

/// A record shown with its shortlist: which candidate the user picked, or
/// none, and the comparison that decided it (one of the task's own, by its
/// label), if they said.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub a: usize,
    pub shown: Vec<usize>,
    pub picked: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// The records to ask about next, `k` of them: half drawn at random (true:
/// a fair sample, to learn from) and the rest the links most in doubt.
/// `round` counts the batches asked so far, from 1, and fixes the draw.
pub fn batch(links: &[Link], recipe: &crate::Recipe, k: usize, round: u64) -> Vec<(usize, bool)> {
    let mut out: Vec<(usize, bool)> = random(links, &recipe.confirmed, &recipe.rejected, k / 2, round).into_iter().map(|p| (p.0, true)).collect();
    for p in doubtful(links, &recipe.confirmed, &recipe.rejected, k) {
        if out.len() >= k {
            break;
        }
        if !out.iter().any(|q| q.0 == p.0) {
            out.push((p.0, false));
        }
    }
    out
}

/// Keeps an answer about record `a` of A, shown the candidates `shown` (rows
/// of B): `picked` is the right one, or none of them; `reason`, if given, is
/// the label of the comparison that decided; `drawn` says the record was
/// drawn at random. The pick is a confirmed pair, the others rejected ones.
pub fn answer(recipe: &mut crate::Recipe, a: usize, shown: &[usize], picked: Option<usize>, reason: Option<String>, drawn: bool) {
    for &b in shown {
        if Some(b) == picked {
            recipe.confirmed.push((a, b));
        } else {
            recipe.rejected.push((a, b));
        }
    }
    if let (Some(p), true) = (picked, drawn) {
        recipe.sampled.push((a, p));
    }
    recipe.choices.push(Choice { a, shown: shown.to_vec(), picked, reason });
}

/// Each record's best `k` candidates, best first.
pub fn shortlist(all: &[Link], k: usize) -> Vec<Link> {
    let mut v: Vec<&Link> = all.iter().collect();
    v.sort_by(|x, y| x.a.cmp(&y.a).then(y.bits.total_cmp(&x.bits)).then(x.b.cmp(&y.b)));
    let mut out = Vec::new();
    let mut last = usize::MAX;
    let mut n = 0;
    for l in v {
        if l.a != last {
            last = l.a;
            n = 0;
        }
        if n < k {
            out.push(l.clone());
            n += 1;
        }
    }
    out
}

/// Choices weigh like this many answers against keeping EM's weights.
const HOLD_CHOICES: f64 = 10.0;

/// One weight per comparison (1 where the choices say nothing): a
/// conditional logit of each pick among the record's own shortlist, held
/// near 1, each weight kept within half and twice. Comparing a record's
/// candidates with each other, it is fair however the records were picked
/// for asking. A reason names the comparison that decided: the pick counts
/// once more on that comparison alone.
pub fn weigh(choices: &[Choice], labels: &[&str], parts: &dyn Fn(usize, usize) -> Option<Vec<f64>>) -> Vec<f64> {
    let k = labels.len();
    let mut sets: Vec<(Vec<Vec<f64>>, usize)> = Vec::new();
    for c in choices {
        let Some(p) = c.picked else { continue };
        let xs: Vec<(usize, Vec<f64>)> = c.shown.iter().filter_map(|&b| parts(c.a, b).map(|x| (b, x))).collect();
        let Some(at) = xs.iter().position(|x| x.0 == p) else { continue };
        if xs.len() < 2 {
            continue;
        }
        let xs: Vec<Vec<f64>> = xs.into_iter().map(|x| x.1).collect();
        if let Some(r) = c.reason.as_deref().and_then(|r| labels.iter().position(|l| *l == r)) {
            let only: Vec<Vec<f64>> = xs.iter().map(|x| x.iter().enumerate().map(|(j, v)| if j == r { *v } else { 0.0 }).collect()).collect();
            sets.push((only, at));
        }
        sets.push((xs, at));
    }
    let mut w = vec![1.0; k];
    if sets.len() < 5 {
        return w;
    }
    let ln2 = std::f64::consts::LN_2;
    let spread: Vec<f64> = (0..k).map(|j| sets.iter().flat_map(|s| s.0.iter().map(move |x| x[j] * x[j])).sum::<f64>() / sets.iter().map(|s| s.0.len()).sum::<usize>() as f64).collect();
    for _ in 0..50 {
        let mut g = vec![0.0; k];
        let mut h = vec![vec![0.0; k]; k];
        for (xs, at) in &sets {
            let z: Vec<f64> = xs.iter().map(|x| x.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() * ln2).collect();
            let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = z.iter().map(|v| (v - top).exp()).collect();
            let t: f64 = e.iter().sum();
            let p: Vec<f64> = e.iter().map(|v| v / t).collect();
            let mean: Vec<f64> = (0..k).map(|j| xs.iter().zip(&p).map(|(x, q)| x[j] * q).sum::<f64>()).collect();
            for i in 0..k {
                g[i] += (xs[*at][i] - mean[i]) * ln2;
                for j in 0..k {
                    let cov = xs.iter().zip(&p).map(|(x, q)| q * (x[i] - mean[i]) * (x[j] - mean[j])).sum::<f64>();
                    h[i][j] += cov * ln2 * ln2;
                }
            }
        }
        for i in 0..k {
            let lam = HOLD_CHOICES * spread[i].max(1e-6) * ln2 * ln2 * 0.25;
            g[i] -= lam * (w[i] - 1.0);
            h[i][i] += lam;
        }
        let step = solve(h, g);
        let mut moved = 0.0;
        for i in 0..k {
            let before = w[i];
            w[i] = (w[i] + step[i]).clamp(0.5, 2.0);
            moved += (w[i] - before).abs();
        }
        if moved < 1e-6 {
            break;
        }
    }
    w
}

/// Solves `h x = g` by Gaussian elimination (h is small and positive definite).
fn solve(mut h: Vec<Vec<f64>>, mut g: Vec<f64>) -> Vec<f64> {
    let n = g.len();
    for c in 0..n {
        let p = (c..n).max_by(|&x, &y| h[x][c].abs().total_cmp(&h[y][c].abs())).unwrap_or(c);
        h.swap(c, p);
        g.swap(c, p);
        if h[c][c].abs() < 1e-12 {
            continue;
        }
        for r in c + 1..n {
            let f = h[r][c] / h[c][c];
            for j in c..n {
                h[r][j] -= f * h[c][j];
            }
            g[r] -= f * g[c];
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|j| h[c][j] * x[j]).sum();
        x[c] = if h[c][c].abs() < 1e-12 { 0.0 } else { (g[c] - s) / h[c][c] };
    }
    x
}

/// Word swaps the confirmed pairs teach: two names that differ by one word
/// each, both of letters, one the other shortened (its letters in order, its
/// first letter first, at least two letters fewer). A swap counts only when
/// two pairs show it: one pair alone, applied to every record, cost points.
pub fn swaps(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    let words = |s: &str| -> Vec<String> { s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect() };
    let mut count: HashMap<(String, String), usize> = HashMap::new();
    for (x, y) in pairs {
        let (wx, wy) = (words(x), words(y));
        let only_x: Vec<&String> = wx.iter().filter(|w| !wy.contains(w)).collect();
        let only_y: Vec<&String> = wy.iter().filter(|w| !wx.contains(w)).collect();
        if only_x.len() == 1 && only_y.len() == 1 && only_x[0].chars().all(char::is_alphabetic) && only_y[0].chars().all(char::is_alphabetic) {
            let (s, l) = if only_x[0].len() <= only_y[0].len() { (only_x[0], only_y[0]) } else { (only_y[0], only_x[0]) };
            if s != l {
                *count.entry((s.clone(), l.clone())).or_default() += 1;
            }
        }
    }
    let shortened = |s: &str, l: &str| -> bool {
        let mut it = l.chars();
        s.chars().next() == l.chars().next() && s.len() + 2 <= l.len() && s.chars().all(|c| it.any(|d| d == c))
    };
    let mut out: Vec<(String, String)> = count.into_iter().filter(|((s, l), n)| *n >= 2 && shortened(s, l)).map(|(k, _)| k).collect();
    out.sort();
    out
}

/// Answers on pairs drawn at random weigh like this many pairs of EM's.
const LEAN: f64 = 20.0;

/// Leans each comparison's `m` toward the levels of links confirmed among
/// pairs drawn at random: (counts + LEAN × m) / (n + LEAN).
pub fn lean(m: &mut [Vec<f64>], confirmed: &[&Vec<Option<u8>>]) {
    if confirmed.len() < 5 {
        return;
    }
    for (k, mk) in m.iter_mut().enumerate() {
        let mut c = vec![0.0; mk.len()];
        for p in confirmed {
            if let Some(l) = p[k] {
                c[l as usize] += 1.0;
            }
        }
        let n: f64 = c.iter().sum();
        if n == 0.0 {
            continue;
        }
        for (x, ci) in mk.iter_mut().zip(&c) {
            // A level no answer showed keeps a little of EM's mass.
            *x = (ci + LEAN * *x) / (n + LEAN);
        }
    }
}

/// `k` links drawn at random (fixed by `seed`) from records not yet asked
/// about: a fair sample of the links, to learn from.
pub fn random(links: &[Link], confirmed: &[(usize, usize)], rejected: &[(usize, usize)], k: usize, seed: u64) -> Vec<(usize, usize)> {
    let asked: HashSet<usize> = confirmed.iter().chain(rejected).map(|p| p.0).collect();
    let mut v: Vec<(u64, usize, usize)> = links
        .iter()
        .filter(|l| !asked.contains(&l.a))
        .map(|l| {
            let mut h = (l.a as u64 ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 31;
            (h.wrapping_mul(0xBF58_476D_1CE4_E5B9), l.a, l.b)
        })
        .collect();
    v.sort_unstable();
    let mut seen = HashSet::new();
    v.into_iter().filter(|x| seen.insert(x.1)).take(k).map(|x| (x.1, x.2)).collect()
}

/// The `k` links most in doubt, not yet answered: a probability near even,
/// or a runner-up close behind, whichever is closer. Records already
/// confirmed are settled.
pub fn doubtful(links: &[Link], confirmed: &[(usize, usize)], rejected: &[(usize, usize)], k: usize) -> Vec<(usize, usize)> {
    let asked: HashSet<(usize, usize)> = confirmed.iter().chain(rejected).copied().collect();
    let settled: HashSet<usize> = confirmed.iter().map(|p| p.0).collect();
    let mut v: Vec<(f64, usize, usize)> = links
        .iter()
        .filter(|l| !asked.contains(&(l.a, l.b)) && !settled.contains(&l.a))
        .map(|l| (l.bits.abs().min(l.margin.unwrap_or(f64::INFINITY)), l.a, l.b))
        .collect();
    v.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    let mut seen = HashSet::new();
    v.into_iter().filter(|x| seen.insert(x.1)).take(k).map(|x| (x.1, x.2)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(a: usize, b: usize, levels: &[u8], bits: f64) -> Link {
        Link { a, b, bits, probability: 0.5, margin: Some(1.0), similarity: 0.0, levels: levels.iter().map(|&l| Some(l)).collect() }
    }

    #[test]
    fn answers_are_kept() {
        let mut all = vec![link(0, 0, &[0], 5.0), link(0, 1, &[0], 4.0), link(1, 2, &[1], -3.0)];
        apply(&mut all, &[(1, 2)], &[(0, 0)]);
        assert!(all.iter().all(|l| (l.a, l.b) != (0, 0)));
        assert_eq!(all.iter().find(|l| l.a == 1).unwrap().probability, 1.0);
        assert_eq!(all.iter().find(|l| l.a == 0).unwrap().b, 1);
    }

    #[test]
    fn choices_weigh_the_comparison_that_decides() {
        // Comparison 0 favours the wrong candidate a little, comparison 1
        // the right one more: the picks say comparison 1 matters more.
        let parts = |_a: usize, b: usize| -> Option<Vec<f64>> { Some(if b == 0 { vec![1.0, 2.0] } else { vec![2.0, -2.0] }) };
        let choices: Vec<Choice> = (0..20).map(|a| Choice { a, shown: vec![0, 1], picked: Some(0), reason: Some("x1".into()) }).collect();
        let w = weigh(&choices, &["x0", "x1"], &parts);
        assert!(w[1] > 1.0 && w[0] <= 1.0, "{w:?}");
        assert_eq!(weigh(&choices[..2], &["x0", "x1"], &parts), vec![1.0, 1.0]);
    }

    #[test]
    fn swaps_are_learned_from_confirmed_names() {
        let s = swaps(&[("Acme Intl Corp", "ACME International Corp"), ("Zeta Intl", "Zeta International"), ("Beta Mfg", "Beta Manufacturing"), ("Gamma Fund II", "Gamma Fund III"), ("Omega Fund II", "Omega Fund III"), ("Delta Steel", "Delta Iron"), ("Eta Steel", "Eta Iron")]);
        assert_eq!(s, vec![("intl".to_string(), "international".to_string())]);
    }

    #[test]
    fn doubt_picks_near_even_or_close_runner_up() {
        let mut l = vec![link(0, 0, &[0], 10.0), link(1, 1, &[0], 0.2), link(2, 2, &[0], 9.0)];
        l[2].margin = Some(0.1);
        assert_eq!(doubtful(&l, &[], &[], 2), vec![(2, 2), (1, 1)]);
        assert_eq!(doubtful(&l, &[(2, 2)], &[], 2), vec![(1, 1), (0, 0)]);
    }
}
