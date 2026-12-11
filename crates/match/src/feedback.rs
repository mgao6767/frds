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
    fn doubt_picks_near_even_or_close_runner_up() {
        let mut l = vec![link(0, 0, &[0], 10.0), link(1, 1, &[0], 0.2), link(2, 2, &[0], 9.0)];
        l[2].margin = Some(0.1);
        assert_eq!(doubtful(&l, &[], &[], 2), vec![(2, 2), (1, 1)]);
        assert_eq!(doubtful(&l, &[(2, 2)], &[], 2), vec![(1, 1), (0, 0)]);
    }
}
