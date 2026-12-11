//! Names compared by their words, each word weighted by how rare it is in the
//! two tables, and the candidate pairs worth scoring found from those words.

use crate::name::{self, Name};
use rayon::prelude::*;
use std::collections::HashMap;

/// A name made ready: its parts, its words as ids, and its rarity weights.
pub struct Rec {
    pub name: Name,
    pub ids: Vec<u32>,
    pub weights: Vec<f64>,
    pub total: f64,
}

/// Every word in both tables, with how many names hold it on each side.
pub struct Lexicon {
    pub words: Vec<String>,
    index: HashMap<String, u32>,
    pub df_a: Vec<u32>,
    pub df_b: Vec<u32>,
    n: f64,
    /// Whether shuffled words count against a name (on unless turned off).
    pub word_order: bool,
}

impl Lexicon {
    fn id(&mut self, w: &str) -> u32 {
        if let Some(&i) = self.index.get(w) {
            return i;
        }
        let i = self.words.len() as u32;
        self.words.push(w.to_string());
        self.index.insert(w.to_string(), i);
        self.df_a.push(0);
        self.df_b.push(0);
        i
    }

    pub fn df(&self, id: u32) -> u32 {
        self.df_a[id as usize] + self.df_b[id as usize]
    }

    /// A word's weight: high for a word few names hold.
    pub fn weight(&self, id: u32) -> f64 {
        (1.0 + self.n / self.df(id).max(1) as f64).ln()
    }
}

/// Reads both sides' names, counts their words and weighs them.
pub fn prepare(a: &[String], b: &[String]) -> (Lexicon, Vec<Rec>, Vec<Rec>) {
    let na: Vec<Name> = a.par_iter().map(|s| name::read(s)).collect();
    let nb: Vec<Name> = b.par_iter().map(|s| name::read(s)).collect();
    let mut lex = Lexicon { words: Vec::new(), index: HashMap::new(), df_a: Vec::new(), df_b: Vec::new(), n: (a.len() + b.len()) as f64, word_order: true };
    let ids = |names: &[Name], side_a: bool, lex: &mut Lexicon| -> Vec<Vec<u32>> {
        names
            .iter()
            .map(|n| {
                let mut v: Vec<u32> = n.words.iter().map(|w| lex.id(name::stem(w))).collect();
                let mut seen = v.clone();
                seen.sort_unstable();
                seen.dedup();
                for &i in &seen {
                    if side_a {
                        lex.df_a[i as usize] += 1;
                    } else {
                        lex.df_b[i as usize] += 1;
                    }
                }
                v.shrink_to_fit();
                v
            })
            .collect()
    };
    let ia = ids(&na, true, &mut lex);
    let ib = ids(&nb, false, &mut lex);
    let recs = |names: Vec<Name>, ids: Vec<Vec<u32>>, lex: &Lexicon| -> Vec<Rec> {
        names
            .into_iter()
            .zip(ids)
            .map(|(name, ids)| {
                let weights: Vec<f64> = ids.iter().map(|&i| lex.weight(i)).collect();
                let total = weights.iter().sum();
                Rec { name, ids, weights, total }
            })
            .collect()
    };
    let ra = recs(na, ia, &lex);
    let rb = recs(nb, ib, &lex);
    (lex, ra, rb)
}

/// How alike two words are: the same, a small typo, one the start of the
/// other, or not alike.
fn word_sim(lex: &Lexicon, x: u32, y: u32) -> f64 {
    if x == y {
        return 1.0;
    }
    let (p, q) = (&lex.words[x as usize], &lex.words[y as usize]);
    let (short, long) = if p.len() <= q.len() { (p, q) } else { (q, p) };
    if short.len() >= 4 {
        let jw = strsim::jaro_winkler(p, q);
        if jw >= 0.94 {
            return 0.9;
        }
        if jw >= 0.9 && long.len() - short.len() <= 1 {
            return 0.75;
        }
    }
    if short.len() >= 3 && long.starts_with(short.as_str()) {
        return 0.7;
    }
    0.0
}

/// How alike two names' words are, from 0 to 1: each word's best partner on
/// the other side, weighted by rarity, so a rare word matched counts for much
/// and a rare word left unmatched counts against.
pub fn similarity(lex: &Lexicon, a: &Rec, b: &Rec) -> f64 {
    if a.ids.is_empty() || b.ids.is_empty() {
        return 0.0;
    }
    if a.name.joined == b.name.joined {
        return 1.0;
    }
    let side = |x: &Rec, y: &Rec| -> f64 {
        let mut sum = 0.0;
        for (k, &w) in x.ids.iter().enumerate() {
            let mut best = 0.0f64;
            for &v in &y.ids {
                best = best.max(word_sim(lex, w, v));
                if best >= 1.0 {
                    break;
                }
            }
            if best < 1.0 {
                // Run together on one side, apart on the other: "Walmart" and "Wal Mart".
                let word = &lex.words[w as usize];
                for pair in y.ids.windows(2) {
                    let joined = format!("{}{}", lex.words[pair[0] as usize], lex.words[pair[1] as usize]);
                    if &joined == word {
                        best = 1.0;
                        break;
                    }
                }
                if best < 1.0 {
                    for (j, pair) in x.ids.windows(2).enumerate() {
                        if j == k || j + 1 == k {
                            let joined = format!("{}{}", lex.words[pair[0] as usize], lex.words[pair[1] as usize]);
                            if y.ids.iter().any(|&v| lex.words[v as usize] == joined) {
                                best = 1.0;
                                break;
                            }
                        }
                    }
                }
            }
            sum += x.weights[k] * best;
        }
        sum
    };
    let s = ((side(a, b) + side(b, a)) / (a.total + b.total)).clamp(0.0, 1.0);
    if lex.word_order {
        s * order(a, b)
    } else {
        s
    }
}

/// Whether the words both names share come in the same order: 1 when they
/// do, less when they are shuffled, so "National City" is not "City National".
fn order(a: &Rec, b: &Rec) -> f64 {
    let shared: Vec<u32> = a.ids.iter().copied().filter(|w| b.ids.contains(w)).collect();
    if shared.len() < 2 {
        return 1.0;
    }
    // The longest run of shared words in the same order on both sides.
    let other: Vec<u32> = b.ids.iter().copied().filter(|w| a.ids.contains(w)).collect();
    let mut prev = vec![0usize; other.len() + 1];
    for &x in &shared {
        let mut cur = vec![0usize; other.len() + 1];
        for (j, &y) in other.iter().enumerate() {
            cur[j + 1] = if x == y { prev[j] + 1 } else { prev[j + 1].max(cur[j]) };
        }
        prev = cur;
    }
    let lcs = prev[other.len()] as f64;
    let n = shared.len().min(other.len()) as f64;
    0.7 + 0.3 * (lcs / n).min(1.0)
}

/// Whether one name is the other's initials: "IBM" and "International
/// Business Machines".
pub fn acronym(a: &Rec, b: &Rec) -> bool {
    let one = |x: &Rec, y: &Rec| x.name.words.len() == 1 && (2..=6).contains(&x.name.words[0].len()) && y.name.words.len() >= 2 && x.name.words[0] == y.name.initials;
    one(a, b) || one(b, a)
}

/// The keys a name is found by.
fn keys(lex: &Lexicon, r: &Rec, cap: u32, for_b: bool) -> Vec<String> {
    let mut keys = Vec::new();
    if r.ids.is_empty() {
        return keys;
    }
    keys.push(format!("j:{}", r.name.joined));
    // The rarest few words, each a key when it is not too common.
    let mut by_rarity: Vec<u32> = r.ids.clone();
    by_rarity.sort_unstable();
    by_rarity.dedup();
    by_rarity.sort_by_key(|&i| (lex.df(i), i));
    let rare: Vec<u32> = by_rarity.iter().take(3).copied().collect();
    let mut common = true;
    for &w in &rare {
        if lex.df(w) <= cap {
            keys.push(format!("w:{w}"));
            common = false;
        }
    }
    // Only common words: the two rarest together.
    if common && rare.len() >= 2 {
        keys.push(format!("p:{}:{}", rare[0].min(rare[1]), rare[0].max(rare[1])));
    }
    // The first letters of the rarest words, for typos the words miss.
    for &w in rare.iter().take(2) {
        let word = &lex.words[w as usize];
        if word.len() >= 5 {
            keys.push(format!("s:{}", &word[..4]));
        }
    }
    // Initials one way, the single word the other.
    if for_b {
        if r.name.initials.len() >= 2 && r.name.words.len() >= 2 {
            keys.push(format!("i:{}", r.name.initials));
        }
    } else if r.name.words.len() == 1 && (2..=6).contains(&r.name.words[0].len()) {
        keys.push(format!("i:{}", r.name.words[0]));
    }
    keys
}

/// For each record of A, the records of B worth scoring, at most `per` of them,
/// the most alike first.
pub fn candidates(lex: &Lexicon, a: &[Rec], b: &[Rec], per: usize, extra: &(dyn Fn(usize) -> Vec<u32> + Sync)) -> Vec<Vec<u32>> {
    let n = (a.len() + b.len()) as u32;
    let cap = (n / 200).max(50);
    let mut index: HashMap<String, Vec<u32>> = HashMap::new();
    for (j, r) in b.iter().enumerate() {
        for k in keys(lex, r, cap, true) {
            index.entry(k).or_default().push(j as u32);
        }
    }
    // A bucket too big to be a hint is dropped; the other keys still find.
    let limit = (cap as usize * 4).max(1000);
    index.retain(|_, v| v.len() <= limit);
    a.par_iter()
        .enumerate()
        .map(|(i, r)| {
            let mut found: Vec<u32> = Vec::new();
            for k in keys(lex, r, cap, false) {
                if let Some(v) = index.get(&k) {
                    found.extend_from_slice(v);
                }
            }
            if r.name.words.len() >= 2 {
                if let Some(v) = index.get(&format!("i:{}", r.name.initials)) {
                    found.extend_from_slice(v);
                }
            }
            let forced = extra(i);
            found.extend_from_slice(&forced);
            found.sort_unstable();
            found.dedup();
            let mut scored: Vec<(f64, u32)> = found
                .into_iter()
                .map(|j| {
                    let mut s = similarity(lex, r, &b[j as usize]);
                    if acronym(r, &b[j as usize]) {
                        s = s.max(0.5);
                    }
                    (s, j)
                })
                .filter(|(_, j)| !forced.contains(j))
                .collect();
            scored.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
            scored.truncate(per);
            // Pairs given from elsewhere are kept on top of the closest by name.
            let mut out: Vec<u32> = scored.into_iter().map(|(_, j)| j).collect();
            out.extend(forced);
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_rare_word_left_unmatched_counts_against() {
        let a = names(&["Pacific Gas & Electric Co", "Acme Widgets"]);
        let b = names(&["PACIFIC GAS TRANSMISSION CO", "Pacific Gas and Electric Company", "Pacific Lumber", "Gas Natural", "Electric Boat", "Acme Widget Corp"]);
        let (lex, ra, rb) = prepare(&a, &b);
        let right = similarity(&lex, &ra[0], &rb[1]);
        let wrong = similarity(&lex, &ra[0], &rb[0]);
        assert_eq!(right, 1.0);
        assert!(wrong < 0.75, "{wrong}");
        assert!(similarity(&lex, &ra[1], &rb[5]) >= 0.9);
    }

    #[test]
    fn words_in_another_order_are_another_name() {
        let a = names(&["National City Corp", "Acme Widgets"]);
        let b = names(&["City National Corp", "National City Bancorp", "Acme Widgets Inc", "Gadgets"]);
        let (lex, ra, rb) = prepare(&a, &b);
        assert!(similarity(&lex, &ra[0], &rb[0]) < 0.9);
        assert_eq!(similarity(&lex, &ra[1], &rb[2]), 1.0);
    }

    #[test]
    fn candidates_are_found_by_rare_words_initials_and_typos() {
        let a = names(&["IBM", "Wal Mart Stores", "Microsfot Corp"]);
        let b = names(&["International Business Machines Corp", "Walmart Stores Inc", "Microsoft Corporation", "Apple Inc"]);
        let (lex, ra, rb) = prepare(&a, &b);
        let c = candidates(&lex, &ra, &rb, 10, &|_| Vec::new());
        assert_eq!(c[0].first(), Some(&0));
        assert_eq!(c[1].first(), Some(&1));
        assert_eq!(c[2].first(), Some(&2));
        assert!(acronym(&ra[0], &rb[0]));
    }
}
