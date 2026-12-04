//! Counts that add up: what a batch of rows gives the check of every row, kept so
//! that two batches' counts make the count of both.

use std::collections::HashMap;

use indexmap::IndexMap;

use super::EXAMPLES;
use crate::checks::at_edge;

/// How often each value occurs, with the first rows holding it; given up past `most` values.
#[derive(Clone)]
pub(super) struct Tally<K: std::hash::Hash + Eq + Clone> {
    pub(super) counts: IndexMap<K, (usize, Vec<usize>)>,
    pub(super) full: bool,
    pub(super) most: usize,
    pub(super) examples: usize,
}

impl<K: std::hash::Hash + Eq + Clone> Tally<K> {
    pub(super) fn new(most: usize, examples: usize) -> Self {
        Tally { counts: IndexMap::new(), full: false, most, examples }
    }

    pub(super) fn add(&mut self, k: K, row: usize) {
        if self.full {
            return;
        }
        if !self.counts.contains_key(&k) && self.counts.len() >= self.most {
            self.full = true;
            self.counts.clear();
            return;
        }
        let e = self.counts.entry(k).or_insert((0, Vec::new()));
        e.0 += 1;
        if e.1.len() < self.examples {
            e.1.push(row);
        }
    }

    /// Another tally of later rows, added on.
    pub(super) fn merge(&mut self, other: Tally<K>) {
        if self.full {
            return;
        }
        if other.full {
            self.full = true;
            self.counts.clear();
            return;
        }
        for (k, (n, rows)) in other.counts {
            if !self.counts.contains_key(&k) && self.counts.len() >= self.most {
                self.full = true;
                self.counts.clear();
                return;
            }
            let e = self.counts.entry(k).or_insert((0, Vec::new()));
            e.0 += n;
            let room = self.examples.saturating_sub(e.1.len());
            e.1.extend(rows.into_iter().take(room));
        }
    }

    /// The first rows holding any value `keep` keeps.
    pub(super) fn rows_of(&self, keep: impl Fn(&K) -> bool) -> Vec<usize> {
        let mut out: Vec<usize> = self.counts.iter().filter(|(k, _)| keep(k)).flat_map(|(_, (_, r))| r.iter().copied()).collect();
        out.sort();
        out.truncate(EXAMPLES);
        out
    }
}

/// A column's lowest or highest value, with how many rows hold it (within a bound's tolerance).
#[derive(Clone, Copy, Default)]
pub(super) struct End {
    pub(super) value: f64,
    pub(super) count: usize,
}

#[derive(Clone)]
pub(super) struct EndRows {
    pub(super) end: End,
    pub(super) rows: Vec<usize>,
}

pub(super) fn at_end(e: Option<EndRows>, x: f64, row: usize, low: bool) -> EndRows {
    match e {
        None => EndRows { end: End { value: x, count: 1 }, rows: vec![row] },
        Some(mut e) => {
            if if low { x < e.end.value } else { x > e.end.value } {
                // A new end, unless the old one is the same bound stored a little apart.
                if at_edge(x, e.end.value) {
                    e.end = End { value: x, count: e.end.count + 1 };
                    if e.rows.len() < EXAMPLES {
                        e.rows.push(row);
                    }
                    return e;
                }
                return EndRows { end: End { value: x, count: 1 }, rows: vec![row] };
            }
            if at_edge(x, e.end.value) {
                e.end.count += 1;
                if e.rows.len() < EXAMPLES {
                    e.rows.push(row);
                }
            }
            e
        }
    }
}

/// Two ends of the same side, the second from later rows.
pub(super) fn merge_end(a: Option<EndRows>, b: Option<EndRows>, low: bool) -> Option<EndRows> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(a), Some(b)) => {
            let better = |x: f64, y: f64| if low { x < y } else { x > y };
            if at_edge(a.end.value, b.end.value) || at_edge(b.end.value, a.end.value) {
                let value = if better(b.end.value, a.end.value) { b.end.value } else { a.end.value };
                let mut rows = a.rows;
                rows.extend(b.rows);
                rows.truncate(EXAMPLES);
                Some(EndRows { end: End { value, count: a.end.count + b.end.count }, rows })
            } else if better(b.end.value, a.end.value) {
                Some(b)
            } else {
                Some(a)
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct Numbers {
    pub(super) finite: usize,
    /// Of the finite values: what an issue's values move the mean and spread by.
    pub(super) sum: f64,
    pub(super) squares: f64,
    pub(super) missing: usize,
    pub(super) min: f64,
    pub(super) max: f64,
}

impl Default for Numbers {
    fn default() -> Self {
        Numbers { finite: 0, sum: 0.0, squares: 0.0, missing: 0, min: f64::INFINITY, max: f64::NEG_INFINITY }
    }
}


/// Text values in the order first seen in the file, each with its code.
#[derive(Default)]
pub struct Dictionary {
    pub(super) index: HashMap<Box<str>, u32>,
    pub labels: Vec<String>,
}

impl Dictionary {
    pub fn code(&mut self, s: &str) -> u32 {
        if let Some(&c) = self.index.get(s) {
            return c;
        }
        let c = self.labels.len() as u32;
        self.index.insert(s.into(), c);
        self.labels.push(s.to_string());
        c
    }
}

/// Text counted by code: how many rows hold each, with the first rows of the
/// first `KEPT` values (all a check of a column of categories needs).
#[derive(Clone, Default)]
pub(super) struct CodeTally {
    pub(super) counts: Vec<u64>,
    pub(super) rows: Vec<Vec<usize>>,
}

/// Values whose rows are kept as examples; past this many, a column is no longer one of categories.
pub(super) const KEPT: usize = 20_000;
pub(super) const TEXT_EXAMPLES: usize = 5;

impl CodeTally {
    pub(super) fn add(&mut self, code: u32, row: usize) {
        let c = code as usize;
        if c >= self.counts.len() {
            self.counts.resize(c + 1, 0);
        }
        self.counts[c] += 1;
        if c < KEPT {
            if c >= self.rows.len() {
                self.rows.resize(c + 1, Vec::new());
            }
            if self.rows[c].len() < TEXT_EXAMPLES {
                self.rows[c].push(row);
            }
        }
    }

    pub(super) fn merge(&mut self, o: CodeTally) {
        if o.counts.len() > self.counts.len() {
            self.counts.resize(o.counts.len(), 0);
        }
        for (a, b) in self.counts.iter_mut().zip(o.counts) {
            *a += b;
        }
        if o.rows.len() > self.rows.len() {
            self.rows.resize(o.rows.len(), Vec::new());
        }
        for (a, b) in self.rows.iter_mut().zip(o.rows) {
            let room = TEXT_EXAMPLES.saturating_sub(a.len());
            a.extend(b.into_iter().take(room));
        }
    }

    pub(super) fn rows_of(&self, keep: impl Fn(usize) -> bool) -> Vec<usize> {
        let mut out: Vec<usize> = self.rows.iter().enumerate().filter(|(c, _)| keep(*c)).flat_map(|(_, r)| r.iter().copied()).collect();
        out.sort();
        out.truncate(EXAMPLES);
        out
    }
}

pub(super) fn merge_tallies<K: std::hash::Hash + Eq + Clone>(into: &mut IndexMap<String, Tally<K>>, from: IndexMap<String, Tally<K>>) {
    for (k, t) in from {
        match into.get_mut(&k) {
            Some(s) => s.merge(t),
            None => {
                into.insert(k, t);
            }
        }
    }
}
