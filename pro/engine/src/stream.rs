//! Checking every row of a file too large to hold at once, in one pass, on
//! all processors.
//!
//! What each check counts as unusual is settled first, on rows read from
//! across the file (the sample a quick check uses): each column's middle,
//! spread and cut-offs, which values would be codes for missing, which columns
//! are continuous, and whether each entity's rows lie together. Every batch
//! of rows is then judged by that one standard, so counts neither grow with
//! the number of batches nor change with their size. Checks that only count
//! (codes for missing, values at a bound, answers off their scale, spellings,
//! placeholder dates, constant and empty columns) count exactly.
//!
//! Where an entity's rows lie together, batches are cut where the entity
//! changes, so values are compared with their own entity's, spikes found in
//! its series, and keys and rows repeated within it, as if the file were held
//! whole. An entity too large to hold at once is judged in parts, and the
//! result says how many were. Where rows of an entity are scattered, the
//! whole file gets the checks against each column, and the checks within an
//! entity come from the sample. Rows that don't fit across columns, values
//! out of line with a related column, copies of columns and patterns over
//! time come from the sample either way, and say so.

use std::collections::{HashMap, HashSet};

use indexmap::IndexMap;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

use serde_json::{json, Value};

use crate::analyse::{analyse_values, key_text, Analysis, ByColumn, ByGroup, Level, Options, Repeats, ValueFinding};
use crate::cells::{ColumnCalib, Input};
use crate::checks::{at_edge, bounds_together, number_text, off_scale_from, placeholder_issue, placeholder_of, q, text_checks_from, Issue};
use crate::examine::{examine_values, finish, key_of, Examined, Settings, Sums, Told};
use crate::plan::{is_sentinel, Column, Data, Plan, Role, Values, MISSING, SENTINELS};
use crate::rules::Active;
use crate::stats::{is_integer, num_key, quantile, sorted_finite, to_precision};

struct CodeInfo {
    low: f64,
    high: f64,
    /// Values that would be codes for missing in this column, wherever they turn up.
    candidates: Vec<f64>,
}

/// What every batch is judged by, settled on the sample.
pub struct Calibration {
    cells: HashMap<String, ColumnCalib>,
    codes: HashMap<String, CodeInfo>,
    /// Measurements whose values seldom repeat: a value recurring at an end is a bound.
    continuous: HashSet<String>,
    /// Whether each entity's rows lie together in the file.
    pub contiguous: bool,
    /// Orders between columns the sample found in nearly every row (lower, upper): counted over every row.
    pub orders: Vec<(String, String)>,
}

impl Calibration {
    /// With every order the sample's check found, kept and broken, to count over every row.
    pub fn with_orders(mut self, sample: &Examined) -> Calibration {
        self.orders = sample.candidates.clone();
        self
    }
}

/// Rows kept for each order broken, to tell orders broken in the same rows together.
const ORDER_ROWS: usize = 10_000;

/// Issues the whole file cannot give in one pass: taken from the sample, and marked so.
const FROM_SAMPLE: [&str; 11] = ["mixed-frequencies", "identical", "missing-stretch", "thin-periods", "crowded-periods", "gaps", "level-shift", "order", "carried-forward", "not-constant", "total"];

/// Most rows kept as examples of one value.
const EXAMPLES: usize = 50;

/// Settle what each check counts as unusual, from the rows already read: starting, when given, from the
/// columns' calibration a check of these rows with these settings already settled (`Examined::calib`).
pub fn calibrate_from(d: &Data, plan: &Plan, s: &Settings, settled: Option<Vec<(String, ColumnCalib)>>) -> Calibration {
    let role: HashMap<&str, Role> = plan.roles.iter().map(|r| (r.name.as_str(), r.role)).collect();
    let used = |name: &str| !s.exclude.iter().any(|x| x == name);
    let settled = settled.filter(|c| !c.is_empty()).unwrap_or_else(|| examine_values(d, plan, &Settings { options: Options { pairs: false, ..s.options.clone() }, ..s.clone() }).internal.calib);
    let cells: HashMap<String, ColumnCalib> = settled.into_iter().collect();

    let mut codes = HashMap::new();
    let mut continuous = HashSet::new();
    for c in &d.columns {
        let Some(v) = c.numbers() else { continue };
        if !used(&c.name) {
            continue;
        }
        let r = role.get(c.name.as_str()).copied();
        if !matches!(r, Some(Role::Measure | Role::Code)) {
            continue;
        }
        let mut whole = true;
        let mut negative = false;
        let mut others = Vec::new();
        for &x in v {
            if !x.is_finite() {
                continue;
            }
            if whole && !is_integer(x) {
                whole = false;
            }
            if is_sentinel(x) {
                continue;
            }
            others.push(x);
            if x < 0.0 {
                negative = true;
            }
        }
        if others.len() >= 10 {
            let sorted = sorted_finite(others.iter().copied());
            let low = quantile(&sorted, 0.001);
            let high = quantile(&sorted, 0.999);
            let range = (high - low).max(1e-9);
            // As `missing_codes` decides, but for every code that could turn up.
            let candidates = SENTINELS
                .iter()
                .copied()
                .filter(|&s| (whole || s.abs() >= 999.0 || (s < 0.0 && !negative)) && (s < low - 0.1 * range || s > high + 0.1 * range || (s < 0.0 && low >= 0.0)) && !(s < 0.0 && negative))
                .collect();
            codes.insert(c.name.clone(), CodeInfo { low, high, candidates });
        }
        if r == Some(Role::Measure) && others.len() >= 200 {
            let distinct: HashSet<u64> = others.iter().map(|&x| num_key(if x == 0.0 { 0.0 } else { to_precision(x, 7) })).collect();
            if distinct.len() as f64 >= others.len() as f64 * 0.9 {
                continuous.insert(c.name.clone());
            }
        }
    }

    // An entity's rows lie together when it changes about as often as there are entities (a few more where the sample was read in blocks).
    let mut contiguous = false;
    // Batches are cut where the first column of the grouping changes, so it is that column's rows that must lie together.
    if let Some(first) = s.options.within.first() {
        if let Some(e) = d.columns.iter().find(|c| &c.name == first) {
            let k = key_of(e, None).values;
            let runs = (0..k.len()).filter(|&i| i == 0 || num_key(k[i]) != num_key(k[i - 1])).count();
            let distinct: HashSet<u64> = k.iter().map(|&x| num_key(x)).collect();
            contiguous = runs as f64 <= distinct.len() as f64 * 1.01 + 8.0;
        }
    }
    Calibration { cells, codes, continuous, contiguous, orders: vec![] }
}

/// How often each value occurs, with the first rows holding it; given up past `most` values.
#[derive(Clone)]
struct Tally<K: std::hash::Hash + Eq + Clone> {
    counts: IndexMap<K, (usize, Vec<usize>)>,
    full: bool,
    most: usize,
    examples: usize,
}

impl<K: std::hash::Hash + Eq + Clone> Tally<K> {
    fn new(most: usize, examples: usize) -> Self {
        Tally { counts: IndexMap::new(), full: false, most, examples }
    }

    fn add(&mut self, k: K, row: usize) {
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
    fn merge(&mut self, other: Tally<K>) {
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
    fn rows_of(&self, keep: impl Fn(&K) -> bool) -> Vec<usize> {
        let mut out: Vec<usize> = self.counts.iter().filter(|(k, _)| keep(k)).flat_map(|(_, (_, r))| r.iter().copied()).collect();
        out.sort();
        out.truncate(EXAMPLES);
        out
    }
}

/// A column's lowest or highest value, with how many rows hold it (within a bound's tolerance).
#[derive(Clone, Copy, Default)]
struct End {
    value: f64,
    count: usize,
}

#[derive(Clone)]
struct EndRows {
    end: End,
    rows: Vec<usize>,
}

fn at_end(e: Option<EndRows>, x: f64, row: usize, low: bool) -> EndRows {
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
fn merge_end(a: Option<EndRows>, b: Option<EndRows>, low: bool) -> Option<EndRows> {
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
struct Numbers {
    finite: usize,
    /// Of the finite values: what an issue's values move the mean and spread by.
    sum: f64,
    squares: f64,
    missing: usize,
    min: f64,
    max: f64,
    low: Option<EndRows>,
    high: Option<EndRows>,
}

impl Default for Numbers {
    fn default() -> Self {
        Numbers { finite: 0, sum: 0.0, squares: 0.0, missing: 0, min: f64::INFINITY, max: f64::NEG_INFINITY, low: None, high: None }
    }
}


/// Text values in the order first seen in the file, each with its code.
#[derive(Default)]
pub struct Dictionary {
    index: HashMap<Box<str>, u32>,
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
struct CodeTally {
    counts: Vec<u64>,
    rows: Vec<Vec<usize>>,
}

/// Values whose rows are kept as examples; past this many, a column is no longer one of categories.
const KEPT: usize = 20_000;
const TEXT_EXAMPLES: usize = 5;

impl CodeTally {
    fn add(&mut self, code: u32, row: usize) {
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

    fn merge(&mut self, o: CodeTally) {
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

    fn rows_of(&self, keep: impl Fn(usize) -> bool) -> Vec<usize> {
        let mut out: Vec<usize> = self.rows.iter().enumerate().filter(|(c, _)| keep(*c)).flat_map(|(_, r)| r.iter().copied()).collect();
        out.sort();
        out.truncate(EXAMPLES);
        out
    }
}

/// In a series' label made in a batch: before a text's code, and between the parts.
const CODE: char = '\u{1}';
const PART: char = '\u{2}';

/// What a batch of rows gave: counts that add up, and findings in the file's rows.
#[derive(Default)]
struct Part {
    rows: usize,
    findings: Vec<ValueFinding>,
    codes: IndexMap<String, Tally<u64>>,
    numbers: IndexMap<String, Numbers>,
    scales: IndexMap<String, Tally<u64>>,
    texts: IndexMap<String, CodeTally>,
    dates: IndexMap<String, Tally<u64>>,
    repeated_keys: Option<Repeats>,
    repeated_rows: Option<Repeats>,
    /// The series (entities) findings are in, by label, with their rows; a finding's `group` is its place here.
    series: IndexMap<String, usize>,
    /// What the file is, over every row: its entities in order (each with how many
    /// periods it has), each series' rows, and the times seen (None past a million).
    entities: Vec<(u64, usize)>,
    series_rows: Vec<usize>,
    times: Option<HashSet<u64>>,
    /// Where an entity's rows are not together: the file's row of the batch's
    /// first, and each row's hash, whole and of its key (BLANK where empty), to
    /// find repeats across the whole file.
    start: usize,
    row_hashes: Vec<u64>,
    key_hashes: Vec<u64>,
    /// Where an entity's rows are not together: the entities seen (None past a million).
    entity_set: Option<HashSet<u64>>,
    /// Where each series' rows are together: how each measure stays put from period to period.
    held: IndexMap<String, crate::checks::Held>,
    /// Each order the sample found, over these rows: in the calibration's order.
    orders: Vec<crate::checks::Order>,
    /// Rows whose time runs back from the row before, in the same series; the first few.
    backwards: usize,
    back_rows: Vec<usize>,
    /// Each entity's usual step between its dates: how many entities at each.
    steps: HashMap<&'static str, usize>,
}

/// A 64-bit value mixed so that each bit of it reaches every bit of the result (the splitmix64 finalizer).
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A row with nothing in it, or a key with a part missing: never a repeat.
const BLANK: u64 = u64::MAX;

/// Repeats over the whole file, by each row's hash (64 bits: on thirty million
/// rows, about a one in forty thousand chance of any false match), kept in memory
/// up to `most` rows, past which the sample's repeats are told instead.
#[derive(Default)]
struct Repeated {
    first: HashMap<u64, (usize, u32)>,
    examples: Vec<Vec<usize>>,
    full: bool,
    /// Once every row is in: the sets and rows repeated, the map itself let go.
    done: Option<(usize, usize)>,
}

impl Repeated {
    fn add(&mut self, start: usize, hashes: &[u64], most: usize) {
        if self.full {
            return;
        }
        for (k, &h) in hashes.iter().enumerate() {
            if h == BLANK {
                continue;
            }
            let room = self.first.len() < most;
            match self.first.entry(h) {
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    let (first, n) = e.get_mut();
                    *n += 1;
                    if *n == 2 && self.examples.len() < 20 {
                        self.examples.push(vec![*first, start + k]);
                    }
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    if !room {
                        self.full = true;
                        break;
                    }
                    e.insert((start + k, 1));
                }
            }
        }
    }

    /// Past `most`, nothing more is kept: the memory goes back.
    fn release(&mut self) {
        if self.full {
            self.first = HashMap::new();
        }
    }

    /// Every row in: keep the counts, let the memory go.
    fn finish(&mut self) {
        if self.done.is_none() && !self.full {
            self.done = Some(self.first.values().filter(|v| v.1 > 1).fold((0, 0), |(s, r), v| (s + 1, r + v.1 as usize)));
        }
        self.first = HashMap::new();
    }

    fn repeats(&self, key: Vec<String>) -> Option<Repeats> {
        let (sets, rows) = self.done.filter(|_| !self.full)?;
        Some(Repeats { key, sets, rows, examples: self.examples.clone() })
    }
}

/// Times kept to count periods; past this many, the sample's count stands.
const MOST_TIMES: usize = 1_000_000;

fn add_repeats(had: Option<Repeats>, r: Repeats) -> Repeats {
    let mut base = had.unwrap_or(Repeats { key: r.key.clone(), ..Default::default() });
    base.key = r.key;
    base.sets += r.sets;
    base.rows += r.rows;
    base.examples.extend(r.examples);
    base.examples.truncate(20);
    base
}

fn merge_tallies<K: std::hash::Hash + Eq + Clone>(into: &mut IndexMap<String, Tally<K>>, from: IndexMap<String, Tally<K>>) {
    for (k, t) in from {
        match into.get_mut(&k) {
            Some(s) => s.merge(t),
            None => {
                into.insert(k, t);
            }
        }
    }
}

impl Part {
    /// Another part, of later rows, added on.
    fn merge(&mut self, o: Part) {
        self.rows += o.rows;
        // An entity cut between batches is one entity, with the periods of the larger part.
        let mut more = o.entities.into_iter();
        if let (Some(last), Some(next)) = (self.entities.last_mut(), more.as_slice().first().copied()) {
            if last.0 == next.0 {
                last.1 = last.1.max(next.1);
                more.next();
            }
        }
        self.entities.extend(more);
        self.entity_set = match (self.entity_set.take(), o.entity_set) {
            (Some(mut a), Some(b)) => {
                a.extend(b);
                (a.len() <= MOST_TIMES).then_some(a)
            }
            (None, b) if self.rows == o.rows => b,
            _ => None,
        };
        self.series_rows.extend(o.series_rows);
        for (k, h) in o.held {
            self.held.entry(k).or_default().merge(h);
        }
        self.backwards += o.backwards;
        for (k, v) in o.steps {
            *self.steps.entry(k).or_insert(0) += v;
        }
        let room = 5usize.saturating_sub(self.back_rows.len());
        self.back_rows.extend(o.back_rows.into_iter().take(room));
        if self.orders.is_empty() {
            self.orders = o.orders;
        } else {
            for (a, b) in self.orders.iter_mut().zip(o.orders) {
                a.compared += b.compared;
                a.broken += b.broken;
                let room = ORDER_ROWS.saturating_sub(a.rows.len());
                a.rows.extend(b.rows.into_iter().take(room));
            }
        }
        self.times = match (self.times.take(), o.times) {
            (Some(mut a), Some(b)) if a.len() + b.len() <= MOST_TIMES * 2 => {
                a.extend(b);
                (a.len() <= MOST_TIMES).then_some(a)
            }
            (None, b) if self.rows == o.rows => b,
            _ => None,
        };
        // The later part's series, numbered among all so far: a series split across batches adds up.
        let place: Vec<i64> = o
            .series
            .into_iter()
            .map(|(label, rows)| {
                let e = self.series.entry(label);
                let k = e.index() as i64;
                *e.or_insert(0) += rows;
                k
            })
            .collect();
        self.findings.extend(o.findings.into_iter().map(|mut f| {
            f.group = if f.group >= 0 { place[f.group as usize] } else { -1 };
            f
        }));
        merge_tallies(&mut self.codes, o.codes);
        for (k, n) in o.numbers {
            let s = self.numbers.entry(k).or_default();
            s.finite += n.finite;
            s.sum += n.sum;
            s.squares += n.squares;
            s.missing += n.missing;
            s.min = s.min.min(n.min);
            s.max = s.max.max(n.max);
            s.low = merge_end(s.low.take(), n.low, true);
            s.high = merge_end(s.high.take(), n.high, false);
        }
        merge_tallies(&mut self.scales, o.scales);
        for (k, t) in o.texts {
            self.texts.entry(k).or_default().merge(t);
        }
        merge_tallies(&mut self.dates, o.dates);
        if let Some(r) = o.repeated_keys {
            self.repeated_keys = Some(add_repeats(self.repeated_keys.take(), r));
        }
        if let Some(r) = o.repeated_rows {
            self.repeated_rows = Some(add_repeats(self.repeated_rows.take(), r));
        }
    }
}

/// A batch of rows: columns, and the file's row of the first.
pub struct Batch {
    pub start: usize,
    pub columns: Vec<Column>,
}

impl Batch {
    fn rows(&self) -> usize {
        self.columns.first().map_or(0, Column::len)
    }
}

/// A batch's rows from `a` on, and before: the two halves, the first reusing its memory.
fn split_at(b: Batch, a: usize) -> (Batch, Batch) {
    let later = Batch { start: b.start + a, columns: b.columns.iter().map(|c| c.slice(a, c.len())).collect() };
    let mut columns = b.columns;
    for c in columns.iter_mut() {
        match &mut c.values {
            Values::Numbers(v) => v.truncate(a),
            Values::Codes(v) => v.truncate(a),
            Values::Texts(v) => v.truncate(a),
        }
    }
    (Batch { start: b.start, columns }, later)
}

/// Consecutive batches as one, each column joined once.
fn concat(mut parts: Vec<Batch>) -> Batch {
    if parts.len() == 1 {
        return parts.pop().unwrap();
    }
    let rows: usize = parts.iter().map(Batch::rows).sum();
    let mut first = parts.remove(0);
    for c in first.columns.iter_mut() {
        match &mut c.values {
            Values::Numbers(v) => v.reserve(rows - v.len()),
            Values::Codes(v) => v.reserve(rows - v.len()),
            Values::Texts(v) => v.reserve(rows - v.len()),
        }
    }
    for p in parts {
        for (to, from) in first.columns.iter_mut().zip(p.columns) {
            match (&mut to.values, from.values) {
                (Values::Numbers(a), Values::Numbers(b)) => a.extend(b),
                (Values::Codes(a), Values::Codes(b)) => a.extend(b),
                (Values::Texts(a), Values::Texts(b)) => a.extend(b),
                _ => {}
            }
        }
    }
    first
}

/// Whether row `i` of a column holds the same as row `j` of another (or the same) column.
fn same(a: &Column, i: usize, b: &Column, j: usize) -> bool {
    match (&a.values, &b.values) {
        (Values::Numbers(x), Values::Numbers(y)) => num_key(x[i]) == num_key(y[j]),
        (Values::Codes(x), Values::Codes(y)) => x[i] == y[j],
        (Values::Texts(x), Values::Texts(y)) => x[i] == y[j],
        _ => false,
    }
}

/// What the jobs judging batches share.
struct Shared {
    plan: Plan,
    settings: Settings,
    cal: Calibration,
    role: HashMap<String, Role>,
    calib: HashMap<String, ColumnCalib>,
    /// The rules in force when the pass began: the work of one turned off is not done.
    rules: Active,
}

/// The check of every row: chunks in, in file order; one result out.
pub struct Stream {
    shared: Arc<Shared>,
    /// Text columns' dictionaries, in the order each value was first seen in the file.
    dicts: IndexMap<String, Dictionary>,
    /// Chunks of an entity not yet complete, joined once it is.
    pending: Vec<Batch>,
    pending_rows: usize,
    /// Whether the entity held is being judged in parts.
    splitting: bool,
    /// The file's row of the next chunk's first row.
    next: usize,
    /// Rules turned off, as they stand: one turned off after the pass is left out of what is told
    /// (one turned on after it needs the pass again, its work not having been done).
    pub off: Vec<String>,
    /// Most rows a batch holds before an entity longer than that is judged in parts.
    pub most_rows: usize,
    /// Entities judged in parts, being longer than a batch can hold.
    pub split: usize,
    /// Batches being judged, by number: at most `in_flight` at once.
    sent: usize,
    merged: usize,
    in_flight: usize,
    tx: Sender<(usize, Part)>,
    rx: Receiver<(usize, Part)>,
    /// The threads that judge batches; the global pool when none is given.
    pool: Option<Arc<rayon::ThreadPool>>,
    done_early: HashMap<usize, Part>,
    total: Part,
    /// Repeated rows and keys across the whole file, where an entity's rows are not together.
    same_rows: Repeated,
    same_keys: Repeated,
    /// Rows hashed at most for those, from the memory a check may use.
    pub most_hashed: usize,
}

impl Stream {
    /// `in_flight`: batches judged at once at most, which with their size bounds the memory used.
    /// The thread calling `add` must not be one of the pool's: it waits for the pool's results.
    pub fn new(plan: Plan, settings: Settings, cal: Calibration, most_rows: usize, in_flight: usize, pool: Option<Arc<rayon::ThreadPool>>) -> Self {
        let role = plan.roles.iter().map(|r| (r.name.clone(), r.role)).collect();
        let calib = cal.cells.clone();
        let (tx, rx) = channel();
        // Each series' rows spread through the file: what follows a series in order cannot run in one pass.
        let spread = !cal.contiguous && !settings.options.within.is_empty();
        let rules = Active::of_pass(&plan, &settings, spread);
        Stream {
            off: settings.off.clone(),
            shared: Arc::new(Shared { plan, settings, cal, role, calib, rules }),
            dicts: IndexMap::new(),
            pending: vec![],
            pending_rows: 0,
            splitting: false,
            next: 0,
            most_rows,
            split: 0,
            sent: 0,
            merged: 0,
            in_flight: in_flight.max(1),
            tx,
            rx,
            pool,
            done_early: HashMap::new(),
            total: Part::default(),
            same_rows: Repeated::default(),
            same_keys: Repeated::default(),
            most_hashed: usize::MAX,
        }
    }

    pub fn contiguous(&self) -> bool {
        self.shared.cal.contiguous
    }

    /// Rows judged so far.
    pub fn done(&self) -> usize {
        self.total.rows
    }

    /// Take in the next chunk of rows, in file order. Text may come as
    /// strings, or as codes with the chunk's own labels (`labels[i]` for
    /// column i), which are put in the file's codes.
    pub fn add(&mut self, mut columns: Vec<Column>, labels: Vec<Option<Vec<String>>>) {
        for (c, l) in columns.iter_mut().zip(labels.into_iter().chain(std::iter::repeat(None))) {
            let dict = match &c.values {
                Values::Texts(_) | Values::Codes(_) => self.dicts.entry(c.name.clone()).or_default(),
                _ => continue,
            };
            match &mut c.values {
                Values::Texts(t) => {
                    let codes = t.iter().map(|s| s.as_deref().map_or(MISSING, |s| dict.code(s))).collect();
                    c.values = Values::Codes(codes);
                }
                Values::Codes(codes) => {
                    if let Some(l) = l {
                        let map: Vec<u32> = l.iter().map(|s| dict.code(s)).collect();
                        for x in codes.iter_mut() {
                            if *x != MISSING {
                                *x = map[*x as usize];
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        self.take_chunk(columns);
    }

    fn take_chunk(&mut self, columns: Vec<Column>) {
        let n = columns.first().map_or(0, Column::len);
        let chunk = Batch { start: self.next, columns };
        self.next += n;
        if n == 0 {
            return;
        }
        let entity = if self.shared.cal.contiguous { self.shared.settings.options.within.first().and_then(|e| chunk.columns.iter().position(|c| &c.name == e)) } else { None };
        let Some(e) = entity else {
            return self.send(vec![chunk]);
        };
        // Where the entity last changes in this chunk, or at its start if it differs from the rows held.
        let col = &chunk.columns[e];
        let mut cut = (1..n).rev().find(|&i| !same(col, i, col, i - 1));
        if cut.is_none() {
            if let Some(last) = self.pending.last() {
                if !same(&last.columns[e], last.rows() - 1, col, 0) {
                    cut = Some(0);
                }
            }
        }
        match cut {
            Some(c) => {
                // The entities held, and this chunk's up to `c`, are complete.
                let mut done = std::mem::take(&mut self.pending);
                let rest = if c > 0 {
                    let (head, rest) = split_at(chunk, c);
                    done.push(head);
                    rest
                } else {
                    chunk
                };
                if !done.is_empty() {
                    self.send(done);
                }
                self.pending_rows = rest.rows();
                self.pending = vec![rest];
                self.splitting = false;
            }
            None => {
                self.pending_rows += n;
                self.pending.push(chunk);
                if self.pending_rows > self.most_rows {
                    // One entity longer than a batch holds: judged in parts, and counted once.
                    if !self.splitting {
                        self.split += 1;
                        self.splitting = true;
                    }
                    let held = std::mem::take(&mut self.pending);
                    self.pending_rows = 0;
                    self.send(held);
                }
            }
        }
    }

    /// Judge a batch (its chunks, joined on the pool) while the next is read; take in the results ready, in file order.
    fn send(&mut self, b: Vec<Batch>) {
        while self.sent - self.merged >= self.in_flight {
            self.receive(true);
        }
        let (shared, tx, k) = (self.shared.clone(), self.tx.clone(), self.sent);
        self.sent += 1;
        let job = move || {
            let part = take(&shared, concat(b));
            let _ = tx.send((k, part));
        };
        match &self.pool {
            Some(p) => p.spawn(job),
            None => rayon::spawn(job),
        }
        self.receive(false);
    }

    /// Results back from the pool, added on in file order; `wait` for at least one.
    fn receive(&mut self, wait: bool) {
        if wait {
            if let Ok((k, p)) = self.rx.recv() {
                self.done_early.insert(k, p);
            }
        }
        while let Ok((k, p)) = self.rx.try_recv() {
            self.done_early.insert(k, p);
        }
        while let Some(mut p) = self.done_early.remove(&self.merged) {
            // One cap for both maps: rows and keys share the memory allowed.
            let rows_room = self.most_hashed.saturating_sub(self.same_keys.first.len());
            self.same_rows.add(p.start, &std::mem::take(&mut p.row_hashes), rows_room);
            let keys_room = self.most_hashed.saturating_sub(self.same_rows.first.len());
            self.same_keys.add(p.start, &std::mem::take(&mut p.key_hashes), keys_room);
            self.same_rows.release();
            self.same_keys.release();
            self.total.merge(p);
            self.merged += 1;
        }
    }

    /// The file is read through: judge what is left, the rows held over too, and wait for all.
    pub fn flush(&mut self) {
        if !self.pending.is_empty() {
            let rest = std::mem::take(&mut self.pending);
            self.pending_rows = 0;
            self.send(rest);
        }
        while self.merged < self.sent {
            self.receive(true);
        }
        self.same_rows.finish();
        self.same_keys.finish();
    }
}

/// Judge one batch, taking it over: codes for missing and placeholder dates set to missing in place.
fn take(sh: &Shared, mut b: Batch) -> Part {
    let n = b.rows();
    let start = b.start;
    let used = |name: &str| !sh.settings.exclude.iter().any(|x| x == name);
    let mut part = Part { rows: n, ..Default::default() };
    for c in b.columns.iter_mut() {
        if !used(&c.name) {
            continue;
        }
        let r = sh.role.get(&c.name).copied();
        let name = c.name.clone();
        let dtype = c.dtype.clone();
        match (&mut c.values, r) {
            (Values::Numbers(v), Some(Role::Measure | Role::Code)) => {
                let s = part.numbers.entry(name.clone()).or_default();
                for &x in v.iter() {
                    if x.is_nan() {
                        s.missing += 1;
                    }
                }
                if let Some(info) = sh.cal.codes.get(&name).filter(|i| !i.candidates.is_empty()) {
                    let tally = part.codes.entry(name.clone()).or_insert_with(|| Tally::new(64, EXAMPLES));
                    for (i, x) in v.iter_mut().enumerate() {
                        if info.candidates.contains(x) {
                            tally.add(num_key(*x), start + i);
                            *x = f64::NAN;
                        }
                    }
                }
                let bounds = sh.cal.continuous.contains(&name);
                for (i, &x) in v.iter().enumerate() {
                    if !x.is_finite() {
                        continue;
                    }
                    s.finite += 1;
                    s.sum += x;
                    s.squares += x * x;
                    s.min = s.min.min(x);
                    s.max = s.max.max(x);
                    if bounds {
                        s.low = Some(at_end(s.low.take(), x, start + i, true));
                        s.high = Some(at_end(s.high.take(), x, start + i, false));
                    }
                }
                if r == Some(Role::Code) {
                    let t = part.scales.entry(name).or_insert_with(|| Tally::new(2000, 10));
                    for (i, &x) in v.iter().enumerate() {
                        if x.is_finite() {
                            t.add(num_key(x), start + i);
                        }
                    }
                }
            }
            (Values::Codes(codes), Some(Role::Category | Role::Text)) => {
                let t = part.texts.entry(name).or_default();
                for (i, &x) in codes.iter().enumerate() {
                    if x != MISSING {
                        t.add(x, start + i);
                    }
                }
            }
            (Values::Numbers(v), Some(Role::Time)) => {
                let span = if Some(&name) == sh.plan.shape.time.as_ref() { sh.plan.shape.span } else { None };
                let Some(day) = placeholder_of(&dtype, span) else { continue };
                let t = part.dates.entry(name).or_insert_with(|| Tally::new(64, EXAMPLES));
                for (i, x) in v.iter_mut().enumerate() {
                    if let Some(d) = day(*x) {
                        t.add(d.to_bits(), start + i);
                        *x = f64::NAN;
                    }
                }
            }
            _ => {}
        }
    }

    // Orders between columns, over these rows (codes for missing and placeholder dates set aside above).
    let col = |name: &str| b.columns.iter().find(|c| c.name == name).and_then(|c| c.numbers());
    part.orders = sh
        .cal
        .orders
        .iter()
        .filter(|_| sh.rules.on("orders"))
        .map(|(lo, hi)| {
            let mut r = crate::checks::Order { lower: lo.clone(), upper: hi.clone(), ..Default::default() };
            if let (Some(l), Some(h)) = (col(lo), col(hi)) {
                for (i, (&x, &y)) in l.iter().zip(h).enumerate() {
                    if x.is_finite() && y.is_finite() {
                        r.compared += 1;
                        if x > y {
                            r.broken += 1;
                            if r.rows.len() < ORDER_ROWS {
                                r.rows.push(start + i);
                            }
                        }
                    }
                }
            }
            r
        })
        .collect();

    // Values, against the calibration: the batch's own arrays, borrowed.
    let inputs: Vec<Input> = b.columns.iter().filter(|c| sh.calib.contains_key(&c.name)).filter_map(|c| c.numbers().map(|v| Input { name: &c.name, values: v })).collect();
    let contiguous = sh.cal.contiguous;
    let opts = &sh.settings.options;
    let within: Vec<String> = if contiguous { opts.within.clone() } else { vec![] };
    let keys: Vec<_> = b
        .columns
        .iter()
        .filter(|c| within.contains(&c.name) || Some(&c.name) == opts.time.as_ref() || matches!(sh.role.get(&c.name), Some(Role::Id | Role::Code | Role::Category)))
        .map(|c| key_of(c, None))
        .collect();
    // No grouping: the whole file is one series, in time order within each batch.
    let regular = (contiguous || opts.within.is_empty()) && sh.plan.shape.frequency.is_some_and(|f| f != crate::plan::Frequency::Irregular);
    let spikes = regular && sh.rules.on("spikes");
    let a = analyse_values(&inputs, &keys, &Options { within, level: Some(Level::More), spikes, key: None, calib: Some(sh.calib.clone()), pairs: false, ..opts.clone() });
    // Each finding's series by its label, so findings of one series in several batches are counted together.
    let crate::analyse::Internal { a: found, within: keys_of, first_row, group_codes, .. } = a;
    let mut rows_in: HashMap<i64, usize> = HashMap::new();
    for g in group_codes.iter().flatten().filter(|g| !g.is_nan()) {
        *rows_in.entry(*g as i64).or_insert(0) += 1;
    }
    // What the file is: each series' rows, the times, and each entity's periods.
    part.series_rows = rows_in.values().copied().collect();
    let time = opts.time.as_ref().and_then(|t| b.columns.iter().find(|c| &c.name == t)).and_then(|c| c.numbers());
    // Each row's series by its key's values, the same in every batch (where each series' rows are together).
    let together = contiguous || opts.within.is_empty();
    let ids: Option<Vec<u64>> = (together && !keys_of.is_empty()).then(|| (0..n).map(|i| keys_of.iter().fold(0u64, |h, k| mix(h ^ k.values[i].to_bits()))).collect());
    let series = ids.as_deref();
    if let (true, Some(tv)) = (together && sh.rules.on("time-order"), time) {
        // Times running back within a series, in the file's own order.
        let span = if opts.time == sh.plan.shape.time { sh.plan.shape.span } else { None };
        if let Some(i) = crate::checks::out_of_order_by("", tv, |a, b| series.is_none_or(|g| g[a] == g[b]), span) {
            part.backwards = i.count;
            part.back_rows = i.rows.iter().map(|r| start + r).collect();
        }
    }
    // Values held still, each series in time order (a series is within one batch, or in parts if longer).
    if let (true, Some(tv)) = (regular && sh.rules.on("carried-forward"), time) {
        let order = crate::checks::series_order(n, tv, series);
        for c in inputs.iter().filter(|c| Some(c.name) != opts.time.as_deref() && sh.role.get(c.name) == Some(&Role::Measure)) {
            part.held.entry(c.name.to_string()).or_default().add(c.values, &order, series, |r| start + r);
        }
    }
    if let Some(tv) = time {
        part.times = Some(tv.iter().filter(|x| x.is_finite()).map(|x| x.to_bits()).collect());
    }
    let tdtype = opts.time.as_deref().and_then(|t| sh.plan.roles.iter().find(|r| r.name == t)).map_or("", |r| r.dtype.as_str());
    let own_entity = keys_of.first().is_some_and(|k| Some(&k.name) == sh.plan.shape.entity.as_ref());
    if let Some(e) = keys_of.first() {
        let mut k = 0;
        while k < n {
            let id = e.values[k];
            let mut j = k;
            let mut periods: HashSet<u64> = HashSet::new();
            while j < n && num_key(e.values[j]) == num_key(id) {
                if let Some(tv) = time {
                    if tv[j].is_finite() {
                        periods.insert(tv[j].to_bits());
                    }
                }
                j += 1;
            }
            if !id.is_nan() {
                part.entities.push((num_key(id), periods.len()));
                if own_entity {
                    let mut ts: Vec<f64> = periods.iter().map(|&b| f64::from_bits(b)).collect();
                    if let Some(s) = crate::checks::entity_step(&mut ts, tdtype) {
                        *part.steps.entry(s).or_insert(0) += 1;
                    }
                }
            }
            k = j;
        }
    }
    // Text arrives as codes, whose words the main thread holds: a code is kept marked and told in words at the end.
    let coded: Vec<bool> = keys_of.iter().map(|k| b.columns.iter().any(|c| c.name == k.name && matches!(c.values, Values::Codes(_)))).collect();
    let mut local: HashMap<i64, i64> = HashMap::new();
    for mut f in found.values {
        f.finding.row += start;
        f.group = if f.group >= 0 && !keys_of.is_empty() {
            let g = f.group;
            *local.entry(g).or_insert_with(|| {
                let row = first_row[g as usize];
                let label = keys_of
                    .iter()
                    .zip(&coded)
                    .map(|(k, &c)| if c && !k.values[row].is_nan() { format!("{CODE}{}", k.values[row] as u32) } else { key_text(k, row) })
                    .collect::<Vec<_>>()
                    .join(&PART.to_string());
                let k = part.series.len() as i64;
                part.series.insert(label, rows_in.get(&g).copied().unwrap_or(0));
                k
            })
        } else {
            -1
        };
        part.findings.push(f);
    }

    // Repeats across the whole file, where an entity's rows are not together: each row's hash, and its key's.
    if !contiguous {
        part.start = start;
        // The entities seen, to count them over the whole file.
        if let Some(e) = sh.plan.shape.entity.as_ref().and_then(|e| b.columns.iter().find(|c| &c.name == e)) {
            let k = key_of(e, None);
            part.entity_set = Some(k.values.iter().filter(|x| !x.is_nan()).map(|&x| num_key(x)).collect());
        }
        let hash_of = |cols: &[&Column], i: usize| -> u64 {
            let mut empty = true;
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for c in cols {
                let (x, missing) = match &c.values {
                    Values::Numbers(v) => (num_key(v[i]), v[i].is_nan()),
                    Values::Codes(v) => (v[i] as u64, v[i] == MISSING),
                    Values::Texts(t) => (0, t[i].is_none()),
                };
                empty &= missing;
                // Each value mixed through every bit (splitmix64), so rows differing in any column differ in the hash.
                h = mix(h ^ mix(x));
            }
            if empty {
                BLANK
            } else {
                h
            }
        };
        if sh.settings.whole_rows {
            let all: Vec<&Column> = b.columns.iter().collect();
            part.row_hashes = (0..n).map(|i| hash_of(&all, i)).collect();
        }
        if let Some(key) = &sh.plan.shape.key {
            let kc: Vec<&Column> = key.iter().filter_map(|k| b.columns.iter().find(|c| &c.name == k)).collect();
            if kc.len() == key.len() {
                let any_missing = |i: usize| kc.iter().any(|c| match &c.values {
                    Values::Numbers(v) => v[i].is_nan(),
                    Values::Codes(v) => v[i] == MISSING,
                    Values::Texts(t) => t[i].is_none(),
                });
                part.key_hashes = (0..n).map(|i| if any_missing(i) { BLANK } else { hash_of(&kc, i) }).collect();
            }
        }
    }
    if contiguous {
        if let Some(mut r) = found.repeated_keys {
            for x in r.examples.iter_mut().flatten() {
                *x += start;
            }
            part.repeated_keys = Some(r);
        }
        // Copies of whole rows: equal rows have the same entity, so lie in one batch.
        // Only where every column is read: rows equal in some columns are not copies.
        if sh.settings.whole_rows {
            let (mut r, _) = repeats_of(&b.columns, n);
            for x in r.examples.iter_mut().flatten() {
                *x += start;
            }
            part.repeated_rows = Some(r);
        }
    }
    part
}

/// Rows equal in every column, by a hash of each row checked value by value.
fn repeats_of(columns: &[Column], n: usize) -> (Repeats, Vec<bool>) {
    let cols: Vec<&Column> = columns.iter().collect();
    let key = |c: &Column, i: usize| -> u64 {
        match &c.values {
            Values::Numbers(v) => num_key(v[i]),
            Values::Codes(v) => v[i] as u64,
            Values::Texts(_) => 0,
        }
    };
    let missing = |c: &Column, i: usize| match &c.values {
        Values::Numbers(v) => v[i].is_nan(),
        Values::Codes(v) => v[i] == MISSING,
        Values::Texts(t) => t[i].is_none(),
    };
    let rows_equal = |a: usize, b: usize| cols.iter().all(|c| key(c, a) == key(c, b));
    crate::analyse::repeats_by(n, |i| cols.iter().all(|c| missing(c, i)), |i| cols.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, c| (h ^ key(c, i)).wrapping_mul(0x100_0000_01b3)), rows_equal, 20)
}

impl Stream {
    /// How rows were grouped, over every row: series of MIN_GROUP rows or more, their typical size, and the rows in smaller ones.
    fn grouping(&self) -> Option<crate::analyse::Grouping> {
        let within = &self.shared.settings.options.within;
        if within.is_empty() || !self.shared.cal.contiguous || self.total.series_rows.is_empty() {
            return None;
        }
        let min = crate::analyse::MIN_GROUP;
        let mut big: Vec<usize> = self.total.series_rows.iter().copied().filter(|&r| r >= min).collect();
        big.sort_unstable();
        let ungrouped = self.total.series_rows.iter().filter(|&&r| r < min).sum();
        Some(crate::analyse::Grouping { within: within.clone(), groups: big.len(), typical: big.get(big.len() / 2).copied().unwrap_or(0), ungrouped })
    }

    /// What the file is, from every row: its rows, entities, periods and how balanced, where one pass could count them.
    pub fn shape(&self, base: &crate::plan::Shape) -> crate::plan::Shape {
        let mut s = base.clone();
        s.rows = self.total.rows;
        // Periods: the times seen in every row, within the span (a far-off date is an error, not a period).
        if let Some(times) = &self.total.times {
            let within = |x: f64| s.span.is_none_or(|(a, b)| x >= a && x <= b);
            s.periods = times.iter().filter(|&&b| within(f64::from_bits(b))).count();
        }
        if !self.shared.cal.contiguous {
            // Rows of an entity spread through the file: how many entities, but not how many are in every period.
            if let Some(set) = &self.total.entity_set {
                s.entities = set.len();
            }
            s.balanced = None;
            return s;
        }
        if self.total.entities.is_empty() {
            return s;
        }
        s.entities = self.total.entities.len();
        s.balanced = self.total.times.as_ref().map(|_| self.total.entities.iter().filter(|e| e.1 as f64 >= s.periods as f64 * 0.98).count() as f64 / s.entities as f64);
        s
    }

    /// What was found, at `level`: every row's checks, with the sample's for
    /// what one pass cannot give (its rows mapped to the file by `row_of`).
    pub fn result(&self, sample: &Examined, level: Level, row_of: &dyn Fn(usize) -> usize, times: &HashSet<String>) -> Examined {
        let sh = &self.shared;
        let total = self.total.rows;
        let mut issues: Vec<Issue> = Vec::new();
        for (name, t) in &self.total.codes {
            let Some(info) = sh.cal.codes.get(name) else { continue };
            for (&s, (k, rows)) in &t.counts {
                if *k < 3 {
                    continue;
                }
                let s = f64::from_bits(s);
                issues.push(Issue::new("missing-code", 3, Some(name), *k, rows.clone(), json!({ "value": s, "low": info.low, "high": info.high })).when(format!("{} = {}", q(name), crate::checks::num(s))));
            }
        }
        let mut mostly: Vec<(String, f64)> = Vec::new();
        for (name, s) in &self.total.numbers {
            if s.finite > 0 && s.min == s.max && s.finite as f64 >= total as f64 * 0.5 {
                issues.push(Issue::new("constant", 1, Some(name), s.finite, vec![], json!({ "value": s.min })));
                continue;
            }
            if s.missing as f64 >= total as f64 * 0.9 {
                mostly.push((name.clone(), s.missing as f64 / total as f64));
            }
            for (e, side) in [(&s.low, "low"), (&s.high, "high")] {
                let Some(e) = e else { continue };
                if e.end.count < 3 {
                    continue;
                }
                let edge = to_precision(e.end.value, 7);
                if edge == 0.0 {
                    continue;
                }
                issues.push(
                    Issue::new("at-bound", if is_integer(edge) { 1 } else { 2 }, Some(name), e.end.count, e.rows.clone(), json!({ "value": edge, "side": side }))
                        .when(format!("abs({} - ({})) <= {}", q(name), crate::checks::num(edge), crate::checks::num(edge.abs() * 1e-5))),
                );
            }
        }
        if mostly.len() == 1 {
            let (name, share) = &mostly[0];
            issues.push(
                Issue::new("mostly-missing", 1, Some(name), crate::stats::round(share * total as f64) as usize, vec![], json!({ "share": share, "columns": [name] }))
                    .when(format!("{} IS NULL", q(name))),
            );
        } else if mostly.len() > 1 {
            let share = mostly.iter().map(|m| m.1).fold(f64::INFINITY, f64::min);
            let cols: Vec<&String> = mostly.iter().map(|m| &m.0).collect();
            issues.push(Issue::new("mostly-missing", 1, None, mostly.len(), vec![], json!({ "columns": cols, "share": share })));
        }
        for (name, t) in &self.total.scales {
            if !t.full {
                let counts: Vec<(f64, usize)> = t.counts.iter().map(|(&k, (n, _))| (f64::from_bits(k), *n)).collect();
                issues.extend(off_scale_from(name, &counts, |vs| t.rows_of(|k| vs.contains(&f64::from_bits(*k)))));
            }
        }
        for (name, t) in &self.total.texts {
            let Some(dict) = self.dicts.get(name) else { continue };
            let labels = &dict.labels;
            // Values never seen (counted 0) are left out; empty text is no value.
            let seen: Vec<usize> = (0..t.counts.len()).filter(|&c| t.counts[c] > 0 && !labels[c].is_empty()).collect();
            // Codes padded with zeros: only whether some lost their zeros.
            if crate::checks::padded_length(seen.iter().map(|&c| (labels[c].as_str(), t.counts[c] as usize))).is_some() {
                let counts: Vec<(String, usize)> = seen.iter().map(|&c| (labels[c].clone(), t.counts[c] as usize)).collect();
                issues.extend(crate::checks::zeros_lost(name, &counts, |keep| t.rows_of(|c| !labels[c].is_empty() && keep(&labels[c]))));
                continue;
            }
            if seen.len() <= KEPT {
                let counts: Vec<(String, usize)> = seen.iter().map(|&c| (labels[c].clone(), t.counts[c] as usize)).collect();
                issues.extend(text_checks_from(name, &counts, |keep| t.rows_of(|c| !labels[c].is_empty() && keep(&labels[c]))));
                continue;
            }
            // Too many values to look at each: still, numbers kept as text, decided once per value.
            let (mut numbers, mut all) = (0u64, 0u64);
            let mut others: Vec<usize> = Vec::new();
            for &c in &seen {
                all += t.counts[c];
                if number_text(&labels[c]) {
                    numbers += t.counts[c];
                } else {
                    others.push(c);
                }
            }
            if numbers as f64 >= all as f64 * 0.95 && others.len() <= 2000 {
                let set: HashSet<usize> = others.iter().copied().collect();
                let names: Vec<&String> = others.iter().take(5).map(|&c| &labels[c]).collect();
                issues.push(Issue::new(
                    "numbers-as-text",
                    if others.is_empty() { 1 } else { 2 },
                    Some(name),
                    others.iter().map(|&c| t.counts[c] as usize).sum(),
                    t.rows_of(|c| set.contains(&c)),
                    json!({ "others": names }),
                ));
            }
        }
        // Identifiers: each distinct code once, from the file's dictionary (rows are not counted by code).
        for (name, dict) in &self.dicts {
            if sh.role.get(name) != Some(&Role::Id) {
                continue;
            }
            let counts: Vec<(String, usize)> = dict.labels.iter().filter(|l| !l.is_empty()).map(|l| (l.clone(), 1)).collect();
            issues.extend(crate::checks::zeros_lost(name, &counts, |_| vec![]));
        }
        for (name, t) in &self.total.dates {
            let dtype = sh.plan.roles.iter().find(|r| &r.name == name).map_or("DATE", |r| r.dtype.as_str());
            for (&d, (k, rows)) in &t.counts {
                issues.push(placeholder_issue(name, dtype, f64::from_bits(d), *k, rows.clone()));
            }
        }
        // Orders between columns, over every row: those still kept in nearly every row.
        let orders = (!sh.cal.orders.is_empty()).then(|| {
            let kept: Vec<crate::checks::Order> = self.total.orders.iter().filter(|r| r.compared >= 200 && r.broken as f64 <= r.compared as f64 * 0.005).cloned().collect();
            let (found, held) = crate::checks::tell_orders(kept);
            issues.extend(found);
            held
        });
        // Times running back within a series, over every row; and the dates' own steps.
        let steps_here = !self.total.steps.is_empty();
        if let Some(t) = sh.settings.options.time.as_deref() {
            issues.extend(crate::checks::mixed_frequencies(t, &self.total.steps, sh.plan.shape.entity.as_deref()));
            if self.total.backwards > 0 && matches!(sh.plan.shape.kind, crate::plan::Kind::Panel | crate::plan::Kind::Series) {
                issues.push(Issue::new("out-of-order", 1, Some(t), self.total.backwards, self.total.back_rows.clone(), json!({})));
            }
            if let Some(times) = &self.total.times {
                let span = sh.plan.shape.span;
                let mut d: Vec<f64> = times.iter().map(|&b| f64::from_bits(b)).filter(|x| span.is_none_or(|(a, b)| *x >= a && *x <= b)).collect();
                d.sort_by(|a, b| a.total_cmp(b));
                let dtype = sh.plan.roles.iter().find(|r| r.name == t).map_or("", |r| r.dtype.as_str());
                issues.extend(crate::checks::frequency_change(t, dtype, &d));
            }
        }
        // Values held still, over every row where each series' rows are together.
        for (name, h) in &self.total.held {
            issues.extend(h.issue(name));
        }
        // From the sample: what one pass cannot give, said to be so.
        let from_sample = |i: &Issue| -> Issue {
            let mut i = i.clone();
            i.rows = i.rows.iter().map(|&r| row_of(r)).collect();
            i.p.insert("scope".into(), Value::String("sample".into()));
            i
        };
        for i in &sample.issues {
            let held_here = (i.kind == "carried-forward" && !self.total.held.is_empty()) || (i.kind == "order" && orders.is_some()) || (i.kind == "mixed-frequencies" && steps_here);
            if (FROM_SAMPLE.contains(&i.kind) && !held_here) || (i.kind == "values" && i.reason() == Some("pair")) {
                issues.push(from_sample(i));
            }
            // Repeats the whole file could not hold in memory: the sample's, said to be so.
            if !sh.cal.contiguous && ((i.kind == "repeated-keys" && self.same_keys.full) || (i.kind == "repeated-rows" && self.same_rows.full)) {
                issues.push(from_sample(i));
            }
        }

        let cut = level.value_cut();
        let mut values: Vec<ValueFinding> = self.total.findings.iter().filter(|f| f.finding.score > cut).cloned().collect();
        values.sort_by(|a, b| b.finding.score.total_cmp(&a.finding.score));
        let mut by_column: IndexMap<String, (usize, f64)> = IndexMap::new();
        for f in &values {
            let c = by_column.entry(f.finding.column.clone()).or_insert((0, 0.0));
            c.0 += 1;
            c.1 = c.1.max(f.finding.score);
        }
        let mut by_column: Vec<ByColumn> = by_column.into_iter().map(|(column, (values, worst))| ByColumn { column, values, worst }).collect();
        by_column.sort_by(|a, b| b.values.cmp(&a.values).then(b.worst.total_cmp(&a.worst)));
        let s = &sample.analysis;
        let analysis = Analysis {
            rows: total,
            checked: sh.calib.keys().cloned().collect(),
            // Rows of an entity spread through the file were compared with their whole column: no grouping to tell of.
            grouping: self.grouping().or_else(|| if sh.cal.contiguous { s.grouping.clone() } else { None }),
            values_total: values.len(),
            values,
            observations: s.observations.as_ref().map(|o| {
                o.iter()
                    .map(|o| {
                        let mut o = o.clone();
                        o.row = row_of(o.row);
                        o.group = -1;
                        o
                    })
                    .collect()
            }),
            forest_rows: s.forest_rows,
            // Repeats within an entity are counted by `finish`; elsewhere the sample's are among the issues.
            repeated_keys: if sh.cal.contiguous { self.total.repeated_keys.clone() } else { sh.plan.shape.key.clone().and_then(|k| self.same_keys.repeats(k)) },
            repeated_rows: if !sh.settings.whole_rows { None } else if sh.cal.contiguous { self.total.repeated_rows.clone() } else { self.same_rows.repeats(vec![]) },
            by_group: vec![],
            group_labels: Default::default(),
            by_column,
        };
        // Where findings gather, by series, as the whole file has them.
        let mut analysis = analysis;
        let mut counts: IndexMap<i64, usize> = IndexMap::new();
        for f in analysis.values.iter().filter(|f| f.group >= 0) {
            *counts.entry(f.group).or_insert(0) += 1;
        }
        // A series' label in words: each part, a code turned back into its text.
        let names = &sh.settings.options.within;
        let words = |l: &str| -> String {
            l.split(PART)
                .zip(names)
                .map(|(p, name)| match p.strip_prefix(CODE) {
                    Some(c) => self.dicts.get(name).and_then(|d| c.parse::<usize>().ok().and_then(|k| d.labels.get(k))).cloned().unwrap_or_else(|| "—".into()),
                    None => p.to_string(),
                })
                .collect::<Vec<_>>()
                .join(" · ")
        };
        let label = |g: i64| self.total.series.get_index(g as usize).map(|(l, r)| (words(l), *r)).unwrap_or_default();
        let mut by_group: Vec<ByGroup> = counts
            .into_iter()
            .map(|(group, values)| {
                let (l, rows) = label(group);
                ByGroup { group, label: l, values, observations: 0, rows }
            })
            .collect();
        by_group.sort_by(|x, y| y.values.cmp(&x.values));
        by_group.truncate(100);
        for f in analysis.values.iter().take(2000).filter(|f| f.group >= 0) {
            analysis.group_labels.entry(f.group).or_insert_with(|| label(f.group).0);
        }
        for g in &by_group {
            analysis.group_labels.insert(g.group, g.label.clone());
        }
        analysis.by_group = by_group;
        let sums: Sums = self.total.numbers.iter().map(|(k, s)| (k.clone(), (s.sum, s.squares, s.finite))).collect();
        // The rules as they stand now: one turned off since the pass is left out of the telling.
        let spread = !sh.cal.contiguous && !sh.settings.options.within.is_empty();
        let rules = Active::of_pass(&sh.plan, &Settings { off: self.off.clone(), ..sh.settings.clone() }, spread);
        let mut out = finish(analysis, bounds_together(issues), &Told { times, sums: &sums, events: sh.plan.shape.moments(), rules: &rules, whole: true });
        for i in out.issues.iter_mut().filter(|i| i.kind == "rows") {
            i.p.insert("scope".into(), Value::String("sample".into()));
        }
        // The orders kept are told only while their rule is on.
        out.orders = if rules.on("orders") { orders.unwrap_or_else(|| sample.orders.clone()) } else { vec![] };
        out
    }
}
