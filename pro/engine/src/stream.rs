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
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::analyse::{analyse_values, repeats, Analysis, ByColumn, Level, Options, Repeats, ValueFinding};
use crate::cells::{ColumnCalib, Input, Reason};
use crate::checks::{at_edge, bounds_together, number_text, off_scale_from, placeholder_issue, placeholder_of, q, text_checks_from, Issue};
use crate::examine::{examine_values, finish, key_of, Examined, Settings};
use crate::plan::{is_sentinel, Column, Data, Plan, Role, Values, SENTINELS};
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
}

/// Issues the whole file cannot give in one pass: taken from the sample, and marked so.
const FROM_SAMPLE: [&str; 5] = ["identical", "missing-stretch", "thin-periods", "gaps", "level-shift"];

/// Most rows kept as examples of one value.
const EXAMPLES: usize = 50;

/// Settle what each check counts as unusual, from the rows already read.
pub fn calibrate(d: &Data, plan: &Plan, s: &Settings) -> Calibration {
    let role: HashMap<&str, Role> = plan.roles.iter().map(|r| (r.name.as_str(), r.role)).collect();
    let used = |name: &str| !s.exclude.iter().any(|x| x == name);
    let first = examine_values(d, plan, &Settings { options: Options { pairs: false, ..s.options.clone() }, ..s.clone() });
    let cells: HashMap<String, ColumnCalib> = first.internal.calib.into_iter().collect();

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
                .filter(|&s| (whole || s.abs() >= 999.0) && (s < low - 0.1 * range || s > high + 0.1 * range || (s < 0.0 && low >= 0.0)) && !(s < 0.0 && negative))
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
    if s.options.within.len() == 1 {
        if let Some(e) = d.columns.iter().find(|c| c.name == s.options.within[0]) {
            let k = key_of(e, None).values;
            let runs = (0..k.len()).filter(|&i| i == 0 || num_key(k[i]) != num_key(k[i - 1])).count();
            let distinct: HashSet<u64> = k.iter().map(|&x| num_key(x)).collect();
            contiguous = runs as f64 <= distinct.len() as f64 * 1.01 + 16.0;
        }
    }
    Calibration { cells, codes, continuous, contiguous }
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
    missing: usize,
    min: f64,
    max: f64,
    low: Option<EndRows>,
    high: Option<EndRows>,
}

impl Default for Numbers {
    fn default() -> Self {
        Numbers { finite: 0, missing: 0, min: f64::INFINITY, max: f64::NEG_INFINITY, low: None, high: None }
    }
}

#[derive(Clone)]
struct NumberText {
    numbers: usize,
    total: usize,
    others: Tally<String>,
}

/// What a batch of rows gave: counts that add up, and findings in the file's rows.
#[derive(Default)]
struct Part {
    rows: usize,
    findings: Vec<ValueFinding>,
    codes: IndexMap<String, Tally<u64>>,
    numbers: IndexMap<String, Numbers>,
    scales: IndexMap<String, Tally<u64>>,
    texts: IndexMap<String, Tally<String>>,
    number_text: IndexMap<String, NumberText>,
    dates: IndexMap<String, Tally<u64>>,
    repeated_keys: Option<Repeats>,
    repeated_rows: Option<Repeats>,
}

fn add_repeats(had: Option<Repeats>, r: Repeats) -> Repeats {
    let mut base = had.unwrap_or(Repeats { key: r.key.clone(), ..Default::default() });
    base.key = r.key;
    base.sets += r.sets;
    base.rows += r.rows;
    base.examples.extend(r.examples);
    base.examples.truncate(20);
    base
}

impl Part {
    /// Another part, of later rows, added on.
    fn merge(&mut self, o: Part) {
        self.rows += o.rows;
        self.findings.extend(o.findings);
        for (k, t) in o.codes {
            match self.codes.get_mut(&k) {
                Some(s) => s.merge(t),
                None => {
                    self.codes.insert(k, t);
                }
            }
        }
        for (k, n) in o.numbers {
            let s = self.numbers.entry(k).or_default();
            s.finite += n.finite;
            s.missing += n.missing;
            s.min = s.min.min(n.min);
            s.max = s.max.max(n.max);
            s.low = merge_end(s.low.take(), n.low, true);
            s.high = merge_end(s.high.take(), n.high, false);
        }
        for (k, t) in o.scales {
            match self.scales.get_mut(&k) {
                Some(s) => s.merge(t),
                None => {
                    self.scales.insert(k, t);
                }
            }
        }
        for (k, t) in o.texts {
            match self.texts.get_mut(&k) {
                Some(s) => s.merge(t),
                None => {
                    self.texts.insert(k, t);
                }
            }
        }
        for (k, n) in o.number_text {
            match self.number_text.get_mut(&k) {
                Some(s) => {
                    s.numbers += n.numbers;
                    s.total += n.total;
                    s.others.merge(n.others);
                }
                None => {
                    self.number_text.insert(k, n);
                }
            }
        }
        for (k, t) in o.dates {
            match self.dates.get_mut(&k) {
                Some(s) => s.merge(t),
                None => {
                    self.dates.insert(k, t);
                }
            }
        }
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

fn slice(c: &Column, a: usize, b: usize) -> Column {
    let values = match &c.values {
        Values::Numbers(v) => Values::Numbers(v[a..b].to_vec()),
        Values::Texts(t) => Values::Texts(t[a..b].to_vec()),
    };
    Column { name: c.name.clone(), dtype: c.dtype.clone(), values }
}

fn join(a: Column, b: &Column) -> Column {
    let values = match (a.values, &b.values) {
        (Values::Numbers(mut x), Values::Numbers(y)) => {
            x.extend_from_slice(y);
            Values::Numbers(x)
        }
        (Values::Texts(mut x), Values::Texts(y)) => {
            x.extend_from_slice(y);
            Values::Texts(x)
        }
        (x, _) => x,
    };
    Column { name: a.name, dtype: a.dtype, values }
}

/// Whether row `i` of a column holds the same as the row before.
fn same_as_before(c: &Column, i: usize) -> bool {
    match &c.values {
        Values::Numbers(v) => num_key(v[i]) == num_key(v[i - 1]),
        Values::Texts(t) => t[i] == t[i - 1],
    }
}

/// The check of every row: batches in, one result out.
pub struct Stream<'a> {
    plan: &'a Plan,
    settings: &'a Settings,
    pub cal: Calibration,
    role: HashMap<String, Role>,
    carry: Option<Batch>,
    /// The file's row of the next chunk's first row.
    next: usize,
    /// Most rows a batch holds before an entity longer than that is judged in parts.
    pub most_rows: usize,
    /// Entities judged in parts, being longer than a batch can hold.
    pub split: usize,
    ready: Vec<Batch>,
    total: Part,
}

impl<'a> Stream<'a> {
    pub fn new(plan: &'a Plan, settings: &'a Settings, cal: Calibration, most_rows: usize) -> Self {
        let role = plan.roles.iter().map(|r| (r.name.clone(), r.role)).collect();
        Stream { plan, settings, cal, role, carry: None, next: 0, most_rows, split: 0, ready: vec![], total: Part::default() }
    }

    /// Rows taken in and judged so far.
    pub fn done(&self) -> usize {
        self.total.rows
    }

    /// Take in the next chunk of rows, in file order; batches are judged
    /// `threads` at a time once that many are ready.
    pub fn add(&mut self, columns: Vec<Column>, threads: usize) {
        let rows = columns.first().map_or(0, Column::len);
        let mut batch = Batch { start: self.next, columns };
        self.next += rows;
        if let Some(c) = self.carry.take() {
            let columns = c.columns.into_iter().zip(&batch.columns).map(|(a, b)| join(a, b)).collect();
            batch = Batch { start: c.start, columns };
        }
        let n = batch.rows();
        // Cut where the entity last changes, and keep its rows for the next chunk.
        let entity = if self.cal.contiguous { self.settings.options.within.first() } else { None };
        let mut cut = n;
        if let Some(e) = entity.and_then(|e| batch.columns.iter().position(|c| &c.name == e)) {
            let col = &batch.columns[e];
            let mut i = n.saturating_sub(1);
            while i > 0 && same_as_before(col, i) {
                i -= 1;
            }
            if i > 0 {
                cut = i;
            } else if n > self.most_rows {
                // One entity longer than a batch holds: judged in parts.
                self.split += 1;
            } else {
                cut = 0;
            }
        }
        if cut < n {
            self.carry = Some(Batch { start: batch.start + cut, columns: batch.columns.iter().map(|c| slice(c, cut, n)).collect() });
            batch.columns = batch.columns.iter().map(|c| slice(c, 0, cut)).collect();
        }
        if cut > 0 {
            self.ready.push(batch);
        }
        if self.ready.len() >= threads.max(1) {
            self.judge();
        }
    }

    /// The file is read through: judge what is left, the rows carried over too.
    pub fn flush(&mut self) {
        if let Some(c) = self.carry.take() {
            if c.rows() > 0 {
                self.ready.push(c);
            }
        }
        self.judge();
    }

    /// Judge the batches ready, in parallel, and add them on in file order.
    fn judge(&mut self) {
        let ready = std::mem::take(&mut self.ready);
        let parts: Vec<Part> = ready.par_iter().map(|b| self.take(b)).collect();
        for p in parts {
            self.total.merge(p);
        }
    }

    fn take(&self, b: &Batch) -> Part {
        let n = b.rows();
        let start = b.start;
        let used = |name: &str| !self.settings.exclude.iter().any(|x| x == name);
        let mut part = Part { rows: n, ..Default::default() };
        let mut masked: HashMap<&str, Vec<f64>> = HashMap::new();
        for c in &b.columns {
            if !used(&c.name) {
                continue;
            }
            let r = self.role.get(&c.name).copied();
            match (&c.values, r) {
                (Values::Numbers(raw), Some(Role::Measure | Role::Code)) => {
                    let mut v = raw.clone();
                    if let Some(info) = self.cal.codes.get(&c.name).filter(|i| !i.candidates.is_empty()) {
                        let tally = part.codes.entry(c.name.clone()).or_insert_with(|| Tally::new(64, EXAMPLES));
                        for (i, x) in v.iter_mut().enumerate() {
                            if info.candidates.contains(x) {
                                tally.add(num_key(*x), start + i);
                                *x = f64::NAN;
                            }
                        }
                    } else {
                        part.codes.entry(c.name.clone()).or_insert_with(|| Tally::new(64, EXAMPLES));
                    }
                    let s = part.numbers.entry(c.name.clone()).or_default();
                    let bounds = self.cal.continuous.contains(&c.name);
                    for i in 0..n {
                        let x = v[i];
                        if !x.is_finite() {
                            if raw[i].is_nan() {
                                s.missing += 1;
                            }
                            continue;
                        }
                        s.finite += 1;
                        s.min = s.min.min(x);
                        s.max = s.max.max(x);
                        if bounds {
                            s.low = Some(at_end(s.low.take(), x, start + i, true));
                            s.high = Some(at_end(s.high.take(), x, start + i, false));
                        }
                    }
                    if r == Some(Role::Code) {
                        let t = part.scales.entry(c.name.clone()).or_insert_with(|| Tally::new(2000, 10));
                        for (i, &x) in v.iter().enumerate() {
                            if x.is_finite() {
                                t.add(num_key(x), start + i);
                            }
                        }
                    }
                    masked.insert(&c.name, v);
                }
                (Values::Texts(texts), Some(Role::Category | Role::Text)) => {
                    let t = part.texts.entry(c.name.clone()).or_insert_with(|| Tally::new(20_000, 5));
                    let nt = part.number_text.entry(c.name.clone()).or_insert_with(|| NumberText { numbers: 0, total: 0, others: Tally::new(2000, 5) });
                    for (i, x) in texts.iter().enumerate() {
                        let Some(x) = x.as_deref().filter(|s| !s.is_empty()) else { continue };
                        t.add(x.to_string(), start + i);
                        nt.total += 1;
                        if number_text(x) {
                            nt.numbers += 1;
                        } else {
                            nt.others.add(x.to_string(), start + i);
                        }
                    }
                }
                (Values::Numbers(raw), Some(Role::Time)) => {
                    let span = if Some(&c.name) == self.plan.shape.time.as_ref() { self.plan.shape.span } else { None };
                    let Some(day) = placeholder_of(&c.dtype, span) else { continue };
                    let t = part.dates.entry(c.name.clone()).or_insert_with(|| Tally::new(64, EXAMPLES));
                    let mut v = raw.clone();
                    for (i, x) in v.iter_mut().enumerate() {
                        if let Some(d) = day(*x) {
                            t.add(d.to_bits(), start + i);
                            *x = f64::NAN;
                        }
                    }
                    masked.insert(&c.name, v);
                }
                _ => {}
            }
        }
        let values = |c: &Column| -> Vec<f64> { masked.get(c.name.as_str()).cloned().unwrap_or_else(|| c.numbers().unwrap_or(&[]).to_vec()) };

        // Values, against the calibration.
        let checked: Vec<(String, Vec<f64>)> = b.columns.iter().filter(|c| c.numbers().is_some() && self.cal.cells.contains_key(&c.name)).map(|c| (c.name.clone(), values(c))).collect();
        let contiguous = self.cal.contiguous;
        let opts = &self.settings.options;
        let within: Vec<String> = if contiguous { opts.within.clone() } else { vec![] };
        let keys: Vec<_> = b
            .columns
            .iter()
            .filter(|c| within.contains(&c.name) || Some(&c.name) == opts.time.as_ref() || matches!(self.role.get(&c.name), Some(Role::Id | Role::Code | Role::Category)))
            .map(|c| {
                let v = c.numbers().map(|_| values(c));
                key_of(c, v.as_deref())
            })
            .collect();
        let spikes = contiguous && self.plan.shape.frequency.is_some_and(|f| f != crate::plan::Frequency::Irregular);
        let inputs: Vec<Input> = checked.iter().map(|(name, v)| Input { name, values: v }).collect();
        let a = analyse_values(
            &inputs,
            &keys,
            &Options { within, level: Some(Level::More), spikes, key: None, calib: Some(self.cal.cells.clone()), pairs: false, ..opts.clone() },
        );
        for mut f in a.a.values {
            f.finding.row += start;
            f.group = -1;
            part.findings.push(f);
        }
        if contiguous {
            if let Some(mut r) = a.a.repeated_keys {
                for s in r.examples.iter_mut() {
                    for x in s.iter_mut() {
                        *x += start;
                    }
                }
                part.repeated_keys = Some(r);
            }
            // Copies of whole rows: equal rows have the same entity, so lie in one batch.
            let all: Vec<Vec<f64>> = b.columns.iter().map(|c| key_of(c, None).values).collect();
            let refs: Vec<&[f64]> = all.iter().map(|v| v.as_slice()).collect();
            let (mut r, _) = repeats(&refs, n, 20);
            for s in r.examples.iter_mut() {
                for x in s.iter_mut() {
                    *x += start;
                }
            }
            part.repeated_rows = Some(r);
        }
        part
    }

    /// What was found, at `level`: every row's checks, with the sample's for
    /// what one pass cannot give (its rows mapped to the file by `row_of`).
    pub fn result(&self, sample: &Examined, level: Level, row_of: &dyn Fn(usize) -> usize, times: &HashSet<String>) -> Examined {
        let total = self.total.rows;
        let mut issues: Vec<Issue> = Vec::new();
        for (name, t) in &self.total.codes {
            let Some(info) = self.cal.codes.get(name) else { continue };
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
            if !t.full {
                let counts: Vec<(String, usize)> = t.counts.iter().map(|(k, (n, _))| (k.clone(), *n)).collect();
                issues.extend(text_checks_from(name, &counts, |keep| t.rows_of(|k| keep(k))));
                continue;
            }
            // Too many values to keep each: still, numbers kept as text.
            let nt = &self.total.number_text[name];
            if nt.numbers as f64 >= nt.total as f64 * 0.95 && !nt.others.full {
                let bad: Vec<(&String, usize)> = nt.others.counts.iter().map(|(k, (n, _))| (k, *n)).collect();
                let others: Vec<&String> = bad.iter().take(5).map(|b| b.0).collect();
                issues.push(Issue::new(
                    "numbers-as-text",
                    if bad.is_empty() { 1 } else { 2 },
                    Some(name),
                    bad.iter().map(|b| b.1).sum(),
                    nt.others.rows_of(|_| true),
                    json!({ "others": others }),
                ));
            }
        }
        for (name, t) in &self.total.dates {
            let dtype = self.plan.roles.iter().find(|r| &r.name == name).map_or("DATE", |r| r.dtype.as_str());
            for (&d, (k, rows)) in &t.counts {
                issues.push(placeholder_issue(name, dtype, f64::from_bits(d), *k, rows.clone()));
            }
        }
        // From the sample: what one pass cannot give, said to be so.
        let from_sample = |i: &Issue| -> Issue {
            let mut i = i.clone();
            i.rows = i.rows.iter().map(|&r| row_of(r)).collect();
            i.p.insert("scope".into(), Value::String("sample".into()));
            i
        };
        for i in &sample.issues {
            if FROM_SAMPLE.contains(&i.kind) || (i.kind == "values" && i.reason() == Some("pair")) {
                issues.push(from_sample(i));
            }
            if !self.cal.contiguous && (i.kind == "repeated-keys" || i.kind == "repeated-rows") {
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
            checked: self.cal.cells.keys().cloned().collect(),
            grouping: s.grouping.clone(),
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
            repeated_keys: if self.cal.contiguous { self.total.repeated_keys.clone() } else { None },
            repeated_rows: if self.cal.contiguous { self.total.repeated_rows.clone() } else { None },
            by_column,
            by_group: vec![],
            group_labels: Default::default(),
        };
        let mut out = finish(analysis, bounds_together(issues), times);
        for i in out.issues.iter_mut().filter(|i| i.kind == "rows") {
            i.p.insert("scope".into(), Value::String("sample".into()));
        }
        out
    }
}

/// A value's reason, as `value_issues` names it (for tests).
pub fn reason_name(r: &Reason) -> &'static str {
    match r {
        Reason::Sign { .. } => "sign",
        _ if r.ratio().is_some() => "shift",
        Reason::Spike { .. } => "spike",
        Reason::Pair { .. } => "pair",
        _ => "far",
    }
}
