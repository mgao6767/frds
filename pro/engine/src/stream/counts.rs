//! The rules' part in the check of every row. A rule that one pass can serve
//! has a form here, beside its check of rows held at once (`rules.rs`): what
//! it counts in a batch of rows, how two batches' counts add up, and what it
//! tells once every row is in.
//!
//! As rows held at once share a `Context`, batches share what is worked out
//! of each once, whatever rules are on: codes for missing and placeholder
//! dates set aside (and counted), each column's count and sum, text counted
//! by value, each row's series, each entity's step between its dates. A rule
//! with nothing of its own to count tells from those; the others keep their
//! own counts, and only while they are on.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use indexmap::IndexMap;
use serde_json::json;

use super::tally::{at_end, merge_end, Dictionary, EndRows, Tally, KEPT};
use super::{Part, Shared, ORDER_ROWS};
use crate::cells::Input;
use crate::checks::{self, at_edge, number_text, off_scale_from, placeholder_issue, q, text_checks_from, Held, Issue, Order, Pair};
use crate::plan::{Column, Kind, Role};
use crate::stats::{is_integer, num_key, to_precision};

/// A batch of rows as rules see it: codes for missing and placeholder dates already set aside.
pub(crate) struct Seen<'a> {
    pub sh: &'a Shared,
    pub columns: &'a [Column],
    /// The file's row of the batch's first.
    pub start: usize,
    pub rows: usize,
    /// The columns whose values are scored.
    pub inputs: &'a [Input<'a>],
    pub time: Option<&'a [f64]>,
    /// Each row's series, where each series' rows are together.
    pub series: Option<&'a [u64]>,
    /// Whether each series' rows are together in the file (or the file is one series).
    pub together: bool,
    /// Whether, besides, time steps regularly.
    pub regular: bool,
    /// The usual step between its dates of each entity whose rows these are.
    pub steps: &'a [&'static str],
}

/// Every row's counts, as rules tell from them.
pub(crate) struct Totals<'a> {
    pub sh: &'a Shared,
    /// What batches share, added up.
    pub part: &'a Part,
    /// Each text column's values, by code.
    pub dicts: &'a IndexMap<String, Dictionary>,
    text: OnceLock<Vec<Issue>>,
}

impl<'a> Totals<'a> {
    pub fn new(sh: &'a Shared, part: &'a Part, dicts: &'a IndexMap<String, Dictionary>) -> Self {
        Totals { sh, part, dicts, text: OnceLock::new() }
    }

    /// What the text columns' values show: told by two rules, a column of padded codes not looked
    /// at for spellings.
    fn text(&self) -> &[Issue] {
        self.text.get_or_init(|| {
            let mut issues = Vec::new();
            for (name, t) in &self.part.texts {
                let Some(dict) = self.dicts.get(name) else { continue };
                let labels = &dict.labels;
                // Values never seen (counted 0) are left out; empty text is no value.
                let seen: Vec<usize> = (0..t.counts.len()).filter(|&c| t.counts[c] > 0 && !labels[c].is_empty()).collect();
                // Codes padded with zeros: only whether some lost their zeros.
                if checks::padded_length(seen.iter().map(|&c| (labels[c].as_str(), t.counts[c] as usize))).is_some() {
                    let counts: Vec<(String, usize)> = seen.iter().map(|&c| (labels[c].clone(), t.counts[c] as usize)).collect();
                    issues.extend(checks::zeros_lost(name, &counts, |keep| t.rows_of(|c| !labels[c].is_empty() && keep(&labels[c]))));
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
            issues
        })
    }
}

/// What rules tell once every row is in.
#[derive(Default)]
pub(crate) struct Out {
    pub issues: Vec<Issue>,
    /// The orders kept in every row, where they were counted.
    pub orders: Option<Vec<Pair>>,
    /// Kinds of issue told from every row: the same kind found in the rows read first is not told too.
    pub here: Vec<&'static str>,
}

/// A rule's part in the pass: what it counts in a batch, how a later batch's counts are added on,
/// and what it tells of every row. Telling leaves the counts as they are: they are told again at
/// another level, or with a rule turned off.
pub(crate) trait Counting: Default + Send + 'static {
    fn take(&mut self, _s: &Seen) {}
    fn merge(&mut self, _later: Self) {}
    fn tell(&self, t: &Totals, out: &mut Out);
}

/// A rule's counts, whatever they are: as the pass holds them.
pub(crate) trait Count: Send {
    fn take(&mut self, s: &Seen);
    fn merge(&mut self, later: Box<dyn Count>);
    fn tell(&self, t: &Totals, out: &mut Out);
    fn into_any(self: Box<Self>) -> Box<dyn Any>;
}

impl<T: Counting> Count for T {
    fn take(&mut self, s: &Seen) {
        Counting::take(self, s)
    }

    fn merge(&mut self, later: Box<dyn Count>) {
        if let Ok(later) = later.into_any().downcast::<T>() {
            Counting::merge(self, *later)
        }
    }

    fn tell(&self, t: &Totals, out: &mut Out) {
        Counting::tell(self, t, out)
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

/// A rule's counts, empty: what the registry names (`Rule::pass`).
pub(crate) fn count<T: Counting>() -> Box<dyn Count> {
    Box::new(T::default())
}

// --- Rules telling from what batches share -------------------------------------

/// Codes for missing, counted as they were set aside.
#[derive(Default)]
pub(crate) struct MissingCodes;

impl Counting for MissingCodes {
    fn tell(&self, t: &Totals, out: &mut Out) {
        for (name, tally) in &t.part.codes {
            let Some(info) = t.sh.cal.codes.get(name) else { continue };
            for (&s, (k, rows)) in &tally.counts {
                if *k < checks::FEWEST_CODES {
                    continue;
                }
                let s = f64::from_bits(s);
                out.issues.push(Issue::new("missing-code", 3, Some(name), *k, rows.clone(), json!({ "value": s, "low": info.low, "high": info.high })).when(format!("{} = {}", q(name), checks::num(s))));
            }
        }
    }
}

/// Columns holding one value, or mostly missing: from each column's counts.
#[derive(Default)]
pub(crate) struct Columns;

impl Counting for Columns {
    fn tell(&self, t: &Totals, out: &mut Out) {
        let total = t.part.rows;
        let mut mostly: Vec<(String, f64)> = Vec::new();
        for (name, s) in &t.part.numbers {
            if s.finite > 0 && s.min == s.max && s.finite as f64 >= total as f64 * 0.5 {
                out.issues.push(Issue::new("constant", 1, Some(name), s.finite, vec![], json!({ "value": s.min })));
            } else if s.missing as f64 >= total as f64 * 0.9 {
                mostly.push((name.clone(), s.missing as f64 / total as f64));
            }
        }
        if mostly.len() == 1 {
            let (name, share) = &mostly[0];
            out.issues.push(
                Issue::new("mostly-missing", 1, Some(name), crate::stats::round(share * total as f64) as usize, vec![], json!({ "share": share, "columns": [name] }))
                    .when(format!("{} IS NULL", q(name))),
            );
        } else if mostly.len() > 1 {
            let share = mostly.iter().map(|m| m.1).fold(f64::INFINITY, f64::min);
            let cols: Vec<&String> = mostly.iter().map(|m| &m.0).collect();
            out.issues.push(Issue::new("mostly-missing", 1, None, mostly.len(), vec![], json!({ "columns": cols, "share": share })));
        }
    }
}

/// Spellings, and numbers kept as text.
#[derive(Default)]
pub(crate) struct Spelling;

impl Counting for Spelling {
    fn tell(&self, t: &Totals, out: &mut Out) {
        out.issues.extend(t.text().iter().filter(|i| i.kind != "zeros-lost").cloned());
    }
}

/// Codes that lost their zeros: among categories, and among identifiers kept as text.
#[derive(Default)]
pub(crate) struct PaddedCodes;

impl Counting for PaddedCodes {
    fn tell(&self, t: &Totals, out: &mut Out) {
        out.issues.extend(t.text().iter().filter(|i| i.kind == "zeros-lost").cloned());
        // Identifiers: each distinct code once, from the file's dictionary (rows are not counted by code).
        for (name, dict) in t.dicts {
            if t.sh.role.get(name) != Some(&Role::Id) {
                continue;
            }
            let counts: Vec<(String, usize)> = dict.labels.iter().filter(|l| !l.is_empty()).map(|l| (l.clone(), 1)).collect();
            out.issues.extend(checks::zeros_lost(name, &counts, |_| vec![]));
        }
    }
}

/// Placeholder dates, counted as they were set aside.
#[derive(Default)]
pub(crate) struct PlaceholderDates;

impl Counting for PlaceholderDates {
    fn tell(&self, t: &Totals, out: &mut Out) {
        for (name, tally) in &t.part.dates {
            let dtype = t.sh.plan.roles.iter().find(|r| &r.name == name).map_or("DATE", |r| r.dtype.as_str());
            for (&d, (k, rows)) in &tally.counts {
                out.issues.push(placeholder_issue(name, dtype, f64::from_bits(d), *k, rows.clone()));
            }
        }
    }
}

// --- Rules with counts of their own --------------------------------------------

/// Values held at a bound: each continuous column's lowest and highest value, and the rows at each.
#[derive(Default)]
pub(crate) struct Bounds {
    ends: IndexMap<String, (Option<EndRows>, Option<EndRows>)>,
}

impl Counting for Bounds {
    fn take(&mut self, s: &Seen) {
        for c in s.columns.iter().filter(|c| s.sh.cal.continuous.contains(&c.name)) {
            let Some(v) = c.numbers() else { continue };
            // Nearly every value lies between the ends and changes neither: only one below (above)
            // an end, or at it, is taken to it.
            let (mut low, mut high): (Option<EndRows>, Option<EndRows>) = (None, None);
            for (i, &x) in v.iter().enumerate() {
                if !x.is_finite() {
                    continue;
                }
                if low.as_ref().is_none_or(|e| x < e.end.value || at_edge(x, e.end.value)) {
                    low = Some(at_end(low.take(), x, s.start + i, true));
                }
                if high.as_ref().is_none_or(|e| x > e.end.value || at_edge(x, e.end.value)) {
                    high = Some(at_end(high.take(), x, s.start + i, false));
                }
            }
            self.ends.insert(c.name.clone(), (low, high));
        }
    }

    fn merge(&mut self, later: Self) {
        for (name, (low, high)) in later.ends {
            let e = self.ends.entry(name).or_default();
            e.0 = merge_end(e.0.take(), low, true);
            e.1 = merge_end(e.1.take(), high, false);
        }
    }

    fn tell(&self, _t: &Totals, out: &mut Out) {
        for (name, (low, high)) in &self.ends {
            for (e, side) in [(low, "low"), (high, "high")] {
                let Some(e) = e else { continue };
                if e.end.count < 3 {
                    continue;
                }
                let edge = to_precision(e.end.value, 7);
                if edge == 0.0 {
                    continue;
                }
                out.issues.push(
                    Issue::new("at-bound", if is_integer(edge) { 1 } else { 2 }, Some(name), e.end.count, e.rows.clone(), json!({ "value": edge, "side": side }))
                        .when(format!("abs({} - ({})) <= {}", q(name), checks::num(edge), checks::num(edge.abs() * 1e-5))),
                );
            }
        }
    }
}

/// Answers off their scale: how often each column of codes holds each value.
#[derive(Default)]
pub(crate) struct Scales {
    values: IndexMap<String, Tally<u64>>,
}

impl Counting for Scales {
    fn take(&mut self, s: &Seen) {
        let used = |name: &str| !s.sh.settings.exclude.iter().any(|x| x == name);
        for c in s.columns.iter().filter(|c| used(&c.name) && s.sh.role.get(&c.name) == Some(&Role::Code)) {
            let Some(v) = c.numbers() else { continue };
            let t = self.values.entry(c.name.clone()).or_insert_with(|| Tally::new(2000, 10));
            for (i, &x) in v.iter().enumerate() {
                if x.is_finite() {
                    t.add(num_key(x), s.start + i);
                }
            }
        }
    }

    fn merge(&mut self, later: Self) {
        super::tally::merge_tallies(&mut self.values, later.values);
    }

    fn tell(&self, totals: &Totals, out: &mut Out) {
        for (name, t) in &self.values {
            if !t.full {
                let mut t = t.clone();
                // Set aside as codes for missing, but on too few rows to be one: answers like any other.
                for (&k, (n, rows)) in totals.part.codes.get(name).iter().flat_map(|c| &c.counts) {
                    if *n < checks::FEWEST_CODES {
                        t.counts.insert(k, (*n, rows.clone()));
                    }
                }
                let counts: Vec<(f64, usize)> = t.counts.iter().map(|(&k, (n, _))| (f64::from_bits(k), *n)).collect();
                out.issues.extend(off_scale_from(name, &counts, |vs| t.rows_of(|k| vs.contains(&f64::from_bits(*k)))));
            }
        }
    }
}

/// Orders between columns: each order the rows read first found, counted over every row.
#[derive(Default)]
pub(crate) struct Orders {
    /// In the calibration's order.
    found: Vec<Order>,
}

impl Counting for Orders {
    fn take(&mut self, s: &Seen) {
        let col = |name: &str| s.columns.iter().find(|c| c.name == name).and_then(|c| c.numbers());
        self.found = s
            .sh
            .cal
            .orders
            .iter()
            .map(|(lo, hi)| {
                let mut r = Order { lower: lo.clone(), upper: hi.clone(), ..Default::default() };
                if let (Some(l), Some(h)) = (col(lo), col(hi)) {
                    for (i, (&x, &y)) in l.iter().zip(h).enumerate() {
                        if x.is_finite() && y.is_finite() {
                            r.compared += 1;
                            if x > y {
                                r.broken += 1;
                                if r.rows.len() < ORDER_ROWS {
                                    r.rows.push(s.start + i);
                                }
                            }
                        }
                    }
                }
                r
            })
            .collect();
    }

    fn merge(&mut self, later: Self) {
        if self.found.is_empty() {
            self.found = later.found;
            return;
        }
        for (a, b) in self.found.iter_mut().zip(later.found) {
            a.compared += b.compared;
            a.broken += b.broken;
            let room = ORDER_ROWS.saturating_sub(a.rows.len());
            a.rows.extend(b.rows.into_iter().take(room));
        }
    }

    /// Those still kept in nearly every row: the rows breaking one, and the orders kept in all.
    fn tell(&self, t: &Totals, out: &mut Out) {
        if t.sh.cal.orders.is_empty() {
            return;
        }
        let kept: Vec<Order> = self.found.iter().filter(|r| r.compared >= 200 && r.broken as f64 <= r.compared as f64 * 0.005).cloned().collect();
        let (found, held) = checks::tell_orders(kept);
        out.issues.extend(found);
        out.orders = Some(held);
        out.here.push("order");
    }
}

/// Times running back within a series, in the file's own order.
#[derive(Default)]
pub(crate) struct TimeOrder {
    backwards: usize,
    /// The first few such rows.
    rows: Vec<usize>,
}

impl Counting for TimeOrder {
    fn take(&mut self, s: &Seen) {
        let (true, Some(tv)) = (s.together, s.time) else { return };
        let opts = &s.sh.settings.options;
        let span = if opts.time == s.sh.plan.shape.time { s.sh.plan.shape.span } else { None };
        if let Some(i) = checks::out_of_order_by("", tv, |a, b| s.series.is_none_or(|g| g[a] == g[b]), span) {
            self.backwards = i.count;
            self.rows = i.rows.iter().map(|r| s.start + r).collect();
        }
    }

    fn merge(&mut self, later: Self) {
        self.backwards += later.backwards;
        let room = 5usize.saturating_sub(self.rows.len());
        self.rows.extend(later.rows.into_iter().take(room));
    }

    fn tell(&self, t: &Totals, out: &mut Out) {
        let Some(time) = t.sh.settings.options.time.as_deref() else { return };
        if self.backwards > 0 && matches!(t.sh.plan.shape.kind, Kind::Panel | Kind::Series) {
            out.issues.push(Issue::new("out-of-order", 1, Some(time), self.backwards, self.rows.clone(), json!({})));
        }
    }
}

/// Entities at different frequencies, and a frequency that changes from some date on.
#[derive(Default)]
pub(crate) struct Frequency {
    /// How many entities step at each frequency.
    steps: HashMap<&'static str, usize>,
}

impl Counting for Frequency {
    fn take(&mut self, s: &Seen) {
        for step in s.steps {
            *self.steps.entry(step).or_insert(0) += 1;
        }
    }

    fn merge(&mut self, later: Self) {
        for (k, v) in later.steps {
            *self.steps.entry(k).or_insert(0) += v;
        }
    }

    fn tell(&self, t: &Totals, out: &mut Out) {
        let sh = t.sh;
        let Some(time) = sh.settings.options.time.as_deref() else { return };
        out.issues.extend(checks::mixed_frequencies(time, &self.steps, sh.plan.shape.entity.as_deref()));
        if !self.steps.is_empty() {
            out.here.push("mixed-frequencies");
        }
        if let Some(times) = &t.part.times {
            let span = sh.plan.shape.span;
            let mut d: Vec<f64> = times.iter().map(|&b| f64::from_bits(b)).filter(|x| span.is_none_or(|(a, b)| *x >= a && *x <= b)).collect();
            d.sort_by(|a, b| a.total_cmp(b));
            let dtype = sh.plan.roles.iter().find(|r| r.name == time).map_or("", |r| r.dtype.as_str());
            out.issues.extend(checks::frequency_change(time, dtype, &d));
        }
    }
}

/// Values held still from period to period, each series in time order (a series is within one
/// batch, or in parts if longer).
#[derive(Default)]
pub(crate) struct CarriedForward {
    held: IndexMap<String, Held>,
}

impl Counting for CarriedForward {
    fn take(&mut self, s: &Seen) {
        let (true, Some(tv)) = (s.regular, s.time) else { return };
        let opts = &s.sh.settings.options;
        let order = checks::series_order(s.rows, tv, s.series);
        for c in s.inputs.iter().filter(|c| Some(c.name) != opts.time.as_deref() && s.sh.role.get(c.name) == Some(&Role::Measure)) {
            self.held.entry(c.name.to_string()).or_default().add(c.values, &order, s.series, |r| s.start + r);
        }
    }

    fn merge(&mut self, later: Self) {
        for (k, h) in later.held {
            self.held.entry(k).or_default().merge(h);
        }
    }

    fn tell(&self, _t: &Totals, out: &mut Out) {
        for (name, h) in &self.held {
            out.issues.extend(h.issue(name));
        }
        if !self.held.is_empty() {
            out.here.push("carried-forward");
        }
    }
}
