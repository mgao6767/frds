//! Unusual values, cell by cell.
//!
//! Each value is measured against its column, and in a panel also against its
//! own entity (a firm's other months, say), as a robust distance: from the
//! median, in units of the median absolute deviation. A distance counts by
//! how far it goes beyond the column's own extremes (`stats::extremes`), so a
//! fat-tailed column's ordinary extremes score about 1. A sign the column
//! almost never has counts by how rare it is; and with rows in time order, a
//! jump away for one period that comes straight back counts against the
//! entity's usual change.

use std::collections::HashMap;

use serde::Serialize;

use crate::stats::{extremes, is_integer, median, quantile, sorted_finite};

pub struct Input<'a> {
    pub name: &'a str,
    pub values: &'a [f64],
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Reason {
    /// Far from the column's usual values.
    #[serde(rename = "column")]
    Column { median: f64, low: f64, high: f64 },
    /// Far from its own entity's usual values; `ratio` when it is about a power of ten off.
    #[serde(rename = "group")]
    Group { median: f64, low: f64, high: f64, ratio: Option<f64> },
    /// A sign the column almost never has; `share` of the column has it.
    #[serde(rename = "sign")]
    Sign { share: f64 },
    /// A jump away from its neighbours in time that comes straight back.
    #[serde(rename = "spike")]
    Spike { before: f64, after: f64, ratio: Option<f64> },
    /// Out of line with `other`, a column it usually moves with.
    #[serde(rename = "pair")]
    Pair { other: String, expected: f64 },
}

impl Reason {
    /// The reason as issues name it: `sign`, `shift` (about a power of ten off), `spike`, `pair`, or `far`.
    pub fn name(&self) -> &'static str {
        match self {
            Reason::Sign { .. } => "sign",
            _ if self.ratio().is_some() => "shift",
            Reason::Spike { .. } => "spike",
            Reason::Pair { .. } => "pair",
            _ => "far",
        }
    }

    pub fn ratio(&self) -> Option<f64> {
        match self {
            Reason::Group { ratio, .. } | Reason::Spike { ratio, .. } => *ratio,
            _ => None,
        }
    }

    /// How much a reason explains, to choose among a cell's: a change of units first.
    fn explains(&self) -> u8 {
        if self.ratio().is_some() {
            return 5;
        }
        match self {
            Reason::Sign { .. } => 4,
            Reason::Spike { .. } => 3,
            Reason::Pair { .. } => 2,
            Reason::Group { .. } => 1,
            Reason::Column { .. } => 0,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Finding {
    pub row: usize,
    pub column: String,
    pub value: f64,
    /// How unusual: about 1 is the column's own extremes.
    pub score: f64,
    pub reason: Reason,
}

/// The finding to keep for a cell, of two: the stronger score, with the
/// reason that explains most among those past the cut.
pub fn prefer(had: Option<Finding>, f: Finding) -> Finding {
    let Some(had) = had else { return f };
    let score = had.score.max(f.score);
    let (a, b) = (f.reason.explains(), had.reason.explains());
    let reason = if a > b || (a == b && f.score > had.score) { f.reason } else { had.reason };
    Finding { score, reason, ..had }
}

/// The power of ten (x10, x100, /100, ...) that brings `value` back among the
/// usual values, as `fits` judges, trying the smallest first; else None.
/// Whether a value is about `r` times `typical`: nearer that power of ten than the next, in log terms.
/// A value sixteen times its usual is not a hundred times it, whatever the spread allows.
pub fn near_power(value: f64, typical: f64, r: f64) -> bool {
    let q = (value / typical).abs();
    q.is_finite() && q > 0.0 && (q.log10() - r.log10()).abs() <= 0.5
}

pub fn unit_shift(value: f64, typical: f64, fits: impl Fn(f64) -> bool, amounts: bool, least: f64) -> Option<f64> {
    if !(typical != 0.0 && value != 0.0 && value.signum() == typical.signum()) {
        return None;
    }
    // Only for amounts (positive, or well away from zero): a return ten times
    // its usual size is a large return, not one in other units.
    if !amounts {
        return None;
    }
    // None ten thousand times smaller or more: such a value is practically zero.
    for p in [1i32, -1, 2, -2, 3, -3, 4, 5, 6] {
        let m = 10f64.powi(p.abs());
        if m < least {
            continue;
        }
        let r = 10f64.powi(p);
        if fits(value / r) {
            return Some(r);
        }
    }
    None
}

/// Whether a column counts things, by the words of its name: "count", "cnt",
/// "nobs", "dealers" and the like at once; "n", "num" or "number" only with
/// whole values from zero up. Words, not letters: "discount" is an amount.
pub fn is_count(name: &str, sorted: &[f64]) -> bool {
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = name.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if !ch.is_ascii_alphanumeric() {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            continue;
        }
        // A capital after a small letter or a digit starts a word: dealersQuotesCount.
        if ch.is_ascii_uppercase() && i > 0 && (chars[i - 1].is_ascii_lowercase() || chars[i - 1].is_ascii_digit()) && !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
        cur.push(ch.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    let strong = ["count", "counts", "cnt", "nobs", "dealers", "employees", "members", "visits", "quotes", "trades"];
    if words.iter().any(|w| strong.contains(&w.as_str())) {
        return true;
    }
    if !words.iter().any(|w| ["n", "num", "number", "no"].contains(&w.as_str())) {
        return false;
    }
    !sorted.is_empty() && sorted[0] >= 0.0 && sorted.iter().all(|&x| is_integer(x))
}

/// Whether `x` sits among its neighbours `a` and `b`: within a quarter (on a log scale) of them, or between.
pub fn fits_between(x: f64, a: f64, b: f64) -> bool {
    let (lo, hi) = (a.min(b), a.max(b));
    if x > 0.0 && lo > 0.0 {
        return x.ln() >= lo.ln() - 0.25 && x.ln() <= hi.ln() + 0.25;
    }
    let pad = (hi - lo).max((hi + lo).abs() * 0.1);
    x >= lo - pad && x <= hi + pad
}

/// A number's own key, every NaN alike.
fn key(x: f64) -> u64 {
    crate::stats::num_key(x)
}

/// Rows of each entity with at least `min` of them, from per-row entity codes (NaN for none), in order of first row.
pub fn group_rows(group: &[f64], min: usize) -> Vec<Vec<usize>> {
    let mut at: HashMap<u64, usize> = HashMap::new();
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (i, &k) in group.iter().enumerate() {
        if k.is_nan() {
            continue;
        }
        let j = *at.entry(key(k)).or_insert_with(|| {
            out.push(Vec::new());
            out.len() - 1
        });
        out[j].push(i);
    }
    out.retain(|g| g.len() >= min);
    out
}

/// What a column is judged by: its middle and spread, its habits, and the cut-offs of its three checks.
#[derive(Clone, Debug, Serialize, serde::Deserialize)]
pub struct ColumnCalib {
    pub med: f64,
    pub scale: f64,
    pub low: f64,
    pub high: f64,
    pub positive: bool,
    pub counted: bool,
    pub flagged: bool,
    /// The share of its values that are negative.
    pub share: f64,
    /// The extremes of the distances from the column's middle, from the entity's, and of spikes (NaN where not looked at).
    pub q: f64,
    pub qg: f64,
    pub qs: f64,
}

#[derive(Default)]
pub struct ScoreOptions<'a> {
    /// Cells scoring above this are returned (1: past the column's own extremes).
    pub floor: f64,
    /// Each entity's rows in time order, to look for one-period spikes.
    pub order: Option<&'a [Vec<usize>]>,
    /// Each column's calibration from rows looked at before: given, values are
    /// scored against it rather than these rows alone. Columns without one are left out.
    pub calib: Option<&'a HashMap<String, ColumnCalib>>,
    /// The time column, judged against the whole column only: an entity's
    /// dates span its life, however short, so are not compared with each other.
    pub time: Option<&'a str>,
}

/// Every cell scoring above `floor`, each with its strongest reason, the
/// columns checked, and each checked column's calibration from these rows
/// (or the one given).
pub fn score_cells(columns: &[Input], group: Option<&[f64]>, opts: &ScoreOptions) -> (Vec<Finding>, Vec<String>, Vec<(String, ColumnCalib)>) {
    let floor = opts.floor;
    let n = columns.first().map_or(0, |c| c.values.len());
    let groups = group.map(|g| group_rows(g, 3)).unwrap_or_default();
    let mut cells = Vec::new();
    let mut checked = Vec::new();
    let mut calibs = Vec::new();
    // Each column on its own, all at once; in column order, as one at a time would give them.
    use rayon::prelude::*;
    let per: Vec<_> = columns.par_iter().map(|input| score_column(input, &groups, opts, floor, n)).collect();
    for (found, calib) in per.into_iter().flatten() {
        checked.push(calib.0.clone());
        cells.extend(found);
        calibs.push(calib);
    }
    (cells, checked, calibs)
}

/// One column's findings and calibration, or None when it is not checked.
fn score_column(input: &Input, groups: &Vec<Vec<usize>>, opts: &ScoreOptions, floor: f64, n: usize) -> Option<(Vec<Finding>, (String, ColumnCalib))> {
    let Input { name, values: v } = input;
    let mut cells = Vec::new();
    let given = opts.calib.and_then(|c| c.get(*name));
    if opts.calib.is_some() && given.is_none() {
        return None;
    }
    let mut c = match given {
        Some(g) => g.clone(),
        None => {
            let sorted = sorted_finite(v.iter().copied());
            if sorted.len() < 10 || sorted[0] == sorted[sorted.len() - 1] {
                return None;
            }
            let med = median(&sorted);
            let dev = sorted_finite(sorted.iter().map(|x| (x - med).abs()));
            let positive = sorted[(sorted.len() as f64 * 0.001).floor() as usize] > 0.0;
            // Where the other sign is common but sizes stay well away from
            // zero, the sign is a flag (a price given as a bid/ask midpoint
            // is negative), and the size is what moves.
            let below = sorted.iter().position(|&x| x >= 0.0);
            let below_n = below.unwrap_or(sorted.len());
            let both = below.is_some_and(|b| b as f64 > sorted.len() as f64 * 0.001 && (b as f64) < sorted.len() as f64 * 0.999);
            let sizes = sorted_finite(sorted.iter().map(|x| x.abs()));
            let mut scale = median(&dev) * 1.4826;
            if scale == 0.0 || scale.is_nan() {
                scale = (quantile(&sorted, 0.95) - quantile(&sorted, 0.05)) / 3.29;
            }
            if scale == 0.0 || scale.is_nan() {
                scale = 1.0;
            }
            ColumnCalib {
                med,
                scale,
                low: quantile(&sorted, 0.01),
                high: quantile(&sorted, 0.99),
                positive,
                counted: is_count(name, &sorted),
                flagged: !positive && both && quantile(&sizes, 0.01) > 0.05 * median(&sizes),
                share: below_n as f64 / sorted.len() as f64,
                q: f64::NAN,
                qg: f64::NAN,
                qs: f64::NAN,
            }
        }
    };
    let mut best: HashMap<usize, Finding> = HashMap::new();
    let mut order_seen: Vec<usize> = Vec::new();
    let mut consider = |f: Finding| {
        if !(f.score > floor) {
            return;
        }
        let row = f.row;
        let had = best.remove(&row);
        if had.is_none() {
            order_seen.push(row);
        }
        best.insert(row, prefer(had, f));
    };
    let ColumnCalib { med, scale, low, high, positive, counted, flagged, .. } = c;
    let size = |x: f64| if flagged { x.abs() } else { x };

    // Each value's neighbours in time order within its entity, when rows have an order.
    let (prev_v, next_v) = match opts.order {
        Some(order) if !order.is_empty() => {
            let mut p = vec![f64::NAN; n];
            let mut q = vec![f64::NAN; n];
            for g in order {
                let idx: Vec<usize> = g.iter().copied().filter(|&i| v[i].is_finite()).collect();
                for k in 0..idx.len() {
                    if k > 0 {
                        p[idx[k]] = v[idx[k - 1]];
                    }
                    if k + 1 < idx.len() {
                        q[idx[k]] = v[idx[k + 1]];
                    }
                }
            }
            (Some(p), Some(q))
        }
        _ => (None, None),
    };
    // In a series, a value close to both its neighbours, next to how far it
    // is from the middle it is compared with, is part of a stretch the
    // entity went through, not a value out of place.
    let in_stretch = |i: usize, middle: f64| -> bool {
        let (Some(pv), Some(nv)) = (&prev_v, &next_v) else { return false };
        let x = size(v[i]);
        let far = (x - size(middle)).abs();
        let (p, q2) = (size(pv[i]), size(nv[i]));
        if p.is_nan() && q2.is_nan() {
            return false;
        }
        (p.is_nan() || (x - p).abs() < 0.25 * far) && (q2.is_nan() || (x - q2).abs() < 0.25 * far)
    };

    // Against the whole column.
    let d: Vec<f64> = v.iter().map(|x| (x - med).abs() / scale).collect();
    let q = if given.is_some() { c.q } else { extremes(&d) };
    c.q = q;
    for i in 0..n {
        if d[i] / q > floor && !in_stretch(i, med) {
            consider(Finding { row: i, column: name.to_string(), value: v[i], score: d[i] / q, reason: Reason::Column { median: med, low, high } });
        }
    }

    // Against its own entity.
    if !groups.is_empty() && opts.time != Some(name) {
        let mut w = vec![f64::NAN; n];
        let mut gm = vec![0.0; n];
        let mut glo = vec![0.0; n];
        let mut ghi = vec![0.0; n];
        let mut gsc = vec![0.0; n];
        // Each entity's values in order, to see whether a change of units left a gap.
        let mut gof = vec![usize::MAX; n];
        // The usual size for a change of units, from the quartiles of the
        // values' sizes: still the entity's own while up to a quarter of its
        // values are in other units. None (NaN) for an entity whose values
        // cross zero: a quantity passing through zero spans every size.
        let mut rlo = vec![f64::NAN; n];
        let mut rhi = vec![f64::NAN; n];
        let mut sorted_of: Vec<Vec<f64>> = Vec::with_capacity(groups.len());
        for g in groups {
            let xs = sorted_finite(g.iter().map(|&i| v[i]));
            if xs.len() < 3 {
                continue;
            }
            let m = median(&xs);
            let mad = crate::stats::median_of(xs.iter().map(|x| (x - m).abs()));
            // An entity's own spread, but never far below the column's.
            let sc = (mad * 1.4826).max(scale * 0.05);
            let (lo, hi) = (quantile(&xs, 0.1), quantile(&xs, 0.9));
            // Sizes, for an entity all one sign; as far out as the 10th and 90th percentiles of a log-normal one with these quartiles.
            let one_sign = xs[0] > 0.0 || xs[xs.len() - 1] < 0.0;
            // Sizes in order without sorting again: the values themselves, or, all below zero, reversed and turned positive.
            let sizes = if !one_sign { Vec::new() } else if xs[0] > 0.0 { xs.clone() } else { xs.iter().rev().map(|x| -x).collect() };
            let (rl, rh) = if one_sign {
                let (sm, q1, q3) = (median(&sizes), quantile(&sizes, 0.25), quantile(&sizes, 0.75));
                (sm * (q1 / sm).powf(1.9), sm * (q3 / sm).powf(1.9))
            } else {
                (f64::NAN, f64::NAN)
            };
            for &i in g {
                w[i] = (v[i] - m).abs() / sc;
                gm[i] = m;
                glo[i] = lo;
                ghi[i] = hi;
                gsc[i] = sc;
                gof[i] = sorted_of.len();
                rlo[i] = rl;
                rhi[i] = rh;
            }
            sorted_of.push(sizes);
        }
        // Values in another unit sit apart from the entity's own: hardly any
        // between its usual range and them. A tail that rises smoothly that
        // far, as a spread does in a crisis, is a large value, not a unit.
        // Sizes are compared, so an entity of negative amounts is read as one of positive ones.
        let gap = |i: usize| -> bool {
            let Some(xs) = sorted_of.get(gof[i]).filter(|s| !s.is_empty()) else { return false };
            let x = v[i].abs();
            let (a, b) = if x > rhi[i] { (rhi[i], x) } else { (x, rlo[i]) };
            if !(a > 0.0 && b > a * 4.0) {
                return false;
            }
            let (from, to) = (a * 2.0, b / 2.0);
            let between = xs.partition_point(|&x| x < to) - xs.partition_point(|&x| x <= from);
            between * 100 <= xs.len()
        };
        // Back among its entity's values, and, in a series, among its
        // neighbours: a value far off for good is not a change of units.
        let fits_group = |i: usize, x: f64| -> bool {
            (x - gm[i]).abs() <= 2.5 * gsc[i]
                && match (&prev_v, &next_v) {
                    // One neighbour is enough: the other may be the next value of a stretch in the same units.
                    (Some(pv), Some(nv)) => (pv[i].is_nan() && nv[i].is_nan()) || (!pv[i].is_nan() && fits_between(x, pv[i], pv[i])) || (!nv[i].is_nan() && fits_between(x, nv[i], nv[i])),
                    _ => true,
                }
        };
        let qg = if given.is_some() && c.qg.is_finite() { c.qg } else { extremes(&w) };
        c.qg = qg;
        for i in 0..n {
            if !(w[i] / qg > floor) {
                continue;
            }
            let amounts = !counted && (glo[i] > 0.0 || gm[i].abs() >= 2.0 * gsc[i]);
            // Not by a power of ten the entity's own values come near spanning.
            let least = if rlo[i] > 0.0 { 10.0 * rhi[i] / rlo[i] } else { 1.0 };
            // A run of values off together is a level the entity moved to, told
            // once elsewhere; unless it is the entity's usual level in other
            // units, apart from all its values, as a stretch recorded in cents.
            let ratio = if in_stretch(i, gm[i]) {
                // Strong evidence only: a hundred times or more (cents, thousands), with a wide empty band.
                let wide = v[i].abs() >= rhi[i] * 32.0 || v[i].abs() * 32.0 <= rlo[i];
                let Some(r) = unit_shift(v[i], gm[i], |x| (x - gm[i]).abs() <= 2.5 * gsc[i], amounts, least.max(100.0)).filter(|r| wide && (r.log10().abs() >= 2.0) && gap(i)) else { continue };
                Some(r)
            } else {
                unit_shift(v[i], gm[i], |x| fits_group(i, x), amounts, least).filter(|&r| gap(i) && near_power(v[i], gm[i], r))
            };
            consider(Finding { row: i, column: name.to_string(), value: v[i], score: w[i] / qg, reason: Reason::Group { median: gm[i], low: glo[i], high: ghi[i], ratio } });
        }
    }

    // A jump that comes straight back, in time order within each entity, in
    // units of the entity's usual change from one period to the next. A
    // column of positive amounts is read on a log scale.
    if let Some(order) = opts.order.filter(|o| !o.is_empty() && opts.time != Some(name)) {
        let logs = positive || flagged;
        let u: Vec<f64> = if logs { v.iter().map(|&x| if x != 0.0 && (!positive || x > 0.0) { x.abs().ln() } else { f64::NAN }).collect() } else { v.to_vec() };
        let mut s = vec![f64::NAN; n];
        let mut before = vec![0.0; n];
        let mut after = vec![0.0; n];
        // A series crossing zero: its usual size (median, and quartiles), to read a change of units
        // at a spike against, as neighbours near zero would make any value look a hundred times theirs.
        let mut size_at: Vec<Option<(f64, f64, f64)>> = vec![None; n];
        // Each series' median, to hold a change of units at a spike against.
        let mut med_at = vec![f64::NAN; n];
        for g in order {
            let idx: Vec<usize> = g.iter().copied().filter(|&i| u[i].is_finite()).collect();
            if idx.len() < 5 {
                continue;
            }
            let vals: Vec<f64> = g.iter().map(|&i| v[i]).filter(|x| x.is_finite()).collect();
            let m = crate::stats::median_of(vals.iter().copied());
            for &i in &idx {
                med_at[i] = m;
            }
            let one_sign = vals.iter().all(|&x| x > 0.0) || vals.iter().all(|&x| x < 0.0);
            if !one_sign {
                let sizes = sorted_finite(vals.iter().map(|x| x.abs()).filter(|&x| x > 0.0));
                if sizes.len() >= 5 {
                    let s = (median(&sizes), quantile(&sizes, 0.25), quantile(&sizes, 0.75));
                    for &i in &idx {
                        size_at[i] = Some(s);
                    }
                }
            }
            let step = crate::stats::median_of((1..idx.len()).map(|k| (u[idx[k]] - u[idx[k - 1]]).abs()));
            let typical = (step * 1.4826).max(if logs { 0.005 } else { scale * 0.01 });
            for k in 1..idx.len() - 1 {
                let (p, x, q2) = (u[idx[k - 1]], u[idx[k]], u[idx[k + 1]]);
                s[idx[k]] = ((x - (p + q2) / 2.0).abs() - (p - q2).abs()).max(0.0) / typical;
                before[idx[k]] = v[idx[k - 1]];
                after[idx[k]] = v[idx[k + 1]];
            }
        }
        let qs = if given.is_some() && c.qs.is_finite() { c.qs } else { extremes(&s) };
        c.qs = qs;
        for i in 0..n {
            if !(s[i] / qs > floor) {
                continue;
            }
            let (b, a) = (before[i], after[i]);
            let amounts = !counted && ((b > 0.0 && a > 0.0) || ((b + a) / 2.0).abs() >= 2.0 * (b - a).abs());
            let ratio = match size_at[i] {
                // Its size a power of ten off the series' usual size, landing among the usual sizes, and well past their spread.
                Some((sm, q1, q3)) => {
                    let least = if q1 > 0.0 { 10.0 * (q3 / q1).powf(1.9) } else { f64::INFINITY };
                    unit_shift(v[i].abs(), sm, |x| fits_between(x, q1, q3), !counted, least).filter(|&r| near_power(v[i], sm, r))
                }
                // Against its neighbours, and its series' usual too: neighbours themselves far low make any value look large.
                None => unit_shift(v[i], (b + a) / 2.0, |x| fits_between(x, b, a), amounts, 1.0).filter(|&r| near_power(v[i], (b + a) / 2.0, r) && (med_at[i].is_nan() || near_power(v[i], med_at[i], r))),
            };
            consider(Finding { row: i, column: name.to_string(), value: v[i], score: s[i] / qs, reason: Reason::Spike { before: b, after: a, ratio } });
        }
    }

    // A sign the column almost never has.
    let share = c.share;
    if share > 0.0 && share < 0.001 {
        for i in 0..n {
            if v[i] < 0.0 {
                consider(Finding { row: i, column: name.to_string(), value: v[i], score: 1.0 - share.log10(), reason: Reason::Sign { share } });
            }
        }
    }
    // In the order first found, as a JavaScript Map keeps them.
    for row in order_seen {
        if let Some(f) = best.remove(&row) {
            cells.push(f);
        }
    }
    Some((cells, (name.to_string(), c)))

}

