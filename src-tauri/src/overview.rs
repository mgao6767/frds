//! A dataset at a glance: what each column holds and how its values are
//! spread, what is missing and where, which columns move together, and, for
//! rows that are an entity at a time, how the entities cover the periods.
//!
//! Nothing here runs until someone asks for a file's overview. Then up to
//! 200,000 rows (a setting) are read (every row of a smaller file; otherwise blocks
//! spread across the file, so one sorted by firm is not judged on its first
//! few), and each column, each pair of columns and each candidate key is
//! worked out on all of the computer's processors. What comes from those
//! rows says so; the grid's own statistics remain the exact ones.
//!
//! The panel's figures come from a second read, of the two key columns
//! only, through the whole file: a few numbers are kept per entity and per
//! period, so memory grows with the entities, not the rows.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use rayon::prelude::*;
use serde::Serialize;

use crate::columns::{numeric, Columns, Values};
use crate::engine::{Column, DatasetInfo, Engine};
use crate::error::{Error, Result};
use crate::stats::Stamp;

/// Rows read for an overview, and values (fewer rows of a wide file).
/// Values read at once for each row a sample may hold (see `Settings::overview_rows`): fewer rows of a very wide file.
const VALUES_A_ROW: u64 = 100;
/// Bars of a histogram.
const BINS: usize = 30;
/// Columns whose correlations are worked out, and whose missing values are compared.
/// Different values counted in a column when every row is read: past these, "more than".
const MOST_NUMBERS: usize = 100_000;
const MOST_WORDS: usize = 10_000;
/// Different values counted at once over all columns, numbers and texts, so a wide file's
/// counting stays within a few hundred megabytes: each column counts its share, at least 1,000.
const ALL_NUMBERS: usize = 4_000_000;
const ALL_WORDS: usize = 1_000_000;
const MOST_RELATED: usize = 40;
const MOST_PATTERN_COLUMNS: usize = 64;
/// Entities followed in a panel; past this the rest are counted, not followed.
const MOST_ENTITIES: usize = 5_000_000;

/// What a column holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A measurement.
    Number,
    /// Two values.
    Flag,
    /// A handful of values, as numbers or as text.
    Category,
    /// Dates, or years or months written as numbers.
    Time,
    /// Picks out an entity or a row.
    Id,
    Text,
}

/// How a column writes time.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Form {
    /// Days since 1970-01-01.
    Date,
    /// Seconds since then.
    Stamp,
    /// 1999.
    Year,
    /// 199912.
    Month,
    /// 19991231.
    Day,
}

fn civil(days: i64) -> (i32, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    ((yoe + era * 400 + i64::from(m <= 2)) as i32, m as u32, d as u32)
}

pub(crate) fn time_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["year", "date", "time", "period", "month", "qtr", "quarter", "yyyymm"].iter().any(|h| n.contains(h)) || matches!(n.as_str(), "yr" | "fy" | "t" | "ym" | "yq")
}

fn id_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["permno", "permco", "gvkey", "cusip", "ticker", "isin", "sedol", "fundno", "stkcd", "symbol", "secid", "wficn"].iter().any(|h| n.contains(h))
        || matches!(n.as_str(), "id" | "tic" | "cik" | "code" | "firm" | "fund" | "stock" | "bank" | "country" | "iso" | "iso3" | "state" | "fips" | "rssd" | "lei")
        || n.ends_with("_id")
        || n.ends_with("id") && n.len() <= 8
}

impl Form {
    /// How a column of numbers writes time, if it does.
    pub fn of(name: &str, dtype: &str, values: &[f64]) -> Option<Form> {
        let t = dtype.to_ascii_uppercase();
        if t == "DATE" {
            return Some(Form::Date);
        }
        if t.starts_with("TIMESTAMP") {
            return Some(Form::Stamp);
        }
        if t == "BOOLEAN" {
            return None;
        }
        let mut seen = 0usize;
        let (mut year, mut month, mut day) = (true, true, true);
        for &x in values.iter().filter(|x| !x.is_nan()) {
            if x.fract() != 0.0 || !(1800.0..=22_001_231.0).contains(&x) {
                return None;
            }
            seen += 1;
            let v = x as i64;
            year &= (1800..=2200).contains(&v);
            month &= (180_001..=220_012).contains(&v) && (1..=12).contains(&(v % 100));
            day &= (18_000_101..=22_001_231).contains(&v) && (1..=12).contains(&(v / 100 % 100)) && (1..=31).contains(&(v % 100));
            if !(year || month || day) {
                return None;
            }
        }
        if seen == 0 {
            return None;
        }
        // A year is only four digits: its name must say so too.
        if year && time_name(name) {
            Some(Form::Year)
        } else if month {
            Some(Form::Month)
        } else if day {
            Some(Form::Day)
        } else {
            None
        }
    }

    /// Year, month and day of a value.
    fn parts(self, x: f64) -> Option<(i32, u32, u32)> {
        if !x.is_finite() {
            return None;
        }
        Some(match self {
            Form::Date => civil(x.floor() as i64),
            Form::Stamp => civil((x / 86_400.0).floor() as i64),
            Form::Year => (x as i32, 1, 1),
            Form::Month => ((x as i64 / 100) as i32, (x as i64 % 100) as u32, 1),
            Form::Day => ((x as i64 / 10_000) as i32, (x as i64 / 100 % 100) as u32, (x as i64 % 100) as u32),
        })
    }

    /// The month a value falls in, counted from year 0.
    fn month(self, x: f64) -> Option<i32> {
        self.parts(x).map(|(y, m, _)| y * 12 + m as i32 - 1)
    }

    pub(crate) fn say(self, x: f64) -> String {
        match (self, self.parts(x)) {
            (_, None) => String::new(),
            (Form::Year, Some((y, ..))) => format!("{y}"),
            (Form::Month, Some((y, m, _))) => format!("{y}-{m:02}"),
            (_, Some((y, m, d))) => format!("{y}-{m:02}-{d:02}"),
        }
    }
}

/// Counts over equal steps from `lo` to `hi`, and the values outside.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Hist {
    pub lo: f64,
    pub hi: f64,
    pub counts: Vec<u32>,
    pub below: u32,
    pub above: u32,
}

impl Hist {
    fn put(&mut self, x: f64) {
        if x < self.lo {
            self.below += 1;
        } else if x > self.hi {
            self.above += 1;
        } else {
            let width = (self.hi - self.lo) / self.counts.len() as f64;
            let i = if width > 0.0 { (((x - self.lo) / width) as usize).min(self.counts.len() - 1) } else { 0 };
            self.counts[i] += 1;
        }
    }

    /// The same steps, nothing counted yet.
    fn emptied(&self) -> Hist {
        Hist { lo: self.lo, hi: self.hi, counts: vec![0; self.counts.len()], below: 0, above: 0 }
    }
}

fn hist(values: impl Iterator<Item = f64>, lo: f64, hi: f64, bins: usize) -> Hist {
    let mut h = Hist { lo, hi, counts: vec![0; bins.max(1)], below: 0, above: 0 };
    let width = (hi - lo) / h.counts.len() as f64;
    for x in values {
        if x < lo {
            h.below += 1;
        } else if x > hi {
            h.above += 1;
        } else {
            let i = if width > 0.0 { (((x - lo) / width) as usize).min(h.counts.len() - 1) } else { 0 };
            h.counts[i] += 1;
        }
    }
    h
}

/// A value of a sorted slice at `p` of the way through.
fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let at = p * (sorted.len() - 1) as f64;
    let (i, f) = (at.floor() as usize, at.fract());
    if i + 1 < sorted.len() {
        sorted[i] + (sorted[i + 1] - sorted[i]) * f
    } else {
        sorted[i]
    }
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Num {
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub sd: f64,
    pub skew: Option<f64>,
    /// Beyond a normal distribution's.
    pub kurtosis: Option<f64>,
    /// The 1st, 5th, 25th, 50th, 75th, 95th and 99th percentiles.
    pub q: [f64; 7],
    pub zeros: usize,
    pub negatives: usize,
    /// Neither a number nor missing: infinities.
    pub infinite: usize,
    pub whole: bool,
    /// Below and above the box plot's whiskers (1.5 times the middle half's width past it).
    pub low: usize,
    pub high: usize,
    /// At the smallest and at the largest value.
    pub at_min: usize,
    pub at_max: usize,
    pub hist: Hist,
    /// Of the values' base-10 logarithms, for positive values spread over orders of magnitude.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log: Option<Hist>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Span {
    pub form: Form,
    pub first: String,
    pub last: String,
    /// "year" or "month", `step` of them to a bar, the first beginning at `start`
    /// (a year, or a month counted from year 0).
    pub by: &'static str,
    pub step: i32,
    pub start: i32,
    pub counts: Vec<u32>,
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Words {
    pub shortest: usize,
    pub longest: usize,
    /// Values that read as numbers.
    pub numbers: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Col {
    pub name: String,
    pub dtype: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub kind: Kind,
    /// Rows with a value, and without (blank text counts as without).
    pub n: usize,
    pub missing: usize,
    /// Different values among the rows read; `distinct_more` if there are more than counted.
    pub distinct: usize,
    pub distinct_more: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num: Option<Num>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time: Option<Span>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<Words>,
    /// The most common values and how many rows hold each.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub top: Vec<(String, usize)>,
}

/// Rows read from a file: numbers (NaN for missing) or text per column.
pub struct Sample {
    pub rows: usize,
    pub columns: Vec<Values>,
    /// "whole", "blocks" spread across the file, or its "first" rows.
    pub how: &'static str,
}

fn blank(s: &Option<String>) -> bool {
    s.as_deref().is_none_or(|s| s.trim().is_empty())
}

fn missing_at(v: &Values, i: usize) -> bool {
    match v {
        Values::Numbers(n) => n[i].is_nan(),
        Values::Texts(t) => blank(&t[i]),
        Values::Coded(c, _) => c[i] == u32::MAX,
    }
}

fn hash_of(s: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// A value as a key: equal values, equal keys. None for missing.
fn key_at(v: &Values, i: usize) -> Option<u64> {
    match v {
        Values::Numbers(n) => (!n[i].is_nan()).then(|| (n[i] + 0.0).to_bits()),
        Values::Texts(t) => (!blank(&t[i])).then(|| hash_of(t[i].as_deref().unwrap_or(""))),
        Values::Coded(..) => None,
    }
}

fn say_number(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

/// How many bars a span of months gets, and what each covers.
fn buckets(first: i32, last: i32, most: usize) -> (&'static str, i32, i32, usize) {
    let months = (last - first + 1).max(1);
    if months <= 36 {
        return ("month", 1, first, months as usize);
    }
    let (y0, y1) = (first.div_euclid(12), last.div_euclid(12));
    let step = ((y1 - y0 + 1) as usize).div_ceil(most).max(1) as i32;
    ("year", step, y0, ((y1 - y0) / step + 1) as usize)
}

fn bucket_of(month: i32, by: &str, step: i32, start: i32) -> usize {
    (if by == "month" { month - start } else { (month.div_euclid(12) - start) / step }).max(0) as usize
}

fn number_column(c: &Column, v: &[f64]) -> Col {
    let mut finite: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    let missing = v.iter().filter(|x| x.is_nan()).count();
    let n = v.len() - missing;
    finite.sort_by(f64::total_cmp);
    // Different values and how often each comes, while they are few.
    let mut counts: HashMap<u64, usize> = HashMap::new();
    let mut more = false;
    for &x in &finite {
        if counts.len() > 10_000 {
            more = true;
            break;
        }
        *counts.entry((x + 0.0).to_bits()).or_default() += 1;
    }
    let distinct = if more { finite.windows(2).filter(|w| w[0] != w[1]).count() + 1 } else { counts.len() };
    let mut col = Col { name: c.name.clone(), dtype: c.dtype.clone(), label: c.label.clone(), kind: Kind::Number, n, missing, distinct, distinct_more: false, num: None, time: None, text: None, top: Vec::new() };
    if finite.is_empty() {
        return col;
    }
    let whole = finite.iter().all(|x| x.fract() == 0.0);
    let form = Form::of(&c.name, &c.dtype, v);
    let boolean = c.dtype.eq_ignore_ascii_case("BOOLEAN");
    col.kind = if form.is_some() {
        Kind::Time
    } else if boolean || whole && distinct <= 2 {
        Kind::Flag
    } else if whole && id_name(&c.name) {
        Kind::Id
    } else if whole && distinct <= 20 {
        Kind::Category
    } else {
        Kind::Number
    };
    if !more && distinct <= 50 {
        let mut top: Vec<(f64, usize)> = counts.iter().map(|(&b, &k)| (f64::from_bits(b), k)).collect();
        top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.total_cmp(&b.0)));
        col.top = top.into_iter().take(12).map(|(x, k)| (if boolean { (x != 0.0).to_string() } else { say_number(x) }, k)).collect();
    }
    let (min, max) = (finite[0], finite[finite.len() - 1]);
    if let Some(form) = form {
        if let (Some(a), Some(b)) = (form.month(min), form.month(max)) {
            let (by, step, start, bars) = buckets(a, b, 60);
            let mut counts = vec![0u32; bars];
            for m in finite.iter().filter_map(|&x| form.month(x)) {
                if let Some(k) = counts.get_mut(bucket_of(m, by, step, start)) {
                    *k += 1;
                }
            }
            col.time = Some(Span { form, first: form.say(min), last: form.say(max), by, step, start, counts });
        }
        return col;
    }
    let k = finite.len() as f64;
    let mean = finite.iter().sum::<f64>() / k;
    let (mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0);
    for &x in &finite {
        let d = x - mean;
        m2 += d * d;
        m3 += d * d * d;
        m4 += d * d * d * d;
    }
    let var = m2 / k;
    let sd = if finite.len() > 1 { (m2 / (k - 1.0)).sqrt() } else { 0.0 };
    let shaped = var > 0.0 && finite.len() >= 8;
    let q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99].map(|p| quantile(&finite, p));
    let iqr = q[4] - q[2];
    let (fence_lo, fence_hi) = (q[2] - 1.5 * iqr, q[4] + 1.5 * iqr);
    // The histogram leaves the far tails to two marks at its ends, so the bulk has a shape.
    let (mut lo, mut hi) = (min.max(q[2] - 3.0 * iqr), max.min(q[4] + 3.0 * iqr));
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        (lo, hi) = (q[0], q[6]);
    }
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        (lo, hi) = (min, max);
    }
    let bins = if whole && hi - lo < BINS as f64 { (hi - lo) as usize + 1 } else { BINS };
    let spread = min > 0.0 && max / min >= 1000.0 && shaped && m3 / k / var.powf(1.5) > 2.0;
    col.num = Some(Num {
        min,
        max,
        mean,
        sd,
        skew: shaped.then(|| m3 / k / var.powf(1.5)),
        kurtosis: if shaped { Some(m4 / k / (var * var) - 3.0) } else { None },
        q,
        zeros: finite.iter().filter(|&&x| x == 0.0).count(),
        negatives: finite.iter().filter(|&&x| x < 0.0).count(),
        infinite: n - finite.len(),
        whole,
        low: if iqr > 0.0 { finite.partition_point(|&x| x < fence_lo) } else { 0 },
        high: if iqr > 0.0 { finite.len() - finite.partition_point(|&x| x <= fence_hi) } else { 0 },
        at_min: finite.partition_point(|&x| x <= min),
        at_max: finite.len() - finite.partition_point(|&x| x < max),
        hist: hist(finite.iter().copied(), lo, hi, bins),
        log: spread.then(|| hist(finite.iter().map(|x| x.log10()), min.log10(), max.log10(), BINS)),
    });
    col
}

fn text_column(c: &Column, v: &[Option<String>]) -> Col {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let mut words = Words { shortest: usize::MAX, ..Words::default() };
    let mut n = 0;
    for s in v.iter().filter(|s| !blank(s)).filter_map(|s| s.as_deref()) {
        n += 1;
        *counts.entry(s).or_default() += 1;
        let len = s.chars().count();
        words.shortest = words.shortest.min(len);
        words.longest = words.longest.max(len);
        words.numbers += usize::from(s.trim().parse::<f64>().is_ok());
    }
    if n == 0 {
        words.shortest = 0;
    }
    let distinct = counts.len();
    let mut top: Vec<(&str, usize)> = counts.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let kind = if distinct <= 2 && n > 2 {
        Kind::Flag
    } else if distinct <= 50 && distinct * 2 <= n.max(1) {
        Kind::Category
    } else if id_name(&c.name) || distinct * 10 >= n * 9 && words.longest <= 40 {
        Kind::Id
    } else {
        Kind::Text
    };
    Col {
        name: c.name.clone(),
        dtype: c.dtype.clone(),
        label: c.label.clone(),
        kind,
        n,
        missing: v.len() - n,
        distinct,
        distinct_more: false,
        num: None,
        time: None,
        text: Some(words),
        top: top.into_iter().take(12).map(|(s, k)| (s.chars().take(60).collect(), k)).collect(),
    }
}

/// Rows that share their missing columns.
#[derive(Clone, Debug, Serialize)]
pub struct Pattern {
    /// The columns missing, as places among the file's columns.
    pub columns: Vec<usize>,
    pub rows: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Related {
    /// The columns compared, as places among the file's columns.
    pub columns: Vec<usize>,
    /// Row by row, a correlation for each pair of them; none where too few rows hold both.
    pub pearson: Vec<Option<f32>>,
    /// Of the values' ranks.
    pub spearman: Vec<Option<f32>>,
    /// Columns left out for want of room.
    pub more: usize,
}

/// The share of each column's values missing in each stretch of time.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Absent {
    pub by: &'static str,
    pub step: i32,
    pub start: i32,
    /// Rows in each stretch.
    pub rows: Vec<u32>,
    pub columns: Vec<usize>,
    pub share: Vec<Vec<Option<f32>>>,
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Keys {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time: Option<String>,
    /// Rows read whose key another row has too.
    pub repeated: usize,
    /// Whether frds chose them, not the person.
    pub guessed: bool,
    /// No entity, and no time comes twice: the rows are one series over time.
    pub series: bool,
}

/// Something about the file worth a look, most telling first.
#[derive(Clone, Debug, Serialize)]
pub struct Note {
    pub kind: &'static str,
    pub columns: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip)]
    weight: u8,
}

fn note(kind: &'static str, weight: u8, columns: &[&str], value: Option<f64>, text: Option<String>) -> Note {
    Note { kind, columns: columns.iter().map(|s| s.to_string()).collect(), value, text, weight }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Overview {
    pub rows: u64,
    /// Rows read, and how: "whole", "blocks" or "first".
    pub read: usize,
    pub how: &'static str,
    /// After every row of a long file was read: the rows that percentiles, counts of different
    /// values, correlations of ranks and copied rows still come from. 0 when they are of all rows.
    pub sampled: usize,
    pub columns: Vec<Col>,
    /// Among the rows read: cells missing, rows with none missing, rows that repeat another.
    pub missing_cells: usize,
    pub complete_rows: usize,
    pub repeated_rows: usize,
    pub patterns: Vec<Pattern>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub related: Option<Related>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub absent: Option<Absent>,
    pub keys: Keys,
    pub notes: Vec<Note>,
}

/// Each value's place in order among a column's values, ties sharing the middle place; NaN stays.
fn ranks(v: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..v.len()).filter(|&i| v[i].is_finite()).collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut out = vec![f64::NAN; v.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && v[order[j + 1]] == v[order[i]] {
            j += 1;
        }
        let r = (i + j) as f64 / 2.0;
        for &k in &order[i..=j] {
            out[k] = r;
        }
        i = j + 1;
    }
    out
}

/// Pearson's correlation over the rows where both are finite; none for fewer than 10 or a constant.
fn correlation(a: &[f64], b: &[f64]) -> Option<f32> {
    let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        if x.is_finite() && y.is_finite() {
            n += 1.0;
            sa += x;
            sb += y;
            saa += x * x;
            sbb += y * y;
            sab += x * y;
        }
    }
    let (va, vb) = (saa - sa * sa / n, sbb - sb * sb / n);
    (n >= 10.0 && va > 0.0 && vb > 0.0).then(|| ((sab - sa * sb / n) / (va * vb).sqrt()).clamp(-1.0, 1.0) as f32).filter(|r| r.is_finite())
}

fn related(cols: &[Col], sample: &Sample) -> Option<Related> {
    let all: Vec<usize> = (0..cols.len()).filter(|&i| cols[i].kind == Kind::Number && cols[i].num.as_ref().is_some_and(|n| n.sd > 0.0) && cols[i].n >= 10).collect();
    let picked: Vec<usize> = all.iter().copied().take(MOST_RELATED).collect();
    if picked.len() < 2 {
        return None;
    }
    let values: Vec<&[f64]> = picked
        .iter()
        .map(|&i| match &sample.columns[i] {
            Values::Numbers(v) => v.as_slice(),
            _ => &[],
        })
        .collect();
    let ranked: Vec<Vec<f64>> = values.par_iter().map(|v| ranks(v)).collect();
    let k = picked.len();
    let pairs: Vec<(usize, usize)> = (0..k).flat_map(|a| (a + 1..k).map(move |b| (a, b))).collect();
    let found: Vec<(Option<f32>, Option<f32>)> = pairs.par_iter().map(|&(a, b)| (correlation(values[a], values[b]), correlation(&ranked[a], &ranked[b]))).collect();
    let (mut pearson, mut spearman) = (vec![Some(1.0); k * k], vec![Some(1.0); k * k]);
    for (&(a, b), (p, s)) in pairs.iter().zip(found) {
        (pearson[a * k + b], pearson[b * k + a]) = (p, p);
        (spearman[a * k + b], spearman[b * k + a]) = (s, s);
    }
    Some(Related { columns: picked, pearson, spearman, more: all.len() - k })
}

/// Rows whose key (one column, or two) another row has too.
fn repeats(sample: &Sample, a: usize, b: Option<usize>) -> usize {
    let mut seen: HashSet<(u64, u64)> = HashSet::with_capacity(sample.rows);
    let mut keyed = 0;
    for i in 0..sample.rows {
        let Some(x) = key_at(&sample.columns[a], i) else { continue };
        let y = match b {
            Some(b) => match key_at(&sample.columns[b], i) {
                Some(y) => y,
                None => continue,
            },
            None => 0,
        };
        keyed += 1;
        seen.insert((x, y));
    }
    keyed - seen.len()
}

/// The columns that say which entity a row is of and when, if the rows look like that.
fn keys(cols: &[Col], sample: &Sample, id: Option<&str>, time: Option<&str>) -> Keys {
    let place = |name: &str| cols.iter().position(|c| c.name == name);
    let asked = id.is_some() || time.is_some();
    let time_at = match time {
        Some(t) => place(t),
        None if asked => None,
        None => (0..cols.len()).filter(|&i| cols[i].kind == Kind::Time && cols[i].missing * 2 < sample.rows.max(1)).max_by_key(|&i| {
            (u8::from(time_name(&cols[i].name)) * 2 + u8::from(cols[i].dtype.eq_ignore_ascii_case("DATE")), std::cmp::Reverse(i))
        }),
    };
    let few = sample.rows / 100;
    // Times that never repeat are a time series: no entity to look for.
    let series = id.is_none() && time_at.is_some_and(|t| repeats(sample, t, None) <= few);
    let id_at = match id {
        Some(i) => place(i),
        None if asked || series => None,
        None => {
            // An entity comes in several rows, and with the time it picks out one.
            let candidates: Vec<usize> = (0..cols.len())
                .filter(|&i| Some(i) != time_at && matches!(cols[i].kind, Kind::Id | Kind::Category | Kind::Text) || cols[i].kind == Kind::Number && cols[i].num.as_ref().is_some_and(|n| n.whole && n.min >= 0.0))
                .filter(|&i| Some(i) != time_at && cols[i].distinct >= 2 && cols[i].missing * 10 < sample.rows.max(1))
                .take(MOST_RELATED)
                .collect();
            let fit: Vec<(usize, usize)> = candidates.par_iter().map(|&i| (i, repeats(sample, i, time_at))).filter(|&(_, r)| r <= few).collect();
            fit.iter()
                .filter(|&&(i, _)| time_at.is_some() || cols[i].kind == Kind::Id)
                .min_by_key(|&&(i, _)| (!id_name(&cols[i].name), cols[i].kind != Kind::Id, i))
                .map(|&(i, _)| i)
        }
    };
    let repeated = match (id_at, time_at) {
        (Some(i), t) => repeats(sample, i, t),
        (None, Some(t)) if series => repeats(sample, t, None),
        _ => 0,
    };
    Keys { id: id_at.map(|i| cols[i].name.clone()), time: time_at.map(|i| cols[i].name.clone()), repeated, guessed: !asked, series }
}

fn absent(cols: &[Col], sample: &Sample, time: Option<&str>) -> Option<Absent> {
    let t = cols.iter().position(|c| Some(c.name.as_str()) == time)?;
    let form = cols[t].time.as_ref()?.form;
    let Values::Numbers(when) = &sample.columns[t] else { return None };
    let months: Vec<Option<i32>> = when.iter().map(|&x| form.month(x)).collect();
    let (first, last) = (months.iter().flatten().min().copied()?, months.iter().flatten().max().copied()?);
    let (by, step, start, bars) = buckets(first, last, 40);
    if bars < 2 {
        return None;
    }
    let at: Vec<Option<usize>> = months.iter().map(|m| m.map(|m| bucket_of(m, by, step, start).min(bars - 1))).collect();
    let mut rows = vec![0u32; bars];
    for &b in at.iter().flatten() {
        rows[b] += 1;
    }
    let mut picked: Vec<(usize, Vec<Option<f32>>, f32)> = (0..cols.len())
        .into_par_iter()
        .filter(|&i| i != t && cols[i].missing > 0 && cols[i].n > 0)
        .map(|i| {
            let mut gone = vec![0u32; bars];
            for (r, &b) in at.iter().enumerate() {
                if let Some(b) = b {
                    gone[b] += u32::from(missing_at(&sample.columns[i], r));
                }
            }
            let share: Vec<Option<f32>> = gone.iter().zip(&rows).map(|(&g, &n)| if n > 0 { Some(g as f32 / n as f32) } else { None }).collect();
            let (lo, hi) = share.iter().flatten().fold((1f32, 0f32), |(lo, hi), &s| (lo.min(s), hi.max(s)));
            (i, share, hi - lo)
        })
        .filter(|(_, _, range)| *range >= 0.2)
        .collect();
    if picked.is_empty() {
        return None;
    }
    picked.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    picked.truncate(MOST_RELATED);
    picked.sort_by_key(|p| p.0);
    Some(Absent { by, step, start, rows, columns: picked.iter().map(|p| p.0).collect(), share: picked.into_iter().map(|p| p.1).collect() })
}

/// How a stretch of time is written: a year, or a month.
fn say_bucket(by: &str, step: i32, start: i32, k: usize) -> String {
    if by == "month" {
        let m = start + k as i32;
        format!("{}-{:02}", m.div_euclid(12), m.rem_euclid(12) + 1)
    } else {
        format!("{}", start + k as i32 * step)
    }
}

fn notes(o: &Overview) -> Vec<Note> {
    let mut out = Vec::new();
    let read = o.read.max(1) as f64;
    for c in &o.columns {
        let name = c.name.as_str();
        if c.n == 0 {
            out.push(note("empty", 9, &[name], None, None));
            continue;
        }
        if c.distinct == 1 {
            out.push(note("constant", 8, &[name], None, c.top.first().map(|t| t.0.clone())));
            continue;
        }
        let gone = c.missing as f64 / read;
        if gone >= 0.5 {
            out.push(note("mostlyMissing", 6, &[name], Some(gone), None));
        }
        if let Some(w) = &c.text {
            if w.numbers * 20 >= c.n * 19 && c.kind != Kind::Flag {
                out.push(note("numbersAsText", 6, &[name], None, None));
            }
        }
        if let Some(t) = &c.time {
            if matches!(t.form, Form::Month | Form::Day) {
                out.push(note("dateAsNumber", 3, &[name], None, Some(if t.form == Form::Day { "YYYYMMDD" } else { "YYYYMM" }.into())));
            }
        }
        let Some(n) = c.num.as_ref().filter(|_| c.kind == Kind::Number) else { continue };
        let k = c.n as f64;
        // Many values at both ends of a column of many values: cut off there.
        let (lo, hi) = (n.at_min as f64 / k, n.at_max as f64 / k);
        if c.distinct > 100 && lo >= 0.004 && hi >= 0.004 && lo <= 0.06 && hi <= 0.06 && n.at_min >= 5 && n.at_max >= 5 {
            out.push(note("piledBoth", 6, &[name], Some(lo.min(hi)), None));
        } else if c.distinct > 100 && hi >= 0.02 && n.at_max >= 5 {
            out.push(note("piledHigh", 4, &[name], Some(hi), Some(say_number(n.max))));
        } else if c.distinct > 100 && lo >= 0.02 && n.at_min >= 5 && n.min != 0.0 {
            out.push(note("piledLow", 4, &[name], Some(lo), Some(say_number(n.min))));
        }
        let zeros = n.zeros as f64 / k;
        if zeros >= 0.5 {
            out.push(note("mostlyZero", 4, &[name], Some(zeros), None));
        }
        let outside = (n.low + n.high) as f64 / k;
        if n.kurtosis.is_some_and(|x| x > 20.0) && outside >= 0.01 {
            out.push(note("heavyTails", 5, &[name], Some(outside), None));
        } else if let Some(s) = n.skew.filter(|s| s.abs() >= 3.0) {
            out.push(note(if s > 0.0 { "skewedRight" } else { "skewedLeft" }, 3, &[name], Some(s), None));
        }
        if n.infinite > 0 {
            out.push(note("infinite", 7, &[name], Some(n.infinite as f64), None));
        }
    }
    if let Some(r) = &o.related {
        let k = r.columns.len();
        let mut pairs: Vec<(usize, usize, f32)> = (0..k).flat_map(|a| (a + 1..k).map(move |b| (a, b))).filter_map(|(a, b)| r.pearson[a * k + b].map(|p| (a, b, p))).filter(|p| p.2.abs() >= 0.95).collect();
        pairs.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
        for (a, b, p) in pairs.into_iter().take(6) {
            let names = [o.columns[r.columns[a]].name.as_str(), o.columns[r.columns[b]].name.as_str()];
            out.push(note(if p.abs() >= 0.999 { "sameAs" } else { "movesWith" }, if p.abs() >= 0.999 { 7 } else { 4 }, &names, Some(p as f64), None));
        }
    }
    if let Some(a) = &o.absent {
        for (&i, share) in a.columns.iter().zip(&a.share) {
            let known: Vec<(usize, f32)> = share.iter().enumerate().filter_map(|(k, s)| s.map(|s| (k, s))).collect();
            // Nothing for a stretch at the start, then values: the column begins there.
            let began = known.iter().position(|&(_, s)| s < 0.5);
            if let Some(b) = began.filter(|&b| b >= 2 && known[..b].iter().all(|&(_, s)| s >= 0.95) && known[b..].iter().all(|&(_, s)| s < 0.9)) {
                out.push(note("startsAt", 5, &[o.columns[i].name.as_str()], None, Some(say_bucket(a.by, a.step, a.start, known[b].0))));
                continue;
            }
            let ended = known.iter().rposition(|&(_, s)| s < 0.5);
            if let Some(e) = ended.filter(|&e| e + 2 < known.len() && known[e + 1..].iter().all(|&(_, s)| s >= 0.95) && known[..=e].iter().all(|&(_, s)| s < 0.9)) {
                out.push(note("endsAt", 5, &[o.columns[i].name.as_str()], None, Some(say_bucket(a.by, a.step, a.start, known[e].0))));
            }
        }
    }
    let key: Vec<&str> = [o.keys.id.as_deref(), o.keys.time.as_deref()].into_iter().flatten().collect();
    if o.keys.id.is_some() || o.keys.series {
        if o.keys.repeated > 0 {
            out.push(note("keyRepeats", 8, &key, Some(o.keys.repeated as f64), None));
        } else {
            out.push(note("keyUnique", 2, &key, None, None));
        }
    }
    if o.repeated_rows > 0 {
        out.push(note("rowsRepeat", 7, &[], Some(o.repeated_rows as f64), None));
    }
    out.sort_by_key(|n| std::cmp::Reverse(n.weight));
    out
}

/// What the rows read say of the file.
pub fn analyse(info: &DatasetInfo, sample: &Sample, id: Option<&str>, time: Option<&str>) -> Overview {
    let cols: Vec<Col> = info
        .columns
        .par_iter()
        .zip(sample.columns.par_iter())
        .map(|(c, v)| match v {
            Values::Numbers(n) => number_column(c, n),
            Values::Texts(t) => text_column(c, t),
            Values::Coded(..) => text_column(c, &[]),
        })
        .collect();
    // Which columns each row lacks, among those that lack the most.
    let mut lacking: Vec<usize> = (0..cols.len()).filter(|&i| cols[i].missing > 0).collect();
    lacking.sort_by_key(|&i| (std::cmp::Reverse(cols[i].missing), i));
    lacking.truncate(MOST_PATTERN_COLUMNS);
    lacking.sort_unstable();
    let rows: Vec<(u64, u64)> = (0..sample.rows)
        .into_par_iter()
        .map(|r| {
            let mask = lacking.iter().enumerate().fold(0u64, |m, (bit, &i)| m | u64::from(missing_at(&sample.columns[i], r)) << bit);
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for v in &sample.columns {
                key_at(v, r).hash(&mut h);
            }
            (mask, h.finish())
        })
        .collect();
    let mut by_mask: HashMap<u64, usize> = HashMap::new();
    let mut seen: HashSet<u64> = HashSet::with_capacity(rows.len());
    for &(mask, h) in &rows {
        *by_mask.entry(mask).or_default() += 1;
        seen.insert(h);
    }
    let any_missing: usize = cols.iter().filter(|c| c.missing > 0).count();
    // Rows complete in the columns compared are complete in all, unless more columns lack values than are compared.
    let complete_rows = if any_missing > lacking.len() {
        (0..sample.rows).into_par_iter().filter(|&r| sample.columns.iter().all(|v| !missing_at(v, r))).count()
    } else {
        by_mask.get(&0).copied().unwrap_or(0)
    };
    let mut patterns: Vec<Pattern> = by_mask
        .into_iter()
        .filter(|&(m, _)| m != 0)
        .map(|(m, rows)| Pattern { columns: lacking.iter().enumerate().filter(|&(bit, _)| m >> bit & 1 == 1).map(|(_, &i)| i).collect(), rows })
        .collect();
    patterns.sort_by(|a, b| b.rows.cmp(&a.rows).then(a.columns.cmp(&b.columns)));
    patterns.truncate(10);
    let keys = keys(&cols, sample, id, time);
    let mut o = Overview {
        rows: info.row_count,
        read: sample.rows,
        how: sample.how,
        sampled: 0,
        missing_cells: cols.iter().map(|c| c.missing).sum(),
        complete_rows,
        repeated_rows: sample.rows - seen.len(),
        patterns,
        related: related(&cols, sample),
        absent: absent(&cols, sample, keys.time.as_deref()),
        keys,
        columns: cols,
        notes: Vec::new(),
    };
    o.notes = notes(&o);
    o
}

fn join(parts: Vec<Columns>) -> Vec<Values> {
    let mut out: Vec<Values> = Vec::new();
    for (k, part) in parts.into_iter().enumerate() {
        for (j, (_, v)) in part.columns.into_iter().enumerate() {
            let v = match v {
                Values::Coded(c, l) => Values::Texts(c.iter().map(|&x| l.get(x as usize).cloned()).collect()),
                v => v,
            };
            if k == 0 {
                out.push(v);
            } else {
                match (&mut out[j], v) {
                    (Values::Numbers(a), Values::Numbers(b)) => a.extend(b),
                    (Values::Texts(a), Values::Texts(b)) => a.extend(b),
                    _ => {}
                }
            }
        }
    }
    out
}

fn read(engine: &Engine, path: &Path, info: &DatasetInfo, most: u64) -> Result<Sample> {
    let names: Vec<String> = info.columns.iter().map(|c| c.name.clone()).collect();
    if names.is_empty() {
        return Ok(Sample { rows: 0, columns: Vec::new(), how: "whole" });
    }
    let total = info.row_count;
    let want = most.min(most.saturating_mul(VALUES_A_ROW) / names.len() as u64).max(1000);
    let mut starts = vec![(0u64, want)];
    let mut how = if total <= want && !info.counting { "whole" } else { "first" };
    // Blocks spread across a longer file, if it finds rows without reading up to them.
    if total as f64 > want as f64 * 1.5 && !info.counting && engine.read_columns(path, &names[..1], total / 2, 1, true).is_ok() {
        let blocks: u64 = if info.large { 8 } else { 16 };
        let per = want / blocks;
        starts = (0..blocks).map(|k| (k * (total - per) / (blocks - 1), per)).collect();
        how = "blocks";
    }
    let mut parts = Vec::new();
    for &(offset, limit) in &starts {
        parts.push(engine.read_columns(path, &names, offset, limit, offset > 0 && info.large)?);
    }
    let columns = join(parts);
    let rows = columns.first().map_or(0, Values::len);
    Ok(Sample { rows, columns, how: if how == "first" && (rows as u64) >= total { "whole" } else { how } })
}

type Kept = HashMap<(PathBuf, String), (Stamp, Arc<serde_json::Value>)>;
/// Overviews and panels worked out this session, by file and keys asked for, while the file is as it was.
static KEPT: LazyLock<Mutex<Kept>> = LazyLock::new(Mutex::default);

fn kept(path: &Path, what: String, work: impl FnOnce() -> Result<serde_json::Value>) -> Result<Arc<serde_json::Value>> {
    let stamp = Stamp::of(path);
    let key = (path.to_path_buf(), what);
    if let (Some(s), Some((was, v))) = (stamp, KEPT.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key)) {
        if *was == s {
            return Ok(v.clone());
        }
    }
    let v = Arc::new(work()?);
    if let Some(s) = stamp {
        let mut k = KEPT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if k.len() >= 24 {
            k.clear();
        }
        k.insert(key, (s, v.clone()));
    }
    Ok(v)
}

/// What is counted of a column while every row of a file is read.
#[derive(Default)]
struct Tally {
    n: u64,
    missing: u64,
    finite: u64,
    infinite: u64,
    zeros: u64,
    negatives: u64,
    range: Option<(f64, f64)>,
    at_min: u64,
    at_max: u64,
    /// Sums of the first four powers of each value less `shift`, the mean of the rows read first.
    shift: f64,
    sums: [f64; 4],
    fences: Option<(f64, f64)>,
    low: u64,
    high: u64,
    hist: Option<Hist>,
    log: Option<Hist>,
    form: Option<Form>,
    months: BTreeMap<i32, u64>,
    /// Rows by value, which counts the different values too; given up past `most` values
    /// (a share of `ALL_NUMBERS` or `ALL_WORDS`), when `over` says there are more than were counted.
    numbers: Option<HashMap<u64, u64>>,
    words: Option<HashMap<String, u64>>,
    over: bool,
    /// Different values counted before giving up.
    most: usize,
    /// Rows without a value in each stretch of time.
    gone: Vec<u32>,
}

impl Tally {
    /// A column's tally, laid out by what the rows read first said of it.
    fn of(c: &Col, bars: usize) -> Tally {
        let mut t = Tally { gone: vec![0; bars], form: c.time.as_ref().map(|s| s.form), ..Tally::default() };
        if let Some(n) = &c.num {
            t.shift = n.mean;
            let iqr = n.q[4] - n.q[2];
            t.fences = (iqr > 0.0).then(|| (n.q[2] - 1.5 * iqr, n.q[4] + 1.5 * iqr));
            t.hist = Some(n.hist.emptied());
            t.log = n.log.as_ref().map(Hist::emptied);
        }
        if c.text.is_some() {
            t.words = Some(HashMap::new());
        } else if c.num.is_some() || !c.top.is_empty() {
            t.numbers = Some(HashMap::new());
        }
        t
    }

    /// Some rows of the column: their values, which are missing, and the stretch of time each row is in.
    fn add(&mut self, v: &Values, missing: &[bool], at: &[Option<usize>]) {
        for (r, _) in missing.iter().enumerate().filter(|(_, &m)| m) {
            self.missing += 1;
            if let Some(&Some(b)) = at.get(r) {
                self.gone[b] += 1;
            }
        }
        self.n += missing.iter().filter(|&&m| !m).count() as u64;
        match v {
            Values::Numbers(xs) => {
                for &x in xs {
                    if x.is_nan() {
                        continue;
                    }
                    if !x.is_finite() {
                        self.infinite += 1;
                        continue;
                    }
                    self.finite += 1;
                    self.zeros += u64::from(x == 0.0);
                    self.negatives += u64::from(x < 0.0);
                    match self.range {
                        None => {
                            self.range = Some((x, x));
                            (self.at_min, self.at_max) = (1, 1);
                        }
                        Some((lo, hi)) => {
                            if x < lo {
                                self.at_min = 1;
                            } else if x == lo {
                                self.at_min += 1;
                            }
                            if x > hi {
                                self.at_max = 1;
                            } else if x == hi {
                                self.at_max += 1;
                            }
                            self.range = Some((lo.min(x), hi.max(x)));
                        }
                    }
                    let d = x - self.shift;
                    self.sums[0] += d;
                    self.sums[1] += d * d;
                    self.sums[2] += d * d * d;
                    self.sums[3] += d * d * d * d;
                    if let Some((lo, hi)) = self.fences {
                        self.low += u64::from(x < lo);
                        self.high += u64::from(x > hi);
                    }
                    if let Some(h) = &mut self.hist {
                        h.put(x);
                    }
                    if let Some(h) = self.log.as_mut().filter(|_| x > 0.0) {
                        h.put(x.log10());
                    }
                    if let Some(m) = self.form.and_then(|f| f.month(x)) {
                        *self.months.entry(m).or_default() += 1;
                    }
                    if let Some(map) = &mut self.numbers {
                        *map.entry((x + 0.0).to_bits()).or_default() += 1;
                        if map.len() > self.most {
                            (self.numbers, self.over) = (None, true);
                        }
                    }
                }
            }
            Values::Texts(t) => {
                if let Some(map) = &mut self.words {
                    for s in t.iter().filter(|s| !blank(s)).filter_map(|s| s.as_deref()) {
                        *map.entry(s.to_string()).or_default() += 1;
                    }
                    if map.len() > self.most {
                        (self.words, self.over) = (None, true);
                    }
                }
            }
            Values::Coded(codes, labels) => {
                if let Some(map) = &mut self.words {
                    let mut k = vec![0u64; labels.len()];
                    for &c in codes {
                        if let Some(x) = k.get_mut(c as usize) {
                            *x += 1;
                        }
                    }
                    for (label, k) in labels.iter().zip(k).filter(|(l, k)| *k > 0 && !l.trim().is_empty()) {
                        *map.entry(label.clone()).or_default() += k;
                    }
                    if map.len() > self.most {
                        (self.words, self.over) = (None, true);
                    }
                }
            }
        }
    }
}

/// Every row of a long file read through once, a part at a time on all processors, to put exact
/// figures in place of those of the rows read first: what is missing and where, each column's
/// range, mean, spread, shape, histogram and common values, and the correlations. Percentiles,
/// counts of different values, correlations of ranks and copied rows stay as they were, which
/// `sampled` says. The histograms keep the steps the first rows gave them.
fn every_row(engine: &Arc<Engine>, path: &Path, info: &DatasetInfo, o: &mut Overview) -> Result<()> {
    let names: Vec<String> = info.columns.iter().map(|c| c.name.clone()).collect();
    if names.is_empty() {
        return Ok(());
    }
    // Stretches of time as the time column's own bars lay them out.
    let when = o.keys.time.as_deref().and_then(|t| o.columns.iter().position(|c| c.name == t)).and_then(|i| o.columns[i].time.as_ref().map(|s| (i, s.form, s.by, s.step, s.start, s.counts.len())));
    let bars = when.map_or(0, |w| w.5);
    let mut tallies: Vec<Tally> = o.columns.iter().map(|c| Tally::of(c, bars)).collect();
    let (numbers, words) = (tallies.iter().filter(|t| t.numbers.is_some()).count(), tallies.iter().filter(|t| t.words.is_some()).count());
    let share = |all: usize, n: usize, most: usize| (all / n.max(1)).clamp(1_000, most);
    for t in &mut tallies {
        t.most = if t.words.is_some() { share(ALL_WORDS, words, MOST_WORDS) } else { share(ALL_NUMBERS, numbers, MOST_NUMBERS) };
    }
    let mut lacking: Vec<usize> = (0..o.columns.len()).filter(|&i| o.columns[i].missing > 0).collect();
    lacking.sort_by_key(|&i| (std::cmp::Reverse(o.columns[i].missing), i));
    lacking.truncate(MOST_PATTERN_COLUMNS);
    lacking.sort_unstable();
    let picked: Vec<usize> = o.related.as_ref().map(|r| r.columns.clone()).unwrap_or_default();
    let shifts: Vec<f64> = picked.iter().map(|&i| o.columns[i].num.as_ref().map_or(0.0, |n| n.mean)).collect();
    let k = picked.len();
    let pairs: Vec<(usize, usize)> = (0..k).flat_map(|a| (a + 1..k).map(move |b| (a, b))).collect();
    // For each pair, over the rows where both are finite: how many, and the sums of each, their squares and their product.
    let mut sums = vec![[0f64; 6]; pairs.len()];
    let mut by_mask: HashMap<u64, usize> = HashMap::new();
    let mut complete = 0usize;
    let mut rows_by = vec![0u32; bars];
    let mut read = 0u64;
    let chunk = (4_000_000 / names.len() as u64).clamp(10_000, 500_000);
    let scan = engine.scan_columns(path, &names, chunk, true)?;
    while let Some(part) = scan.next()? {
        let rows = part.rows;
        let cols: Vec<Values> = part.columns.into_iter().map(|(_, v)| v).collect();
        if cols.len() != tallies.len() {
            return Err(Error::Other("the file's columns changed while it was read".into()));
        }
        let flags: Vec<Vec<bool>> = cols
            .par_iter()
            .map(|v| match v {
                Values::Numbers(n) => n.iter().map(|x| x.is_nan()).collect(),
                Values::Texts(t) => t.iter().map(blank).collect(),
                Values::Coded(c, l) => {
                    let empty: Vec<bool> = l.iter().map(|s| s.trim().is_empty()).collect();
                    c.iter().map(|&x| empty.get(x as usize).copied().unwrap_or(true)).collect()
                }
            })
            .collect();
        let at: Vec<Option<usize>> = match when {
            Some((i, form, by, step, start, bars)) => match &cols[i] {
                Values::Numbers(t) => t.iter().map(|&x| form.month(x).map(|m| bucket_of(m, by, step, start).min(bars - 1))).collect(),
                _ => Vec::new(),
            },
            None => Vec::new(),
        };
        for &b in at.iter().flatten() {
            rows_by[b] += 1;
        }
        tallies.par_iter_mut().zip(cols.par_iter()).zip(flags.par_iter()).for_each(|((t, v), f)| t.add(v, f, &at));
        let masks: Vec<(u64, bool)> = (0..rows)
            .into_par_iter()
            .map(|r| (lacking.iter().enumerate().fold(0u64, |m, (bit, &i)| m | u64::from(flags[i][r]) << bit), flags.iter().all(|f| !f[r])))
            .collect();
        for (m, all) in masks {
            if m != 0 {
                *by_mask.entry(m).or_default() += 1;
            }
            complete += usize::from(all);
        }
        let found: Vec<[f64; 6]> = pairs
            .par_iter()
            .map(|&(a, b)| {
                let mut s = [0f64; 6];
                if let (Values::Numbers(x), Values::Numbers(y)) = (&cols[picked[a]], &cols[picked[b]]) {
                    for (&x, &y) in x.iter().zip(y) {
                        if x.is_finite() && y.is_finite() {
                            let (x, y) = (x - shifts[a], y - shifts[b]);
                            s[0] += 1.0;
                            s[1] += x;
                            s[2] += y;
                            s[3] += x * x;
                            s[4] += y * y;
                            s[5] += x * y;
                        }
                    }
                }
                s
            })
            .collect();
        for (total, part) in sums.iter_mut().zip(found) {
            for (t, p) in total.iter_mut().zip(part) {
                *t += p;
            }
        }
        read += rows as u64;
    }

    let gone: Vec<Vec<u32>> = tallies.iter().map(|t| t.gone.clone()).collect();
    for ((c, t), column) in o.columns.iter_mut().zip(tallies).zip(&info.columns) {
        c.n = t.n as usize;
        c.missing = t.missing as usize;
        if let (Some(n), Some((min, max)), true) = (c.num.as_mut(), t.range, t.finite > 0) {
            let k = t.finite as f64;
            let [s1, s2, s3, s4] = t.sums;
            let m2 = s2 - s1 * s1 / k;
            let m3 = s3 - 3.0 * s1 * s2 / k + 2.0 * s1.powi(3) / (k * k);
            let m4 = s4 - 4.0 * s1 * s3 / k + 6.0 * s1 * s1 * s2 / (k * k) - 3.0 * s1.powi(4) / (k * k * k);
            let var = m2 / k;
            let shaped = var > 0.0 && t.finite >= 8;
            (n.min, n.max, n.mean) = (min, max, t.shift + s1 / k);
            n.sd = if t.finite > 1 { (m2.max(0.0) / (k - 1.0)).sqrt() } else { 0.0 };
            n.skew = shaped.then(|| m3 / k / var.powf(1.5));
            n.kurtosis = if shaped { Some(m4 / k / (var * var) - 3.0) } else { None };
            (n.zeros, n.negatives, n.infinite) = (t.zeros as usize, t.negatives as usize, t.infinite as usize);
            (n.low, n.high, n.at_min, n.at_max) = (t.low as usize, t.high as usize, t.at_min as usize, t.at_max as usize);
            if let Some(h) = t.hist {
                n.hist = h;
            }
            if n.log.is_some() {
                n.log = t.log;
            }
        }
        if let (Some(span), Some((min, max))) = (c.time.as_mut(), t.range) {
            (span.first, span.last) = (span.form.say(min), span.form.say(max));
            if let (Some((&a, _)), Some((&b, _))) = (t.months.first_key_value(), t.months.last_key_value()) {
                let (by, step, start, bars) = buckets(a, b, 60);
                let mut counts = vec![0u32; bars];
                for (&m, &k) in &t.months {
                    counts[bucket_of(m, by, step, start).min(bars - 1)] += k as u32;
                }
                (span.by, span.step, span.start, span.counts) = (by, step, start, counts);
            }
        }
        if t.over {
            (c.distinct, c.distinct_more) = (c.distinct.max(t.most), true);
        }
        if let Some(n) = t.numbers.as_ref().map(HashMap::len) {
            (c.distinct, c.distinct_more) = (n, false);
        }
        if let Some(map) = t.numbers.filter(|m| m.len() <= 50) {
            let boolean = column.dtype.eq_ignore_ascii_case("BOOLEAN");
            let mut top: Vec<(f64, u64)> = map.into_iter().map(|(b, k)| (f64::from_bits(b), k)).collect();
            top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.total_cmp(&b.0)));
            (c.distinct, c.distinct_more) = (top.len(), false);
            c.top = top.into_iter().take(12).map(|(x, k)| (if boolean { (x != 0.0).to_string() } else { say_number(x) }, k as usize)).collect();
        }
        if let Some(map) = t.words {
            let mut top: Vec<(String, u64)> = map.into_iter().collect();
            top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            (c.distinct, c.distinct_more) = (top.len(), false);
            c.top = top.into_iter().take(12).map(|(s, k)| (s.chars().take(60).collect(), k as usize)).collect();
        }
    }
    o.missing_cells = o.columns.iter().map(|c| c.missing).sum();
    o.complete_rows = complete;
    let mut patterns: Vec<Pattern> = by_mask
        .into_iter()
        .map(|(m, rows)| Pattern { columns: lacking.iter().enumerate().filter(|&(bit, _)| m >> bit & 1 == 1).map(|(_, &i)| i).collect(), rows })
        .collect();
    patterns.sort_by(|a, b| b.rows.cmp(&a.rows).then(a.columns.cmp(&b.columns)));
    patterns.truncate(10);
    o.patterns = patterns;
    if let Some(r) = &mut o.related {
        for (&(a, b), s) in pairs.iter().zip(&sums) {
            let [n, sa, sb, saa, sbb, sab] = *s;
            let (va, vb) = (saa - sa * sa / n, sbb - sb * sb / n);
            let p = (n >= 10.0 && va > 0.0 && vb > 0.0).then(|| ((sab - sa * sb / n) / (va * vb).sqrt()).clamp(-1.0, 1.0) as f32).filter(|p| p.is_finite());
            (r.pearson[a * k + b], r.pearson[b * k + a]) = (p, p);
        }
    }
    o.absent = when.filter(|w| w.5 >= 2).and_then(|(time_at, _, by, step, start, _)| {
        let mut picked: Vec<(usize, Vec<Option<f32>>, f32)> = (0..o.columns.len())
            .filter(|&i| i != time_at && o.columns[i].missing > 0 && o.columns[i].n > 0)
            .map(|i| {
                let share: Vec<Option<f32>> = gone[i].iter().zip(&rows_by).map(|(&g, &n)| if n > 0 { Some(g as f32 / n as f32) } else { None }).collect();
                let (lo, hi) = share.iter().flatten().fold((1f32, 0f32), |(lo, hi), &s| (lo.min(s), hi.max(s)));
                (i, share, hi - lo)
            })
            .filter(|(_, _, range)| *range >= 0.2)
            .collect();
        if picked.is_empty() {
            return None;
        }
        picked.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
        picked.truncate(MOST_RELATED);
        picked.sort_by_key(|p| p.0);
        Some(Absent { by, step, start, rows: rows_by.clone(), columns: picked.iter().map(|p| p.0).collect(), share: picked.into_iter().map(|p| p.1).collect() })
    });
    o.sampled = o.read;
    (o.rows, o.read, o.how) = (read, read as usize, "whole");
    o.notes = notes(o);
    Ok(())
}

/// A file's overview, with `id` and `time` as its key if given (an empty name: no such column).
/// `whole`: every row of a file too long to be read at once is read through as well (see `every_row`).
pub fn overview(engine: &Arc<Engine>, path: &Path, id: Option<&str>, time: Option<&str>, whole: bool, most: u64) -> Result<Arc<serde_json::Value>> {
    kept(path, format!("o\u{1}{}\u{1}{}\u{1}{whole}\u{1}{most}", id.unwrap_or("\u{2}"), time.unwrap_or("\u{2}")), || {
        let info = engine.open(path)?;
        let sample = read(engine, path, &info, most)?;
        let pick = |s: Option<&str>| s.filter(|s| !s.is_empty()).map(str::to_string);
        let mut o = analyse(&info, &sample, pick(id).as_deref(), pick(time).as_deref());
        if whole && o.how != "whole" {
            drop(sample);
            every_row(engine, path, &info, &mut o)?;
        }
        serde_json::to_value(o).map_err(|e| Error::Other(e.to_string()))
    })
}

/// What is kept of an entity while a file is read through.
#[derive(Clone, Copy)]
struct Entity {
    rows: u32,
    first: i32,
    last: i32,
    /// Its last row's time, as written.
    was: u64,
}

/// Entities over time, from every row's key.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Panel {
    pub rows: u64,
    /// Rows with no time, or no entity.
    pub unkeyed: u64,
    pub entities: usize,
    /// More entities than are followed: figures by entity are of the first ones.
    pub entities_more: bool,
    /// Different periods, at the panel's own step.
    pub periods: usize,
    /// "year", "quarter", "month" or "day": the usual step between an entity's rows.
    pub step: &'static str,
    pub first: String,
    pub last: String,
    pub by: &'static str,
    pub every: i32,
    pub start: i32,
    /// Rows in each stretch of time, entities first seen in it, and last seen.
    pub counts: Vec<u64>,
    pub entered: Vec<u32>,
    pub left: Vec<u32>,
    /// Entities by how many rows they have: the fewest, quartiles, the most, and a histogram.
    pub per_entity: [f64; 5],
    pub per_entity_hist: Hist,
    /// Entities present in every period.
    pub complete: usize,
    /// Entities with a period missing between their first and last; none when the step is a day.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub with_gaps: Option<usize>,
    /// Rows at the same time as the entity's row before.
    pub repeated: u64,
}

#[derive(Default)]
pub struct PanelWork {
    entities: HashMap<u64, Entity>,
    months: BTreeMap<i32, u64>,
    /// Months between an entity's rows that follow each other: 0, 1, 3, 12, or other.
    steps: [u64; 5],
    rows: u64,
    unkeyed: u64,
    repeated: u64,
    more: bool,
    range: Option<(f64, f64)>,
}

impl PanelWork {
    /// Rows' entities (none: one entity, a time series) and times.
    pub fn add(&mut self, ids: Option<&[Option<u64>]>, times: &[f64], form: Form) {
        let months: Vec<Option<i32>> = times.par_iter().map(|&x| form.month(x)).collect();
        for (i, (&x, m)) in times.iter().zip(months).enumerate() {
            self.rows += 1;
            let id = match ids {
                Some(ids) => ids[i],
                None => Some(0),
            };
            let (Some(id), Some(m)) = (id, m) else {
                self.unkeyed += 1;
                continue;
            };
            *self.months.entry(m).or_default() += 1;
            self.range = Some(self.range.map_or((x, x), |(a, b)| (a.min(x), b.max(x))));
            let bits = x.to_bits();
            let room = self.entities.len() < MOST_ENTITIES;
            match self.entities.get_mut(&id) {
                Some(e) => {
                    if e.was == bits {
                        self.repeated += 1;
                    } else {
                        let gap = (m - e.last).abs();
                        self.steps[match gap {
                            0 => 0,
                            1 => 1,
                            3 => 2,
                            12 => 3,
                            _ => 4,
                        }] += 1;
                    }
                    e.rows += 1;
                    e.first = e.first.min(m);
                    e.last = e.last.max(m);
                    e.was = bits;
                }
                None if room => {
                    self.entities.insert(id, Entity { rows: 1, first: m, last: m, was: bits });
                }
                None => self.more = true,
            }
        }
    }

    pub fn finish(self, form: Form) -> Panel {
        let mut p = Panel { rows: self.rows, unkeyed: self.unkeyed, entities: self.entities.len(), entities_more: self.more, repeated: self.repeated, by: "year", every: 1, ..Panel::default() };
        let (Some((&first, _)), Some((&last, _))) = (self.months.first_key_value(), self.months.last_key_value()) else {
            p.step = "year";
            return p;
        };
        let usual = (0..4).max_by_key(|&k| self.steps[k]).filter(|&k| self.steps[k] * 2 > self.steps.iter().sum::<u64>());
        // A column of years has a row a year whatever its entities' rows say.
        let (step, unit) = match (usual, form) {
            (_, Form::Year) | (Some(3), _) => ("year", Some(12)),
            (Some(2), _) => ("quarter", Some(3)),
            (Some(1), _) | (_, Form::Month) => ("month", Some(1)),
            (Some(0), _) => ("day", None),
            _ => ("month", None),
        };
        p.step = step;
        p.periods = match unit {
            Some(u) => self.months.keys().map(|m| m.div_euclid(u)).collect::<HashSet<_>>().len(),
            None => self.months.len(),
        };
        if let Some((a, b)) = self.range {
            (p.first, p.last) = (form.say(a), form.say(b));
        }
        let (by, every, start, bars) = buckets(first, last, 80);
        (p.by, p.every, p.start) = (by, every, start);
        p.counts = vec![0; bars];
        for (&m, &k) in &self.months {
            p.counts[bucket_of(m, by, every, start).min(bars - 1)] += k;
        }
        (p.entered, p.left) = (vec![0; bars], vec![0; bars]);
        let mut sizes: Vec<f64> = Vec::with_capacity(self.entities.len());
        let mut gaps = 0;
        for e in self.entities.values() {
            p.entered[bucket_of(e.first, by, every, start).min(bars - 1)] += 1;
            p.left[bucket_of(e.last, by, every, start).min(bars - 1)] += 1;
            sizes.push(e.rows as f64);
            if let Some(u) = unit {
                let span = (e.last.div_euclid(u) - e.first.div_euclid(u) + 1) as u32;
                gaps += usize::from(e.rows < span);
                p.complete += usize::from(span as usize >= p.periods && e.rows >= span);
            }
        }
        p.with_gaps = unit.map(|_| gaps);
        sizes.sort_by(f64::total_cmp);
        p.per_entity = [0.0, 0.25, 0.5, 0.75, 1.0].map(|q| quantile(&sizes, q));
        let (lo, hi) = (p.per_entity[0], p.per_entity[4]);
        let bins = if hi - lo < BINS as f64 { (hi - lo) as usize + 1 } else { BINS };
        p.per_entity_hist = hist(sizes.iter().copied(), lo, hi, bins);
        p
    }
}

/// The panel a file's rows make with `time` and, unless they are one series, `id`: read through once.
pub fn panel(engine: &Arc<Engine>, path: &Path, id: Option<&str>, time: &str) -> Result<Arc<serde_json::Value>> {
    kept(path, format!("p\u{1}{}\u{1}{time}", id.unwrap_or("\u{2}")), || {
        let info = engine.open(path)?;
        let dtype = |name: &str| info.columns.iter().find(|c| c.name == name).map(|c| c.dtype.clone()).ok_or_else(|| Error::Other(format!("no column {name}")));
        let time_type = dtype(time)?;
        if !numeric(&time_type) {
            return Err(Error::Other(format!("{time} is not a date or a number")));
        }
        let head = engine.read_columns(path, &[time.to_string()], 0, 20_000, false)?;
        let form = match head.columns.first() {
            Some((_, Values::Numbers(v))) => Form::of(time, &time_type, v).or_else(|| Form::of("year", &time_type, v)),
            _ => None,
        }
        .ok_or_else(|| Error::Other(format!("{time} does not hold dates, years or months")))?;
        let mut names = vec![time.to_string()];
        if let Some(id) = id {
            dtype(id)?;
            names.push(id.to_string());
        }
        let scan = engine.scan_columns(path, &names, 500_000, true)?;
        let mut work = PanelWork::default();
        while let Some(chunk) = scan.next()? {
            let mut columns = chunk.columns.into_iter();
            let Some((_, Values::Numbers(times))) = columns.next() else { break };
            let ids: Option<Vec<Option<u64>>> = columns.next().map(|(_, v)| match v {
                Values::Numbers(n) => n.par_iter().map(|x| (!x.is_nan()).then(|| (x + 0.0).to_bits())).collect(),
                Values::Texts(t) => t.par_iter().map(|s| (!blank(s)).then(|| hash_of(s.as_deref().unwrap_or("")))).collect(),
                Values::Coded(codes, labels) => {
                    let hashed: Vec<Option<u64>> = labels.iter().map(|l| (!l.trim().is_empty()).then(|| hash_of(l))).collect();
                    codes.iter().map(|&c| hashed.get(c as usize).copied().flatten()).collect()
                }
            });
            work.add(ids.as_deref(), &times, form);
        }
        serde_json::to_value(work.finish(form)).map_err(|e| Error::Other(e.to_string()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(columns: &[(&str, &str)], rows: usize) -> DatasetInfo {
        DatasetInfo {
            path: String::new(),
            format: crate::engine::Format::Csv,
            row_count: rows as u64,
            columns: columns.iter().map(|(n, t)| Column { name: n.to_string(), dtype: t.to_string(), label: None }).collect(),
            file_size: 0,
            note: None,
            large: false,
            counting: false,
            at_least: false,
            first_sorted: None,
            sheet: None,
        }
    }

    /// Numbers that look drawn at random, the same every run.
    fn noise(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A made-up panel: 200 firms by 20 years, with a column that begins in 2010.
    fn firms() -> (DatasetInfo, Sample) {
        let mut r = noise(7);
        let (mut firm, mut year, mut size, mut twin, mut late, mut name, mut flag) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        for f in 0..200 {
            for y in 2000..2020 {
                firm.push(10_000.0 + f as f64);
                year.push(y as f64);
                let x = (r() * 6.0).exp();
                size.push(x);
                twin.push(x * 2.0 + 1.0);
                late.push(if y < 2010 { f64::NAN } else { r() });
                name.push(Some(["NYSE", "NASDAQ", "AMEX"][f % 3].to_string()));
                flag.push((f % 2) as f64);
            }
        }
        let rows = firm.len();
        let columns = vec![Values::Numbers(firm), Values::Numbers(year), Values::Numbers(size), Values::Numbers(twin), Values::Numbers(late), Values::Texts(name), Values::Numbers(flag)];
        (
            info(&[("permno", "BIGINT"), ("fyear", "BIGINT"), ("size", "DOUBLE"), ("twin", "DOUBLE"), ("late", "DOUBLE"), ("exchange", "VARCHAR"), ("listed", "BIGINT")], rows),
            Sample { rows, columns, how: "whole" },
        )
    }

    #[test]
    fn a_panel_is_told_by_its_columns_and_what_stands_out_is_noted() {
        let (info, sample) = firms();
        let o = analyse(&info, &sample, None, None);
        let kind = |n: &str| o.columns.iter().find(|c| c.name == n).unwrap().kind;
        assert_eq!((kind("permno"), kind("fyear"), kind("size"), kind("exchange"), kind("listed")), (Kind::Id, Kind::Time, Kind::Number, Kind::Category, Kind::Flag));
        assert_eq!((o.keys.id.as_deref(), o.keys.time.as_deref(), o.keys.repeated), (Some("permno"), Some("fyear"), 0));
        assert_eq!((o.read, o.repeated_rows, o.complete_rows, o.missing_cells), (4000, 0, 2000, 2000));
        assert_eq!(o.patterns.len(), 1);
        assert_eq!((o.patterns[0].columns.clone(), o.patterns[0].rows), (vec![4], 2000));
        let has = |kind: &str, column: &str| o.notes.iter().any(|n| n.kind == kind && n.columns.iter().any(|c| c == column));
        assert!(has("sameAs", "twin"), "{:?}", o.notes);
        assert!(has("keyUnique", "permno"));
        let began = o.notes.iter().find(|n| n.kind == "startsAt").expect("the late column begins in 2010");
        assert_eq!((began.columns[0].as_str(), began.text.as_deref()), ("late", Some("2010")));
        let size = o.columns[2].num.as_ref().unwrap();
        assert!(size.skew.unwrap() > 1.0 && size.high > 0 && size.low == 0);
        assert_eq!(size.hist.counts.iter().sum::<u32>() + size.hist.below + size.hist.above, 4000);
        let span = o.columns[1].time.as_ref().unwrap();
        assert_eq!((span.first.as_str(), span.last.as_str(), span.by, span.counts.len()), ("2000", "2019", "year", 20));
        assert!(span.counts.iter().all(|&k| k == 200));
        let r = o.related.as_ref().unwrap();
        // size, twin and late are compared: the first two move as one.
        assert_eq!(r.columns, vec![2, 3, 4]);
        assert!(r.pearson[1].unwrap() > 0.999 && r.spearman[1].unwrap() > 0.999 && r.pearson[2].unwrap().abs() < 0.2);
    }

    #[test]
    fn a_key_asked_for_is_used_and_its_repeats_counted() {
        let (info, sample) = firms();
        let o = analyse(&info, &sample, Some("exchange"), Some("fyear"));
        assert_eq!((o.keys.id.as_deref(), o.keys.guessed), (Some("exchange"), false));
        // 3 exchanges by 20 years: every other row repeats a key.
        assert_eq!(o.keys.repeated, 4000 - 60);
        assert!(o.notes.iter().any(|n| n.kind == "keyRepeats"));
    }

    #[test]
    fn columns_are_summed_up_by_what_they_hold() {
        let n = 1000;
        let mut r = noise(3);
        let capped: Vec<f64> = (0..n).map(|_| (r() * 10.0).clamp(0.3, 9.7)).collect();
        let columns = vec![
            Values::Numbers(vec![5.0; n]),
            Values::Numbers(vec![f64::NAN; n]),
            Values::Texts((0..n).map(|i| Some(format!("{}.5", i))).collect()),
            Values::Numbers((0..n).map(|i| (199_001 + (i % 12) + (i / 12) * 100) as f64).collect()),
            Values::Numbers(capped),
            Values::Numbers((0..n).map(|i| 10_957.0 + i as f64).collect()),
            Values::Numbers((0..n).map(|i| if i % 4 == 0 { 1.0 + i as f64 } else { 0.0 }).collect()),
            Values::Texts((0..n).map(|i| if i % 10 == 0 { Some("  ".into()) } else { Some("x".repeat(i % 7 + 1)) }).collect()),
        ];
        let info = info(&[("five", "DOUBLE"), ("none", "DOUBLE"), ("price", "VARCHAR"), ("ym", "BIGINT"), ("capped", "DOUBLE"), ("day", "DATE"), ("often0", "DOUBLE"), ("words", "VARCHAR")], n);
        let o = analyse(&info, &Sample { rows: n, columns, how: "whole" }, None, None);
        let has = |kind: &str, column: &str| o.notes.iter().any(|n| n.kind == kind && n.columns.iter().any(|c| c == column));
        assert!(has("constant", "five") && has("empty", "none") && has("numbersAsText", "price") && has("dateAsNumber", "ym") && has("piledBoth", "capped") && has("mostlyZero", "often0"), "{:?}", o.notes);
        let day = o.columns[5].time.as_ref().unwrap();
        assert_eq!((day.form, day.first.as_str(), day.last.as_str(), day.by), (Form::Date, "2000-01-01", "2002-09-26", "month"));
        assert_eq!(o.columns[3].time.as_ref().unwrap().first, "1990-01");
        // Blank text is missing.
        assert_eq!((o.columns[7].missing, o.columns[7].text.as_ref().unwrap().longest), (100, 7));
        // Unique dates alone are a time series: no entity is looked for.
        assert_eq!((o.keys.id.as_deref(), o.keys.time.as_deref(), o.keys.series), (None, Some("ym"), true));
        assert!(has("keyUnique", "ym"));
    }

    #[test]
    fn dates_are_read_from_days_and_from_digits() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(11_016), (2000, 2, 29));
        assert_eq!(civil(-1), (1969, 12, 31));
        assert_eq!(Form::of("x", "BIGINT", &[19_991_231.0, 20_000_101.0]), Some(Form::Day));
        assert_eq!(Form::of("x", "BIGINT", &[199_912.0, 200_001.0]), Some(Form::Month));
        // Four digits are a year only under a name that says so.
        assert_eq!((Form::of("sic", "BIGINT", &[2000.0, 2011.0]), Form::of("fyear", "BIGINT", &[2000.0, 2011.0])), (None, Some(Form::Year)));
        assert_eq!(Form::of("x", "BIGINT", &[199_913.0]), None);
        assert_eq!(Form::Day.month(19_991_231.0), Some(1999 * 12 + 11));
    }

    #[test]
    fn a_panel_read_through_says_who_was_there_when() {
        let mut w = PanelWork::default();
        // Firm 1 every year of 2000–2009; firm 2 from 2005, without 2007; firm 3 twice in 2009.
        let mut ids = Vec::new();
        let mut times = Vec::new();
        for y in 2000..2010 {
            ids.push(Some(1));
            times.push(y as f64);
        }
        for y in [2005, 2006, 2008, 2009] {
            ids.push(Some(2));
            times.push(y as f64);
        }
        for y in [2009, 2009] {
            ids.push(Some(3));
            times.push(y as f64);
        }
        ids.push(None);
        times.push(2001.0);
        // In two parts, as a file is read.
        w.add(Some(&ids[..7]), &times[..7], Form::Year);
        w.add(Some(&ids[7..]), &times[7..], Form::Year);
        let p = w.finish(Form::Year);
        assert_eq!((p.rows, p.unkeyed, p.entities, p.periods, p.step), (17, 1, 3, 10, "year"));
        assert_eq!((p.first.as_str(), p.last.as_str(), p.by, p.counts.len()), ("2000", "2009", "year", 10));
        assert_eq!((p.complete, p.with_gaps, p.repeated), (1, Some(1), 1));
        assert_eq!(p.counts[9], 4);
        assert_eq!((p.entered[0], p.entered[5], p.entered[9], p.left[9]), (1, 1, 1, 3));
        assert_eq!(p.per_entity, [2.0, 3.0, 4.0, 7.0, 10.0]);
    }

    #[test]
    fn a_monthly_panel_of_dates_is_stepped_by_month() {
        let mut w = PanelWork::default();
        let day = |y: i64, m: i64| ((y - 1970) * 365 + (y - 1969) / 4 + (m - 1) * 30 + 20) as f64;
        let (mut ids, mut times) = (Vec::new(), Vec::new());
        for f in 0..5u64 {
            for k in 0..48 {
                ids.push(Some(f));
                times.push(day(2001 + k / 12, k % 12 + 1));
            }
        }
        w.add(Some(&ids), &times, Form::Date);
        let p = w.finish(Form::Date);
        assert_eq!((p.step, p.periods, p.entities, p.complete, p.with_gaps), ("month", 48, 5, 5, Some(0)));
        assert_eq!((p.by, p.counts.len(), p.counts[0]), ("year", 4, 60));
    }
}
