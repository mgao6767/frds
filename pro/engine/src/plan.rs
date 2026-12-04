//! What a dataset is, before it is checked: what each column holds, and the
//! shape of the whole (one row per firm, a daily series, a panel, a log of
//! events), worked out from the values rather than assumed.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use indexmap::IndexMap;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::stats::{is_integer, num_key};

/// A column's values: numbers (dates as days since 1970, times as seconds,
/// NaN for missing), or text.
#[derive(Clone, Debug)]
pub enum Values {
    Numbers(Vec<f64>),
    Texts(Vec<Option<String>>),
    /// Text as codes into a dictionary kept elsewhere (`MISSING` for none):
    /// how a file read through in chunks carries text, with no string per cell.
    Codes(Vec<u32>),
}

/// The code of a missing text.
pub const MISSING: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct Column {
    pub name: String,
    pub dtype: String,
    pub values: Values,
}

impl Column {
    pub fn numbers(&self) -> Option<&[f64]> {
        match &self.values {
            Values::Numbers(v) => Some(v),
            _ => None,
        }
    }

    pub fn texts(&self) -> Option<&[Option<String>]> {
        match &self.values {
            Values::Texts(t) => Some(t),
            _ => None,
        }
    }

    pub fn len(&self) -> usize {
        match &self.values {
            Values::Numbers(v) => v.len(),
            Values::Texts(t) => t.len(),
            Values::Codes(c) => c.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The column's rows from `a` up to `b`, copied.
    pub fn slice(&self, a: usize, b: usize) -> Column {
        let values = match &self.values {
            Values::Numbers(v) => Values::Numbers(v[a..b].to_vec()),
            Values::Codes(v) => Values::Codes(v[a..b].to_vec()),
            Values::Texts(t) => Values::Texts(t[a..b].to_vec()),
        };
        Column { name: self.name.clone(), dtype: self.dtype.clone(), values }
    }
}

#[derive(Clone, Debug)]
pub struct Data {
    pub rows: usize,
    pub columns: Vec<Column>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// A measurement: checked for its size.
    Measure,
    /// Whole numbers taking a handful of values: answers on a scale, flags, codes.
    Code,
    /// Picks out an entity or a row: permno, gvkey, a respondent's number.
    Id,
    /// Dates, times, or years.
    Time,
    /// Text taking a limited set of values: categories.
    Category,
    /// Other text: names, descriptions.
    Text,
}

#[derive(Clone, Debug, Serialize)]
pub struct Planned {
    pub name: String,
    pub dtype: String,
    pub role: Role,
    /// Distinct values, as counted on a sample.
    pub distinct: usize,
    /// Why the role was guessed: "type" (a date type), "id-name", "code-name", "time-name" (its name),
    /// "few" (few values), "many" (text of many values), "distinct" (whole numbers nearly all different),
    /// or "measure" (numbers of many values).
    pub because: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    Panel,
    Series,
    Events,
    CrossSection,
    Table,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Frequency {
    Day,
    Week,
    Month,
    Quarter,
    Year,
    Regular,
    Irregular,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TimeUnit {
    Day,
    Second,
    Year,
    Number,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Shape {
    pub kind: Kind,
    pub rows: usize,
    /// The column naming each entity (firm, customer), if any.
    pub entity: Option<String>,
    pub entities: usize,
    /// The column ordering rows in time, if any.
    pub time: Option<String>,
    pub time_unit: Option<TimeUnit>,
    pub frequency: Option<Frequency>,
    /// The first and last time, in `time_unit`.
    pub span: Option<(f64, f64)>,
    pub periods: usize,
    /// The fewest columns that pick out one row, or None when none do.
    pub key: Option<Vec<String>>,
    /// How many rows share their key with another, for that key or the best tried.
    pub key_repeats: usize,
    /// Share of entities observed in every period, for a panel.
    pub balanced: Option<f64>,
    /// Columns of whole numbers on a scale, such as survey answers.
    pub codes: usize,
    /// What each value is compared with by default: the entity, or, when the
    /// entity holds several things over time (a firm's bonds, a name's CDS
    /// contracts by tier and tenor), the key without its time.
    pub within: Vec<String>,
    /// For rows at irregular times: how many share their entity and time (or their time, with no
    /// entity) with another row.
    #[serde(skip)]
    pub moment_repeats: usize,
}

impl Shape {
    /// For rows at irregular times, the share of rows sharing their moment (entity and time) with
    /// another; None for other kinds of data.
    pub fn moments(&self) -> Option<f64> {
        (self.kind == Kind::Events).then(|| self.moment_repeats as f64 / self.rows.max(1) as f64)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub roles: Vec<Planned>,
    pub shape: Shape,
}

fn re(s: &str) -> Regex {
    Regex::new(s).unwrap()
}

static ID_NAME: LazyLock<Regex> = LazyLock::new(|| {
    re(r"(?i)^(permno|permco|gvkey|cusip[0-9]*|ncusip|ticker|tic|cik|isin|sedol|ric|iid|lpermno|lpermco|.*fundno|.*portno|id|.*_id|.*id|firm|firmid|company|conm|code|respondent|resp|caseid|case|household|hhid|pid|person|subject|patient|account|customer|store|county|fips|zip|zipcode)$")
});
static CODE_NAME: LazyLock<Regex> = LazyLock::new(|| {
    re(r"(?i)^(sic[A-Za-z0-9_]*|naics[A-Za-z0-9_]*|exchcd|shrcd|siccd|hsiccd|exch[A-Za-z0-9_]*|state|country|industry|sector|region|currency|gender|sex|race|educ[A-Za-z0-9_]*|status|type|class|grade|rating)$")
});
static TIME_NAME: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)^(date|datadate|month|ym|yyyymm|yyyymmdd|year|fyear|fyr|yr|period|quarter|qtr|time|t|week|day|ts|timestamp|datetime)$"));
static COUNT_NAME: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)(count|depth|num|number|nobs|qty|quantity|contrib|dealers|members|employees|children|kids|visits|times|days|years|n$|^n_)"));
static AMOUNT_NAME: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)(amount|value|price|size|sales|assets|income|cap|vol)"));
static DATE_TYPE: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^(DATE|TIMESTAMP.*)$"));
static PANEL_ID: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^(permno|gvkey|.*fundno)$"));
static ENTITY_NAME: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^(permno|gvkey|permco|cusip|ticker|cik|isin|.*fundno|firm|firmid|company|id|.*_id)$"));

/// Values that stand for "missing" in many surveys and older datasets.
pub const SENTINELS: [f64; 19] =
    [-1.0, -8.0, -9.0, -88.0, -99.0, -888.0, -999.0, -8888.0, -9999.0, -99999.0, 98.0, 99.0, 998.0, 999.0, 9998.0, 9999.0, 99999.0, 999999.0, 9999999.0];

pub fn is_sentinel(x: f64) -> bool {
    SENTINELS.contains(&x)
}

/// Every `step`-th row, so at most about `most` rows.
pub fn sample(n: usize, most: usize) -> Vec<usize> {
    let step = (n / most).max(1);
    (0..n).step_by(step).collect()
}

/// A text or number, as a key for distinct values.
#[derive(Hash, PartialEq, Eq, Clone, Copy)]
enum Cell<'a> {
    Num(u64),
    Text(Option<&'a str>),
}

fn cell(c: &Column, i: usize) -> Cell<'_> {
    match &c.values {
        Values::Numbers(v) => Cell::Num(num_key(v[i])),
        Values::Texts(t) => Cell::Text(t[i].as_deref()),
        Values::Codes(c) => Cell::Num(c[i] as u64 | 1 << 63),
    }
}

/// Distinct values of a sample, ignoring missing ones (and, for numbers, codes for missing).
fn distinct_of(c: &Column, rows: &[usize]) -> usize {
    let mut seen = HashSet::new();
    for &i in rows {
        match &c.values {
            Values::Numbers(v) => {
                let x = v[i];
                if !x.is_finite() || is_sentinel(x) {
                    continue;
                }
                seen.insert(Cell::Num(num_key(x)));
            }
            Values::Texts(t) => {
                if let Some(s) = t[i].as_deref() {
                    seen.insert(Cell::Text(Some(s)));
                }
            }
            Values::Codes(c) => {
                if c[i] != MISSING {
                    seen.insert(Cell::Num(c[i] as u64));
                }
            }
        }
    }
    seen.len()
}

/// What each column holds.
pub fn roles(columns: &[Column], n: usize) -> Vec<Planned> {
    let rows = sample(n, 20_000);
    columns
        .iter()
        .map(|c| {
            let distinct = distinct_of(c, &rows);
            let finite = rows.len();
            let (role, because) = if DATE_TYPE.is_match(&c.dtype) {
                (Role::Time, "type")
            } else {
                match &c.values {
                    Values::Texts(_) | Values::Codes(_) => {
                        if ID_NAME.is_match(&c.name) && !CODE_NAME.is_match(&c.name) {
                            (Role::Id, "id-name")
                        } else if distinct as f64 <= 60f64.max(finite as f64 * 0.02) || CODE_NAME.is_match(&c.name) {
                            (Role::Category, if CODE_NAME.is_match(&c.name) { "code-name" } else { "few" })
                        } else {
                            (Role::Text, "many")
                        }
                    }
                    Values::Numbers(v) => {
                        let whole = rows.iter().all(|&i| !v[i].is_finite() || is_integer(v[i]));
                        let usable = rows.iter().map(|&i| v[i]).filter(|x| x.is_finite() && !is_sentinel(*x));
                        let (lo, hi) = usable.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| (lo.min(x), hi.max(x)));
                        if whole && TIME_NAME.is_match(&c.name) && hi > lo {
                            (Role::Time, "time-name")
                        } else if whole && ID_NAME.is_match(&c.name) {
                            (Role::Id, "id-name")
                        } else if whole && CODE_NAME.is_match(&c.name) {
                            (Role::Code, "code-name")
                        } else if whole && distinct <= 12 && finite > 100 && !COUNT_NAME.is_match(&c.name) {
                            (Role::Code, "few")
                        } else if whole && distinct as f64 >= finite as f64 * 0.98 && finite > 100 && !AMOUNT_NAME.is_match(&c.name) {
                            (Role::Id, "distinct")
                        } else {
                            (Role::Measure, "measure")
                        }
                    }
                }
            };
            Planned { name: c.name.clone(), dtype: c.dtype.clone(), role, distinct, because }
        })
        .collect()
}

/// Rows sharing their values in `cols` with another row.
pub fn repeated_rows(cols: &[&Column], n: usize) -> usize {
    key_counts(cols, n).0
}

/// Rows sharing their combination of these columns with another, and how many combinations there are.
fn key_counts(cols: &[&Column], n: usize) -> (usize, usize) {
    if cols.is_empty() {
        return (n, 1);
    }
    let mut seen: HashMap<Vec<Cell>, usize> = HashMap::new();
    for i in 0..n {
        let k: Vec<Cell> = cols.iter().map(|c| cell(c, i)).collect();
        *seen.entry(k).or_insert(0) += 1;
    }
    (seen.values().filter(|&&c| c > 1).sum(), seen.len())
}

/// Days, seconds or years, from a time column's type and values.
fn unit_of(c: &Column) -> Option<TimeUnit> {
    let d = c.dtype.to_ascii_uppercase();
    if d == "DATE" {
        return Some(TimeUnit::Day);
    }
    if d.starts_with("TIMESTAMP") {
        return Some(TimeUnit::Second);
    }
    let x = c.numbers()?.iter().copied().find(|y| y.is_finite())?;
    Some(if (1800.0..=2200.0).contains(&x) { TimeUnit::Year } else { TimeUnit::Number })
}

fn frequency_of(gaps: &mut [f64], unit: Option<TimeUnit>) -> Frequency {
    if gaps.is_empty() {
        return Frequency::Irregular;
    }
    gaps.sort_by(|a, b| a.total_cmp(b));
    let g = gaps[gaps.len() / 2];
    let days = match unit {
        Some(TimeUnit::Second) => g / 86_400.0,
        Some(TimeUnit::Year) => g * 365.0,
        Some(TimeUnit::Number) => f64::NAN,
        _ => g,
    };
    // Regular when most gaps are near the typical one.
    let pad = (g * 0.15).max(if unit == Some(TimeUnit::Day) { 3.0 } else { 0.0 });
    let near = gaps.iter().filter(|&&x| (x - g).abs() <= pad).count() as f64 / gaps.len() as f64;
    if near < 0.6 {
        return Frequency::Irregular;
    }
    if (0.9..=1.5).contains(&days) {
        Frequency::Day
    } else if (6.0..=8.0).contains(&days) {
        Frequency::Week
    } else if (27.0..=32.0).contains(&days) {
        Frequency::Month
    } else if (88.0..=93.0).contains(&days) {
        Frequency::Quarter
    } else if (360.0..=370.0).contains(&days) {
        Frequency::Year
    } else if unit == Some(TimeUnit::Number) {
        // Steps of a regular size in a column counting periods (days or months since some date).
        Frequency::Regular
    } else {
        Frequency::Irregular
    }
}

/// A column as numbers: itself, or codes for its texts in the order first seen (NaN for missing).
pub fn as_codes(c: &Column) -> Vec<f64> {
    match &c.values {
        Values::Numbers(v) => v.clone(),
        Values::Codes(c) => c.iter().map(|&x| if x == MISSING { f64::NAN } else { x as f64 }).collect(),
        Values::Texts(t) => {
            let mut m: HashMap<&str, f64> = HashMap::new();
            t.iter()
                .map(|s| match s.as_deref() {
                    None => f64::NAN,
                    Some(s) => {
                        let next = m.len() as f64;
                        *m.entry(s).or_insert(next)
                    }
                })
                .collect()
        }
    }
}

/// A panel's entity column among `candidates`: one whose values repeat, each
/// on several rows but on fewer than half of them, preferring a name such as
/// permno or gvkey, and one missing in fewer rows (a firm's gvkey over its
/// CIK, which many firms lack). None when none fits.
pub fn guess_group(candidates: &[(String, Vec<f64>)]) -> Option<String> {
    let mut best: Option<(String, f64)> = None;
    for (name, keys) in candidates {
        let mut counts: HashSet<u64> = HashSet::new();
        for &k in keys {
            if !k.is_nan() {
                counts.insert(num_key(k));
            }
        }
        let distinct = counts.len();
        let rows = keys.iter().filter(|k| !k.is_nan()).count();
        if distinct < 2 || distinct as f64 > rows as f64 / 3.0 {
            continue;
        }
        let per = rows as f64 / distinct as f64;
        let mut points = per.min(60.0) / 60.0;
        if ENTITY_NAME.is_match(name) {
            points += 2.0;
        }
        // The identifiers a database keys its panels by, over others it carries (a CIK, a ticker).
        if PANEL_ID.is_match(name) {
            points += 0.5;
        }
        points *= rows as f64 / keys.len().max(1) as f64;
        if best.as_ref().is_none_or(|(_, b)| points > *b) {
            best = Some((name.clone(), points));
        }
    }
    best.filter(|(_, p)| *p >= 1.0).map(|(n, _)| n)
}

/// The dataset's shape, from its columns and their roles.
pub fn shape_of(columns: &[Column], planned: &[Planned], n: usize) -> Shape {
    let by: HashMap<&str, &Column> = columns.iter().map(|c| (c.name.as_str(), c)).collect();
    let role: HashMap<&str, Role> = planned.iter().map(|p| (p.name.as_str(), p.role)).collect();
    let codes = planned.iter().filter(|p| p.role == Role::Code).count();

    // Entity: an identifier whose values repeat on several rows each.
    let ids: Vec<&Planned> = planned.iter().filter(|p| p.role == Role::Id).collect();
    let mut entity = guess_group(&ids.iter().map(|p| (p.name.clone(), as_codes(by[p.name.as_str()]))).collect::<Vec<_>>());

    // Time: of the dates (or years, or columns named as times), the one each row is at. A file
    // may have several: a month's end beside the month before it and the day of its last trade,
    // or the month of a forecast beside the dates the forecast period ends and was announced.
    // The time of a row is seldom missing, and with the entity it picks out rows best; then a
    // date over a number standing for one; then the first in the file, where a file puts the date
    // a row is of before others it carries (a month's end before the day of its last trade, the
    // day an option is priced before the day it expires).
    let mut times: Vec<&Planned> = planned.iter().filter(|p| p.role == Role::Time).collect();
    if times.len() > 1 {
        let rows = sample(n, 20_000);
        let missing = |p: &Planned| {
            let c = by[p.name.as_str()];
            let gone = rows.iter().filter(|&&i| match &c.values {
                Values::Numbers(v) => v[i].is_nan(),
                Values::Codes(v) => v[i] == MISSING,
                Values::Texts(t) => t[i].is_none(),
            });
            gone.count() as f64 > rows.len() as f64 * 0.01
        };
        let repeats = |p: &Planned| match &entity {
            Some(e) => repeated_rows(&[by[e.as_str()], by[p.name.as_str()]], n),
            None => repeated_rows(&[by[p.name.as_str()]], n),
        };
        let scored: Vec<(bool, usize, &Planned)> = times.iter().map(|p| (missing(p), repeats(p), *p)).collect();
        // Repeats a few apart are as good: where most rows repeat anyway (a firm-year in several
        // formats), a year beside its date differs by a few rows only.
        let complete = scored.iter().any(|s| !s.0);
        let least = scored.iter().filter(|s| !complete || !s.0).map(|s| s.1).min().unwrap_or(0);
        let close = least + (n / 100).max(least / 20);
        // Planned in the file's column order: the first of equals stays first.
        let mut ranked: Vec<(bool, bool, bool, &Planned)> = scored.iter().map(|&(gone, rep, p)| (gone, rep > close, p.because != "type", p)).collect();
        ranked.sort_by_key(|s| (s.0, s.1, s.2));
        times = ranked.into_iter().map(|s| s.3).collect();
    }
    let time = times.first().map(|p| p.name.clone());
    // Rows at times with no identifier (trades by symbol, visits by site): a category of
    // many values, each on many rows, stands for the entity.
    // Only where no column identifies anything: a survey's respondents by number are not grouped by occupation.
    if entity.is_none() && time.is_some() && ids.is_empty() {
        // The category of most values, each on ten rows or more of those read.
        entity = planned
            .iter()
            .filter(|p| p.role == Role::Category && p.distinct >= 5 && n as f64 >= p.distinct as f64 * 10.0)
            .max_by_key(|p| p.distinct)
            .map(|p| p.name.clone());
    }

    // The fewest columns that pick out one row, trying the likely ones first.
    let mut tries: Vec<Vec<String>> = Vec::new();
    let sampled = sample(n, 20_000).len() as f64;
    if let (Some(e), Some(t)) = (&entity, &time) {
        tries.push(vec![e.clone(), t.clone()]);
    }
    if let (Some(t), None) = (&time, &entity) {
        tries.push(vec![t.clone()]);
    }
    tries.extend(ids.iter().filter(|p| p.distinct as f64 >= sampled * 0.98).map(|p| vec![p.name.clone()]));
    if let Some(e) = &entity {
        tries.push(vec![e.clone()]);
    }
    let cols = |names: &[String]| names.iter().map(|x| by[x.as_str()]).collect::<Vec<_>>();
    let mut key: Option<Vec<String>> = None;
    let mut key_repeats = n;
    for t in &tries {
        let rep = repeated_rows(&cols(t), n);
        key_repeats = key_repeats.min(rep);
        if rep == 0 {
            key = Some(t.clone());
            break;
        }
        // All but a few: the key, with a few repeats to report.
        if rep as f64 <= n as f64 * 0.005 && key.is_none() {
            key = Some(t.clone());
        }
    }
    if key.is_none() {
        // Add codes and categories to the best start until rows are picked out.
        let extra: Vec<String> = planned
            .iter()
            // Other identifiers too: a firm's segments by their own number, nested under it.
            .filter(|p| matches!(p.role, Role::Code | Role::Category | Role::Time | Role::Id) && Some(&p.name) != entity.as_ref() && Some(&p.name) != time.as_ref())
            .map(|p| p.name.clone())
            .collect();
        let mut base: Vec<String> = match (&entity, &time) {
            (Some(e), Some(t)) => vec![e.clone(), t.clone()],
            (Some(e), None) => vec![e.clone()],
            (None, Some(t)) => vec![t.clone()],
            _ => vec![],
        };
        // As many as keep helping: a contract may be picked out by a name, its tier, its terms and its tenor,
        // none of which alone makes a row unique, so help is counted in combinations told apart.
        let mut before = key_counts(&cols(&base), n).1;
        for _ in 0..5 {
            if key.is_some() || base.is_empty() {
                break;
            }
            let mut best: Option<(Vec<String>, usize, usize)> = None;
            for e in extra.iter().filter(|x| !base.contains(x)) {
                let mut c = base.clone();
                c.push(e.clone());
                let (rep, combos) = key_counts(&cols(&c), n);
                if best.as_ref().is_none_or(|(_, b, bc)| rep < *b || (rep == *b && combos > *bc)) {
                    best = Some((c, rep, combos));
                }
            }
            let Some((c, rep, combos)) = best else { break };
            if combos <= before {
                break;
            }
            before = combos;
            key_repeats = key_repeats.min(rep);
            if rep as f64 <= n as f64 * 0.005 {
                key = Some(c.clone());
            }
            base = c;
        }
    }

    // Time's unit, span and frequency.
    let mut time_unit = None;
    let mut span = None;
    let mut frequency = None;
    let mut periods = 0;
    let mut balanced = None;
    let mut entities = 0;
    if let Some(e) = &entity {
        let c = by[e.as_str()];
        entities = (0..c.len()).map(|i| cell(c, i)).collect::<HashSet<_>>().len();
    }
    if let Some(tn) = &time {
        let tc = by[tn.as_str()];
        time_unit = unit_of(tc);
        let t = tc.numbers().unwrap_or(&[]);
        let s = crate::stats::sorted_finite(t.iter().copied());
        // The span of most rows, so that a placeholder date does not stretch it.
        if !s.is_empty() {
            span = Some((s[(s.len() as f64 * 0.001).floor() as usize], s[((s.len() as f64 * 0.999).floor() as usize).min(s.len() - 1)]));
        }
        let within = |x: f64| span.is_none_or(|(a, b)| x >= a && x <= b);
        // Periods within the span: far-off dates (errors) are not periods.
        let mut distinct_times: Vec<f64> = Vec::new();
        for &x in &s {
            if distinct_times.last() != Some(&x) {
                distinct_times.push(x);
            }
        }
        distinct_times.retain(|&x| within(x));
        periods = distinct_times.len();
        // Gaps between an entity's successive times (or the series').
        let mut gaps: Vec<f64> = Vec::new();
        if let Some(e) = &entity {
            let ec = as_codes(by[e.as_str()]);
            let mut by_e: IndexMap<u64, Vec<f64>> = IndexMap::new();
            // Every row read: a gap is between an entity's successive times, which rows taken a few
            // apart would skip (daily prices would step by the week, monthly ones irregularly).
            for i in 0..n {
                if !t[i].is_finite() || ec[i].is_nan() {
                    continue;
                }
                by_e.entry(num_key(ec[i])).or_default().push(t[i]);
            }
            let mut full = 0;
            for l in by_e.values_mut() {
                l.sort_by(|a, b| a.total_cmp(b));
                for k in 1..l.len() {
                    if gaps.len() >= 50_000 {
                        break;
                    }
                    if l[k] > l[k - 1] {
                        gaps.push(l[k] - l[k - 1]);
                    }
                }
                let present: HashSet<u64> = l.iter().filter(|&&x| within(x)).map(|&x| num_key(x)).collect();
                if present.len() as f64 >= periods as f64 * 0.98 {
                    full += 1;
                }
            }
            balanced = if by_e.is_empty() { None } else { Some(full as f64 / by_e.len() as f64) };
        } else {
            for k in 1..distinct_times.len() {
                if gaps.len() >= 50_000 {
                    break;
                }
                gaps.push(distinct_times[k] - distinct_times[k - 1]);
            }
        }
        frequency = Some(frequency_of(&mut gaps, time_unit));
    }

    let mut kind = match (&time, &entity) {
        (Some(t), Some(e)) => {
            if key.as_ref().is_some_and(|k| k.len() == 2 && &k[0] == e && &k[1] == t) {
                Kind::Panel
            } else {
                Kind::Events
            }
        }
        (Some(t), None) => {
            if key.as_ref().is_some_and(|k| k.len() == 1 && &k[0] == t) {
                Kind::Series
            } else {
                Kind::Events
            }
        }
        _ if key.is_some() || entity.is_some() => Kind::CrossSection,
        _ => Kind::Table,
    };
    if kind == Kind::Events
        && frequency != Some(Frequency::Irregular)
        && entity.is_some()
        && time.as_ref().is_some_and(|t| key.as_ref().is_some_and(|k| k.contains(t)))
    {
        kind = Kind::Panel;
    }
    // An entity at regular times with few rows sharing both is a panel with some repeats, not events:
    // the repeats are told as such.
    if kind == Kind::Events && key.is_none() && frequency.is_some_and(|f| f != Frequency::Irregular) {
        if let (Some(e), Some(t)) = (&entity, &time) {
            if repeated_rows(&[by[e.as_str()], by[t.as_str()]], n) as f64 <= n as f64 * 0.05 {
                kind = Kind::Panel;
            }
        }
    }
    // A panel's entity is an identifier, or a category standing for one (regions by year).
    if kind == Kind::Panel && entity.as_ref().is_some_and(|e| !matches!(role.get(e.as_str()), Some(&Role::Id | &Role::Category))) {
        kind = Kind::Events;
    }
    // Times at no regular step are events, even when no two rows share one.
    if kind == Kind::Panel && frequency == Some(Frequency::Irregular) {
        kind = Kind::Events;
    }
    let within = match (&entity, &key, &time) {
        (Some(e), Some(k), Some(t)) if k.len() > 2 && k.contains(e) && k.contains(t) => k.iter().filter(|c| *c != t).cloned().collect(),
        (Some(e), _, _) => vec![e.clone()],
        _ => vec![],
    };
    let moment_repeats = match (&entity, &time) {
        (Some(e), Some(t)) if kind == Kind::Events => repeated_rows(&[by[e.as_str()], by[t.as_str()]], n),
        (None, Some(t)) if kind == Kind::Events => repeated_rows(&[by[t.as_str()]], n),
        _ => 0,
    };
    Shape { kind, rows: n, entity, entities, time, time_unit, frequency, span, periods, key, key_repeats, balanced, codes, within, moment_repeats }
}

pub fn plan_of(d: &Data) -> Plan {
    let r = roles(&d.columns, d.rows);
    let shape = shape_of(&d.columns, &r, d.rows);
    Plan { roles: r, shape }
}
