//! Checks of whole columns, beside the value-by-value ones: codes standing for
//! "missing", values at a bound, answers off their scale, text written several
//! ways, columns that repeat another, placeholder dates, stretches of missing
//! values, thin periods, and a level that changes for good from some date.
//!
//! Each returns issues: what was found, how many rows, a few example rows,
//! and, where it can be put as one, a condition that picks out those rows.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use indexmap::{IndexMap, IndexSet};
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::plan::{is_sentinel, Frequency, Kind, Shape};
use crate::stats::{is_integer, num_key, quantile, sorted_finite, to_precision};

#[derive(Clone, Debug, Serialize)]
pub struct Issue {
    pub kind: &'static str,
    /// 3: likely an error; 2: worth checking; 1: for context.
    pub weight: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column: Option<String>,
    /// Rows affected.
    pub count: usize,
    /// A few rows to show, in the order read.
    pub rows: Vec<usize>,
    /// What the words need.
    pub p: Map<String, Value>,
    /// A condition picking out the rows, for the grid's filter (DuckDB SQL).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// Where the full list is, for issues made of findings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drill: Option<Value>,
}

impl Issue {
    pub fn new(kind: &'static str, weight: u8, column: Option<&str>, count: usize, rows: Vec<usize>, p: Value) -> Issue {
        let p = match p {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        Issue { kind, weight, column: column.map(str::to_string), count, rows, p, condition: None, drill: None }
    }

    pub fn when(mut self, condition: String) -> Issue {
        self.condition = Some(condition);
        self
    }

    pub fn reason(&self) -> Option<&str> {
        self.p.get("reason").and_then(Value::as_str)
    }
}

/// A column's name in SQL.
pub fn q(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn lit(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

/// The civil date of a day counted from 1970-01-01.
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The day counted from 1970-01-01 of a civil date.
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// A day as yyyy-mm-dd, as JavaScript's toISOString().slice(0, 10).
pub fn iso(days: f64) -> String {
    let (y, m, d) = civil((days * 86_400_000.0).div_euclid(86_400_000.0) as i64);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Seconds since 1970 as yyyy-mm-dd hh:mm:ss, with milliseconds when there are any.
pub fn iso_time(secs: f64) -> String {
    let ms = (secs * 1000.0).floor() as i64;
    let day = ms.div_euclid(86_400_000);
    let rest = ms.rem_euclid(86_400_000);
    let (h, mi, s, milli) = (rest / 3_600_000, rest / 60_000 % 60, rest / 1000 % 60, rest % 1000);
    let date = iso(day as f64);
    if milli == 0 {
        format!("{date} {h:02}:{mi:02}:{s:02}")
    } else {
        format!("{date} {h:02}:{mi:02}:{s:02}.{milli:03}")
    }
}

/// A time value as a SQL literal, for a column of `dtype`.
pub fn time_literal(v: f64, dtype: &str) -> String {
    let d = dtype.to_ascii_uppercase();
    if d == "DATE" {
        format!("DATE '{}'", iso(v))
    } else if d.starts_with("TIMESTAMP") {
        format!("TIMESTAMP '{}'", iso_time(v))
    } else {
        num(v)
    }
}

/// A number as JavaScript writes it in text: 3, 0.015, -99.
pub fn num(x: f64) -> String {
    if is_integer(x) && x.abs() < 1e21 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

fn first_rows(mask: impl Fn(usize) -> bool, n: usize) -> Vec<usize> {
    (0..n).filter(|&i| mask(i)).take(50).collect()
}

/// Codes standing for "missing" (-99, 999 and the like): a value of that form,
/// on at least 3 rows, well outside the range of the column's other values.
/// Returns the issues, and the rows to treat as missing in other checks.
pub fn missing_codes(name: &str, v: &[f64]) -> (Vec<Issue>, HashSet<usize>) {
    let n = v.len();
    let mut counts: IndexMap<u64, (f64, usize)> = IndexMap::new();
    let mut whole = true;
    for &x in v {
        if !x.is_finite() {
            continue;
        }
        if whole && !is_integer(x) {
            whole = false;
        }
        if is_sentinel(x) {
            counts.entry(num_key(x)).or_insert((x, 0)).1 += 1;
        }
    }
    let mut issues = Vec::new();
    let mut masked = HashSet::new();
    if counts.is_empty() {
        return (issues, masked);
    }
    let others = sorted_finite(v.iter().copied().filter(|x| !counts.contains_key(&num_key(*x))));
    if others.len() < 10 {
        return (issues, masked);
    }
    let lo = quantile(&others, 0.001);
    let hi = quantile(&others, 0.999);
    let range = (hi - lo).max(1e-9);
    let other_negative = v.iter().any(|&x| x < 0.0 && !counts.contains_key(&num_key(x)));
    for &(s, k) in counts.values() {
        if k < 3 {
            continue;
        }
        // Small codes (-1, 98, 99) only in columns of whole numbers.
        if !whole && s.abs() < 999.0 {
            continue;
        }
        let outside = s < lo - 0.1 * range || s > hi + 0.1 * range || (s < 0.0 && lo >= 0.0);
        if !outside {
            continue;
        }
        // A negative code only where nothing else is negative.
        if s < 0.0 && other_negative {
            continue;
        }
        let rows = first_rows(|i| v[i] == s, n);
        for (i, &x) in v.iter().enumerate() {
            if x == s {
                masked.insert(i);
            }
        }
        issues.push(Issue::new("missing-code", 3, Some(name), k, rows, json!({ "value": s, "low": lo, "high": hi })).when(format!("{} = {}", q(name), num(s))));
    }
    (issues, masked)
}

/// Whether `x` is at the bound `edge`: equal but for how floats store decimals, or an optimizer stopping just short.
pub fn at_edge(x: f64, edge: f64) -> bool {
    (x - edge).abs() <= edge.abs() * 1e-5
}

/// Values at a bound: a continuous measure, where values seldom repeat, whose
/// lowest or highest value recurs on several rows. A round bound (-1 for a
/// total loss) is told for context.
pub fn at_bound(name: &str, v: &[f64]) -> Vec<Issue> {
    let n = v.len();
    let xs: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if xs.len() < 200 {
        return vec![];
    }
    let key = |x: f64| if x == 0.0 { 0.0 } else { to_precision(x, 7) };
    let mut distinct = HashSet::new();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &x in &xs {
        distinct.insert(num_key(key(x)));
        lo = lo.min(x);
        hi = hi.max(x);
    }
    // Continuous: nearly every value distinct.
    if (distinct.len() as f64) < xs.len() as f64 * 0.9 {
        return vec![];
    }
    let mut issues = Vec::new();
    for (raw, side) in [(lo, "low"), (hi, "high")] {
        let edge = key(raw);
        // Zero is a value of its own, not a bound.
        if edge == 0.0 {
            continue;
        }
        let k = xs.iter().filter(|&&x| at_edge(x, edge)).count();
        if k < 3 {
            continue;
        }
        let rows = first_rows(|i| at_edge(v[i], edge), n);
        issues.push(
            Issue::new("at-bound", if is_integer(edge) { 1 } else { 2 }, Some(name), k, rows, json!({ "value": edge, "side": side }))
                .when(format!("abs({} - ({})) <= {}", q(name), num(edge), num(edge.abs() * 1e-5))),
        );
    }
    issues
}

/// Bounds in many columns, as a winsorized dataset has: one issue naming them.
pub fn bounds_together(issues: Vec<Issue>) -> Vec<Issue> {
    let columns: IndexSet<String> = issues.iter().filter(|i| i.kind == "at-bound").filter_map(|i| i.column.clone()).collect();
    if columns.len() < 3 {
        return issues;
    }
    let (bounds, mut rest): (Vec<Issue>, Vec<Issue>) = issues.into_iter().partition(|i| i.kind == "at-bound");
    let count = bounds.iter().map(|i| i.count).sum();
    let rows: Vec<usize> = bounds.iter().flat_map(|i| i.rows.iter().copied()).take(50).collect();
    let pairs: Vec<Value> = bounds.iter().map(|i| json!([i.column, i.p.get("value")])).collect();
    let cols: Vec<&String> = columns.iter().collect();
    rest.push(Issue::new("at-bound", 1, Some(cols[0]), count, rows, json!({ "columns": cols, "bounds": pairs })));
    rest
}

/// Answers outside a column's scale: values on few rows beyond the range of the common ones.
pub fn off_scale(name: &str, v: &[f64]) -> Vec<Issue> {
    let mut counts: IndexMap<u64, (f64, usize)> = IndexMap::new();
    for &x in v {
        if x.is_finite() {
            counts.entry(num_key(x)).or_insert((x, 0)).1 += 1;
        }
    }
    let counts: Vec<(f64, usize)> = counts.into_values().collect();
    off_scale_from(name, &counts, |values| first_rows(|i| values.contains(&v[i]), v.len()))
}

/// Answers off their scale, from how often each value occurs (in the order first seen).
pub fn off_scale_from(name: &str, counts: &[(f64, usize)], rows_of: impl Fn(&[f64]) -> Vec<usize>) -> Vec<Issue> {
    let finite: usize = counts.iter().map(|c| c.1).sum();
    let f = finite as f64;
    let common: Vec<f64> = counts.iter().filter(|c| c.1 as f64 >= f * 0.005).map(|c| c.0).collect();
    if common.len() < 3 {
        return vec![];
    }
    let lo = common.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = common.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let count_of = |x: f64| counts.iter().find(|c| c.0 == x).map_or(0, |c| c.1);
    // A scale has both its ends in common use; a count tapers off.
    if (count_of(lo) as f64) < f * 0.02 || (count_of(hi) as f64) < f * 0.02 {
        return vec![];
    }
    let off: Vec<(f64, usize)> = counts.iter().copied().filter(|&(x, k)| (x < lo || x > hi) && (k as f64) < f * 0.005).collect();
    if off.is_empty() {
        return vec![];
    }
    let mut values: Vec<f64> = off.iter().map(|o| o.0).collect();
    values.sort_by(|a, b| a.total_cmp(b));
    let count = off.iter().map(|o| o.1).sum();
    let list = values.iter().map(|&x| num(x)).collect::<Vec<_>>().join(", ");
    vec![Issue::new("off-scale", 3, Some(name), count, rows_of(&values), json!({ "values": values, "low": lo, "high": hi })).when(format!("{} IN ({list})", q(name)))]
}

static NUMBER_TEXT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[\s$€£¥(+-]*[0-9][0-9,]*\.?[0-9]*\s*%?\)?\s*$").unwrap());

/// Whether text reads as a number: 1,234.5, (12), $3, 45%.
pub fn number_text(s: &str) -> bool {
    NUMBER_TEXT.is_match(s)
}

fn normal(s: &str) -> String {
    let lower = s.trim().to_lowercase();
    let spaced = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    spaced.chars().filter(|c| !matches!(c, '.' | ',' | '-' | '_' | '\'' | '"')).collect()
}

/// Edit distance in UTF-16 units, given up past `most`.
fn distance(a: &str, b: &str, most: usize) -> usize {
    let a: Vec<u16> = a.encode_utf16().collect();
    let b: Vec<u16> = b.encode_utf16().collect();
    if a.len().abs_diff(b.len()) > most {
        return most + 1;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        let mut low = i;
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1]));
            low = low.min(cur[j]);
        }
        if low > most {
            return most + 1;
        }
        prev = cur;
    }
    prev[b.len()]
}

fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

/// Text written several ways, rare spellings close to a common value, and numbers kept as text.
pub fn text_checks(name: &str, texts: &[Option<String>]) -> Vec<Issue> {
    let mut counts: IndexMap<&str, usize> = IndexMap::new();
    for s in texts.iter().flatten() {
        if !s.is_empty() {
            *counts.entry(s.as_str()).or_insert(0) += 1;
        }
    }
    let counts: Vec<(String, usize)> = counts.into_iter().map(|(s, k)| (s.to_string(), k)).collect();
    text_checks_from(name, &counts, |keep| first_rows(|i| texts[i].as_deref().is_some_and(&keep), texts.len()))
}

/// The text checks, from how often each value occurs (in the order first seen).
pub fn text_checks_from(name: &str, counts: &[(String, usize)], rows_of: impl Fn(&dyn Fn(&str) -> bool) -> Vec<usize>) -> Vec<Issue> {
    let mut issues = Vec::new();
    if counts.is_empty() {
        return issues;
    }
    let total: usize = counts.iter().map(|c| c.1).sum();

    // Numbers kept as text: nearly every value reads as a number.
    let numeric: usize = counts.iter().filter(|(s, _)| number_text(s)).map(|c| c.1).sum();
    if numeric as f64 >= total as f64 * 0.95 && counts.len() > 12 {
        let bad: Vec<&(String, usize)> = counts.iter().filter(|(s, _)| !number_text(s)).collect();
        let set: HashSet<&str> = bad.iter().map(|b| b.0.as_str()).collect();
        let others: Vec<&str> = bad.iter().take(5).map(|b| b.0.as_str()).collect();
        issues.push(Issue::new(
            "numbers-as-text",
            if bad.is_empty() { 1 } else { 2 },
            Some(name),
            bad.iter().map(|b| b.1).sum(),
            rows_of(&|x| set.contains(x)),
            json!({ "others": others }),
        ));
        return issues;
    }
    if counts.len() > 2000 {
        return issues;
    }

    // The same value written several ways.
    let mut by_form: IndexMap<String, Vec<(String, usize)>> = IndexMap::new();
    for (s, k) in counts {
        let f = normal(s);
        if f.is_empty() {
            continue;
        }
        by_form.entry(f).or_default().push((s.clone(), *k));
    }
    // Each form's spellings, most common first (sorted in place, as the forms below see them).
    for l in by_form.values_mut() {
        if l.len() > 1 {
            l.sort_by(|a, b| b.1.cmp(&a.1));
        }
    }
    let mut groups: Vec<Vec<(String, usize)>> = by_form.values().filter(|l| l.len() > 1).cloned().collect();
    if !groups.is_empty() {
        let odd: IndexSet<String> = groups.iter().flat_map(|l| l[1..].iter().map(|x| x.0.clone())).collect();
        let tail = |l: &Vec<(String, usize)>| l[1..].iter().map(|x| x.1).sum::<usize>();
        let count = groups.iter().map(tail).sum();
        groups.sort_by_key(|l| std::cmp::Reverse(tail(l)));
        groups.truncate(5);
        let condition = format!("{} IN ({})", q(name), odd.iter().take(50).map(|s| lit(s)).collect::<Vec<_>>().join(", "));
        issues.push(Issue::new("text-variants", 3, Some(name), count, rows_of(&|x| odd.contains(x)), json!({ "groups": groups })).when(condition));
    }

    // Rare spellings near a common value: in columns of categories.
    if counts.len() <= 300 {
        let forms: Vec<(String, usize, String)> = by_form.iter().map(|(f, l)| (f.clone(), l.iter().map(|x| x.1).sum(), l[0].0.clone())).collect();
        let rare_at = 3f64.max(total as f64 * 0.0005);
        let mut found: Vec<(String, usize, String, usize)> = Vec::new();
        for (f, k, raw) in forms.iter().filter(|(f, k, _)| *k as f64 <= rare_at && utf16_len(f) >= 4) {
            let most = if utf16_len(f) >= 8 { 2 } else { 1 };
            let mut near: Vec<&(String, usize, String)> = forms.iter().filter(|(g, m, _)| *m >= k * 20 && g != f && distance(f, g, 2) <= most).collect();
            near.sort_by(|a, b| b.1.cmp(&a.1));
            if let Some(n) = near.first() {
                found.push((raw.clone(), *k, n.2.clone(), n.1));
            }
        }
        if !found.is_empty() {
            let set: HashSet<String> = found.iter().map(|f| f.0.clone()).collect();
            let condition = format!("{} IN ({})", q(name), found.iter().map(|f| lit(&f.0)).collect::<Vec<_>>().join(", "));
            let pairs: Vec<Value> = found.iter().take(5).map(|f| json!([f.0, f.1, f.2, f.3])).collect();
            issues.push(Issue::new("misspelt", 3, Some(name), found.iter().map(|f| f.1).sum(), rows_of(&|x| set.contains(x)), json!({ "pairs": pairs })).when(condition));
        }
    }
    issues
}

/// Columns equal to another in every row, and columns with one value throughout.
pub fn same_columns(columns: &[(&str, &[f64])]) -> Vec<Issue> {
    let mut copies: IndexMap<String, Vec<String>> = IndexMap::new();
    let mut issues = Vec::new();
    let mut seen: Vec<(&str, &[f64])> = Vec::new();
    let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y || (x.is_nan() && y.is_nan()));
    for &(name, v) in columns {
        let mut first = f64::NAN;
        let mut one = true;
        let mut finite = 0usize;
        for &x in v {
            if !x.is_finite() {
                continue;
            }
            finite += 1;
            if first.is_nan() {
                first = x;
            } else if x != first {
                one = false;
                break;
            }
        }
        if one && finite as f64 >= v.len() as f64 * 0.5 && finite > 0 {
            issues.push(Issue::new("constant", 1, Some(name), finite, vec![], json!({ "value": first })));
            continue;
        }
        // Columns mostly missing match each other in their missing values; they say nothing here.
        let filled = v.iter().filter(|x| x.is_finite()).count();
        if (filled as f64) < v.len() as f64 * 0.5 {
            continue;
        }
        match seen.iter().find(|(_, o)| same(o, v)) {
            Some((other, _)) => copies.entry(other.to_string()).or_default().push(name.to_string()),
            None => seen.push((name, v)),
        }
    }
    let n = columns.first().map_or(0, |c| c.1.len());
    for (first, others) in copies {
        issues.push(Issue::new("identical", 2, Some(&others[0]), n, vec![], json!({ "other": first, "others": others })));
    }
    issues
}

/// Dates often used for "unknown": 1900-01-01, 9999-12-31 and the like.
fn placeholders() -> [f64; 10] {
    [(1800, 1, 1), (1899, 12, 30), (1899, 12, 31), (1900, 1, 1), (1901, 1, 1), (1970, 1, 1), (2099, 12, 31), (2100, 1, 1), (2999, 12, 31), (9999, 12, 31)]
        .map(|(y, m, d)| days_from_civil(y, m, d) as f64)
}

/// For a column of dates or times: the placeholder day a value stands for (far outside `span`), else None.
pub fn placeholder_of(dtype: &str, span: Option<(f64, f64)>) -> Option<impl Fn(f64) -> Option<f64>> {
    let d = dtype.to_ascii_uppercase();
    if !(d.starts_with("DATE") || d.starts_with("TIMESTAMP")) {
        return None;
    }
    let ts = d.starts_with("TIMESTAMP");
    let to_day = move |x: f64| if ts { (x / 86_400.0).floor() } else { x };
    let (lo, hi) = span.map_or((f64::NEG_INFINITY, f64::INFINITY), |(a, b)| (to_day(a), to_day(b)));
    let list = placeholders();
    Some(move |x: f64| {
        let d = to_day(x);
        (list.contains(&d) && (d < lo - 366.0 || d > hi + 366.0)).then_some(d)
    })
}

pub fn placeholder_issue(name: &str, dtype: &str, d: f64, count: usize, rows: Vec<usize>) -> Issue {
    let condition = if dtype.to_ascii_uppercase().starts_with("TIMESTAMP") {
        format!("CAST({} AS DATE) = DATE '{}'", q(name), iso(d))
    } else {
        format!("{} = DATE '{}'", q(name), iso(d))
    };
    Issue::new("placeholder-date", 3, Some(name), count, rows, json!({ "date": iso(d) })).when(condition)
}

/// Dates far from the others that stand for "unknown".
pub fn placeholder_dates(name: &str, dtype: &str, v: &[f64], span: Option<(f64, f64)>) -> (Vec<Issue>, HashSet<usize>) {
    let mut masked = HashSet::new();
    let Some(day) = placeholder_of(dtype, span) else { return (vec![], masked) };
    let mut counts: IndexMap<u64, (f64, usize, Vec<usize>)> = IndexMap::new();
    for (i, &x) in v.iter().enumerate() {
        let Some(d) = day(x) else { continue };
        let e = counts.entry(num_key(d)).or_insert((d, 0, vec![]));
        e.1 += 1;
        if e.2.len() < 50 {
            e.2.push(i);
        }
        masked.insert(i);
    }
    (counts.into_values().map(|(d, k, rows)| placeholder_issue(name, dtype, d, k, rows)).collect(), masked)
}

/// Rows in time order, grouped into periods: each distinct time, or equal runs of rows when there are many.
struct Periods {
    order: Vec<usize>,
    bins: Vec<(usize, usize)>,
    starts: Vec<f64>,
}

fn periods_of(t: &[f64], span: Option<(f64, f64)>) -> Periods {
    let mut order: Vec<usize> = (0..t.len()).filter(|&i| t[i].is_finite() && span.is_none_or(|(a, b)| t[i] >= a && t[i] <= b)).collect();
    order.sort_by(|&a, &b| t[a].total_cmp(&t[b]));
    let mut bins = Vec::new();
    let mut starts = Vec::new();
    let distinct: Vec<usize> = (0..order.len()).filter(|&k| k == 0 || t[order[k]] != t[order[k - 1]]).collect();
    if distinct.len() <= 600 {
        for j in 0..distinct.len() {
            bins.push((distinct[j], if j + 1 < distinct.len() { distinct[j + 1] } else { order.len() }));
            starts.push(t[order[distinct[j]]]);
        }
    } else {
        // About 300 runs of rows, each starting at a new time.
        let per = order.len().div_ceil(300);
        let mut a = 0;
        while a < order.len() {
            let mut b = order.len().min(a + per);
            while b < order.len() && t[order[b]] == t[order[b - 1]] {
                b += 1;
            }
            bins.push((a, b));
            starts.push(t[order[a]]);
            a = b;
        }
    }
    Periods { order, bins, starts }
}

/// A column missing in every row for a stretch of time, while filled elsewhere; or missing nearly everywhere.
pub fn missing_stretches(columns: &[(&str, &[f64])], time: Option<(&str, &str, &[f64])>, span: Option<(f64, f64)>) -> Vec<Issue> {
    let mut issues = Vec::new();
    let mut mostly: Vec<(String, f64)> = Vec::new();
    let n = columns.first().map_or(0, |c| c.1.len());
    let p = time.map(|(_, _, t)| periods_of(t, span));
    for &(name, v) in columns {
        let missing = v.iter().filter(|x| x.is_nan()).count();
        if missing == 0 {
            continue;
        }
        if let (Some(p), Some((tname, dtype, _))) = (&p, time) {
            if p.bins.len() >= 10 {
                let share: Vec<f64> = p.bins.iter().map(|&(a, b)| (a..b).filter(|&k| v[p.order[k]].is_nan()).count() as f64 / (b - a) as f64).collect();
                // The longest run of periods missing in every row.
                let mut best: Option<(usize, usize)> = None;
                let mut j = 0;
                while j < share.len() {
                    if share[j] < 0.98 {
                        j += 1;
                        continue;
                    }
                    let mut e = j;
                    while e < share.len() && share[e] >= 0.98 {
                        e += 1;
                    }
                    if best.is_none_or(|(a, b)| e - j > b - a) {
                        best = Some((j, e));
                    }
                    j = e;
                }
                if let Some((a, b)) = best {
                    let outside: Vec<f64> = share.iter().enumerate().filter(|(j, _)| *j < a || *j >= b).map(|x| *x.1).collect();
                    let filled = if outside.is_empty() { 0.0 } else { 1.0 - outside.iter().sum::<f64>() / outside.len() as f64 };
                    if (b - a) as f64 >= 3f64.max(share.len() as f64 * 0.01) && filled >= 0.5 {
                        let from = p.starts[a];
                        let last = (b < p.starts.len()).then(|| p.starts[b]);
                        let rows: usize = (a..b).map(|j| p.bins[j].1 - p.bins[j].0).sum();
                        let end = (p.bins[a].0 + 50).min(p.bins[b - 1].1);
                        let mut condition = format!("{} IS NULL AND {} >= {}", q(name), q(tname), time_literal(from, dtype));
                        if let Some(l) = last {
                            condition += &format!(" AND {} < {}", q(tname), time_literal(l, dtype));
                        }
                        issues.push(
                            Issue::new(
                                "missing-stretch",
                                2,
                                Some(name),
                                rows,
                                p.order[p.bins[a].0..end].to_vec(),
                                json!({ "from": from, "to": p.starts[b - 1], "time": tname, "dtype": dtype, "before": a == 0, "after": b == share.len() }),
                            )
                            .when(condition),
                        );
                        continue;
                    }
                }
            }
        }
        if missing as f64 >= n as f64 * 0.9 {
            mostly.push((name.to_string(), missing as f64 / n as f64));
        }
    }
    // Mostly missing columns: one issue for them all.
    if mostly.len() == 1 {
        let (name, share) = &mostly[0];
        issues.push(
            Issue::new("mostly-missing", 1, Some(name), crate::stats::round(share * n as f64) as usize, vec![], json!({ "share": share, "columns": [name] }))
                .when(format!("{} IS NULL", q(name))),
        );
    } else if mostly.len() > 1 {
        let share = mostly.iter().map(|m| m.1).fold(f64::INFINITY, f64::min);
        let cols: Vec<&String> = mostly.iter().map(|m| &m.0).collect();
        issues.push(Issue::new("mostly-missing", 1, None, mostly.len(), vec![], json!({ "columns": cols, "share": share })));
    }
    issues
}

/// A panel's periods with far fewer rows than the entities present then, and entities with periods missing inside their span.
pub fn coverage(shape: &Shape, entity: Option<&[f64]>, time: Option<(&str, &str, &[f64])>) -> Vec<Issue> {
    let (Some((tname, dtype, t)), Some(entity)) = (time, entity) else { return vec![] };
    if shape.kind != Kind::Panel || shape.frequency.is_none() || shape.frequency == Some(Frequency::Irregular) {
        return vec![];
    }
    let span = shape.span;
    // Only a panel that mostly fills its grid of entities by periods.
    if shape.balanced.is_some_and(|b| b < 0.2) && shape.frequency == Some(Frequency::Regular) {
        return vec![];
    }
    let mut per: HashMap<u64, usize> = HashMap::new();
    let mut times: Vec<f64> = Vec::new();
    for &x in t {
        if x.is_finite() && span.is_none_or(|(a, b)| x >= a && x <= b) {
            let e = per.entry(num_key(x)).or_insert(0);
            if *e == 0 {
                times.push(x);
            }
            *e += 1;
        }
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let index: HashMap<u64, usize> = times.iter().enumerate().map(|(j, &x)| (num_key(x), j)).collect();
    let mut seen: IndexMap<u64, HashSet<usize>> = IndexMap::new();
    for i in 0..t.len() {
        let Some(&j) = index.get(&num_key(t[i])) else { continue };
        if entity[i].is_nan() {
            continue;
        }
        seen.entry(num_key(entity[i])).or_default().insert(j);
    }
    let mut holes = 0;
    let mut with_holes = 0;
    // How many entities are present at each period: between their first and last.
    let mut alive = vec![0f64; times.len() + 1];
    for s in seen.values() {
        let lo = *s.iter().min().unwrap();
        let hi = *s.iter().max().unwrap();
        if hi - lo + 1 > s.len() {
            holes += hi - lo + 1 - s.len();
            with_holes += 1;
        }
        alive[lo] += 1.0;
        alive[hi + 1] -= 1.0;
    }
    for j in 1..times.len() {
        alive[j] += alive[j - 1];
    }
    if holes as f64 > t.len() as f64 * 0.25 {
        return vec![];
    }
    let mut issues = Vec::new();
    let count_at = |x: f64| per[&num_key(x)];
    // Thin periods: far fewer rows than the entities present then, not counting the first and last few.
    let edge = 1usize.max((times.len() as f64 * 0.02).floor() as usize);
    let thin: Vec<(usize, f64)> =
        times.iter().enumerate().filter(|&(j, &x)| j >= edge && j + edge < times.len() && alive[j] >= 20.0 && (count_at(x) as f64) < alive[j] * 0.5).map(|(j, &x)| (j, x)).collect();
    if !thin.is_empty() && thin.len() as f64 <= times.len() as f64 * 0.2 {
        let set: HashSet<u64> = thin.iter().map(|&(_, x)| num_key(x)).collect();
        let periods: Vec<Value> = thin.iter().take(6).map(|&(j, x)| json!([x, count_at(x), alive[j]])).collect();
        let list = thin.iter().take(50).map(|&(_, x)| time_literal(x, dtype)).collect::<Vec<_>>().join(", ");
        issues.push(
            Issue::new(
                "thin-periods",
                2,
                Some(tname),
                thin.iter().map(|&(_, x)| count_at(x)).sum(),
                first_rows(|i| set.contains(&num_key(t[i])), t.len()),
                json!({ "periods": periods, "more": thin.len().saturating_sub(6), "entity": shape.entity, "frequency": shape.frequency, "dtype": dtype }),
            )
            .when(format!("{} IN ({list})", q(tname))),
        );
    }
    if with_holes > 0 {
        issues.push(Issue::new("gaps", 1, shape.entity.as_deref(), holes, vec![], json!({ "entities": with_holes, "of": seen.len(), "frequency": shape.frequency })));
    }
    issues
}

/// A level that changes for good from some time: in time order, the column's
/// typical value (on a log scale for positive amounts) steps up or down
/// between neighbouring stretches far more than it moves anywhere else, and stays there.
pub fn level_shifts(columns: &[(&str, &[f64])], time: (&str, &str, &[f64]), span: Option<(f64, f64)>, entity: Option<&[f64]>) -> Vec<Issue> {
    let (tname, dtype, t) = time;
    let p = periods_of(t, span);
    if p.bins.len() < 20 {
        return vec![];
    }
    // Each column on its own thread, in column order.
    use rayon::prelude::*;
    columns
        .par_iter()
        .filter_map(|&(name, v)| {
                let step = (v.len() / 5000).max(1);
                let (mut pos, mut fin) = (0usize, 0usize);
                for i in (0..v.len()).step_by(step) {
                    if v[i].is_finite() {
                        fin += 1;
                        if v[i] > 0.0 {
                            pos += 1;
                        }
                    }
                }
                if fin == 0 || (pos as f64 / fin as f64) < 0.99 {
                    return None;
                }
                // Each period's median of log values, as a change from each entity's own median when rows are grouped.
                let mut centre: HashMap<u64, f64> = HashMap::new();
                if let Some(e) = entity {
                    let mut by_e: HashMap<u64, Vec<f64>> = HashMap::new();
                    for i in 0..v.len() {
                        if v[i] > 0.0 && !e[i].is_nan() {
                            by_e.entry(num_key(e[i])).or_default().push(v[i].ln());
                        }
                    }
                    for (k, mut l) in by_e {
                        l.sort_by(|a, b| a.total_cmp(b));
                        centre.insert(k, l[l.len() / 2]);
                    }
                }
                let med: Vec<f64> = p
                    .bins
                    .iter()
                    .map(|&(a, b)| {
                        let mut xs: Vec<f64> = (a..b)
                            .map(|k| p.order[k])
                            .filter(|&i| v[i] > 0.0)
                            .map(|i| v[i].ln() - entity.map_or(0.0, |e| centre.get(&num_key(e[i])).copied().unwrap_or(0.0)))
                            .collect();
                        xs.sort_by(|a, b| a.total_cmp(b));
                        if xs.is_empty() { f64::NAN } else { xs[xs.len() / 2] }
                    })
                    .collect();
                let ok: Vec<(f64, usize)> = med.iter().enumerate().filter(|(_, x)| x.is_finite()).map(|(j, &x)| (x, j)).collect();
                if ok.len() < 20 {
                    return None;
                }
                let m: Vec<f64> = ok.iter().map(|o| o.0).collect();
                let mut steps: Vec<f64> = (1..m.len()).map(|j| (m[j] - m[j - 1]).abs()).collect();
                steps.sort_by(|a, b| a.total_cmp(b));
                let noise = (steps[steps.len() / 2] * 1.4826).max(0.01);
                let w = 3usize.max(8usize.min(m.len() / 8));
                let window = |a: usize, b: usize| {
                    let mut s = m[a..b].to_vec();
                    s.sort_by(|x, y| x.total_cmp(y));
                    s[(b - a) / 2]
                };
                let mut best: (Option<usize>, f64, f64) = (None, 0.0, 0.0);
                for k in w..=m.len() - w {
                    let jump = window(k, k + w) - window(k - w, k);
                    let score = jump.abs() / noise;
                    if score > best.2 {
                        best = (Some(k), jump, score);
                    }
                }
                let (Some(k), jump, score) = best else { return None };
                if score < 15.0 || jump.abs() < 3f64.ln() {
                    return None;
                }
                // It lasts: the whole stretch after differs from the whole stretch before by most of the jump.
                let before = window(0, k);
                let after = window(k, m.len());
                if (after - before).abs() < jump.abs() * 0.6 {
                    return None;
                }
                let ratio = (after - before).exp();
                let p10 = crate::stats::round(ratio.log10());
                let shift = (p10 != 0.0 && (ratio.log10() - p10).abs() < 0.15).then(|| 10f64.powf(p10));
                let bin = ok[k].1;
                let from = p.starts[bin];
                let rows: Vec<usize> = (p.bins[bin].0..p.bins[bin].1).take(50).map(|k| p.order[k]).collect();
                // Rows from that time on, as the condition picks them out.
                let count = t.iter().filter(|&&x| x >= from).count();
                Some(
                    Issue::new(
                        "level-shift",
                        if shift.is_some() { 3 } else { 2 },
                        Some(name),
                        count,
                        rows,
                        json!({ "from": from, "ratio": ratio, "shift": shift, "time": tname, "dtype": dtype }),
                    )
                    .when(format!("{} >= {}", q(tname), time_literal(from, dtype))),
                )
        })
        .collect()
}
