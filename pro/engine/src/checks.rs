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
        // Small codes (-1, 98, 99) only in columns of whole numbers, or, negative, where nothing else is.
        if !whole && s.abs() < 999.0 && !(s < 0.0 && !other_negative) {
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

/// The length of a code written in digits padded with zeros, as most of a
/// column's values are: nearly all digits, most of one length of at least
/// three, and some of those starting with a zero (so the zeros are written).
pub fn padded_length<'a>(counts: impl Iterator<Item = (&'a str, usize)>) -> Option<usize> {
    let (mut total, mut digits) = (0usize, 0usize);
    let mut by_len: HashMap<usize, (usize, usize)> = HashMap::new();
    for (s, k) in counts {
        total += k;
        if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
            digits += k;
            let e = by_len.entry(s.len()).or_insert((0, 0));
            e.0 += k;
            if s.starts_with('0') {
                e.1 += k;
            }
        }
    }
    let (&len, &(k, zeros)) = by_len.iter().max_by_key(|(_, (k, _))| *k)?;
    (len >= 3 && digits as f64 >= total as f64 * 0.95 && k as f64 >= digits as f64 * 0.8 && zeros as f64 >= k as f64 * 0.02).then_some(len)
}

/// Codes written in padded digits with some shorter than the rest: leading zeros lost
/// (as when a column passes through a spreadsheet or is read as numbers).
pub fn zeros_lost(name: &str, counts: &[(String, usize)], rows_of: impl Fn(&dyn Fn(&str) -> bool) -> Vec<usize>) -> Option<Issue> {
    let len = padded_length(counts.iter().map(|(s, k)| (s.as_str(), *k)))?;
    let short = |s: &str| !s.is_empty() && s.len() < len && s.bytes().all(|b| b.is_ascii_digit());
    let shorts: Vec<&(String, usize)> = counts.iter().filter(|(s, _)| short(s)).collect();
    if shorts.is_empty() {
        return None;
    }
    let present: HashSet<&str> = counts.iter().map(|(s, _)| s.as_str()).collect();
    let padded = |s: &str| format!("{}{s}", "0".repeat(len - s.len()));
    // The same code also written in full: one thing under two names.
    let both = shorts.iter().filter(|(s, _)| present.contains(padded(s).as_str())).count();
    let examples: Vec<Value> = shorts.iter().take(3).map(|(s, _)| json!([s, padded(s)])).collect();
    // Counted in codes, as the whole file's dictionary counts them too.
    Some(
        Issue::new("zeros-lost", 3, Some(name), shorts.len(), rows_of(&|x| short(x)), json!({ "length": len, "examples": examples, "both": both }))
            .when(format!("length({c}) < {len} AND regexp_full_match({c}, '[0-9]+')", c = q(name))),
    )
}

/// An identifier column's check: codes padded with zeros, some written without.
pub fn id_checks(name: &str, texts: &[Option<String>]) -> Option<Issue> {
    let mut counts: IndexMap<&str, usize> = IndexMap::new();
    for s in texts.iter().flatten() {
        if !s.is_empty() {
            *counts.entry(s.as_str()).or_insert(0) += 1;
        }
    }
    let counts: Vec<(String, usize)> = counts.into_iter().map(|(s, k)| (s.to_string(), k)).collect();
    zeros_lost(name, &counts, |keep| first_rows(|i| texts[i].as_deref().is_some_and(&keep), texts.len()))
}

/// The text checks, from how often each value occurs (in the order first seen).
pub fn text_checks_from(name: &str, counts: &[(String, usize)], rows_of: impl Fn(&dyn Fn(&str) -> bool) -> Vec<usize>) -> Vec<Issue> {
    let mut issues = Vec::new();
    if counts.is_empty() {
        return issues;
    }
    let total: usize = counts.iter().map(|c| c.1).sum();

    // Codes written in padded digits are text on purpose: only zeros lost are worth telling.
    if padded_length(counts.iter().map(|(s, k)| (s.as_str(), *k))).is_some() {
        issues.extend(zeros_lost(name, counts, rows_of));
        return issues;
    }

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
        // Every variant with the form most written, for a fix: not only the groups shown.
        let map: Vec<(String, String)> = by_form.values().filter(|l| l.len() > 1).flat_map(|l| l[1..].iter().map(|x| (x.0.clone(), l[0].0.clone()))).take(500).collect();
        issues.push(Issue::new("text-variants", 3, Some(name), count, rows_of(&|x| odd.contains(x)), json!({ "groups": groups, "map": map })).when(condition));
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
            let map: Vec<(&String, &String)> = found.iter().take(500).map(|f| (&f.0, &f.2)).collect();
            issues.push(Issue::new("misspelt", 3, Some(name), found.iter().map(|f| f.1).sum(), rows_of(&|x| set.contains(x)), json!({ "pairs": pairs, "map": map })).when(condition));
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
    // Crowded periods: far more rows for each entity present than usual, as when a period was added twice.
    let ratio = |j: usize, x: f64| count_at(x) as f64 / alive[j].max(1.0);
    let ratios: Vec<f64> = times.iter().enumerate().filter(|&(j, _)| alive[j] >= 20.0).map(|(j, &x)| ratio(j, x)).collect();
    if ratios.len() >= 10 {
        let usual = crate::stats::median_of(ratios.iter().copied());
        let crowded: Vec<(usize, f64)> =
            times.iter().enumerate().filter(|&(j, &x)| alive[j] >= 20.0 && ratio(j, x) > usual * 1.5 && count_at(x) as f64 - alive[j] * usual >= 20.0).map(|(j, &x)| (j, x)).collect();
        if !crowded.is_empty() && crowded.len() as f64 <= times.len() as f64 * 0.1 {
            let set: HashSet<u64> = crowded.iter().map(|&(_, x)| num_key(x)).collect();
            let periods: Vec<Value> = crowded.iter().take(6).map(|&(j, x)| json!([x, count_at(x), (alive[j] * usual).round()])).collect();
            let list = crowded.iter().take(50).map(|&(_, x)| time_literal(x, dtype)).collect::<Vec<_>>().join(", ");
            issues.push(
                Issue::new(
                    "crowded-periods",
                    2,
                    Some(tname),
                    crowded.iter().map(|&(j, x)| count_at(x) - (alive[j] * usual).round() as usize).sum(),
                    first_rows(|i| set.contains(&num_key(t[i])), t.len()),
                    json!({ "periods": periods, "more": crowded.len().saturating_sub(6), "entity": shape.entity, "frequency": shape.frequency, "dtype": dtype }),
                )
                .when(format!("{} IN ({list})", q(tname))),
            );
        }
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

/// Orders between columns that hold in nearly every row (low ≤ high, bid ≤
/// ask, start ≤ end), and the few rows that break them. Only pairs whose
/// values overlap, so the order is not given by their ranges alone, and, for
/// numbers, whose gap is small beside their size (bounds of one quantity).
/// Columns are `(name, dtype, values)`; only those of one dtype are compared.
/// A rule between two columns by name: (lower, upper).
pub type Pair = (String, String);

/// Returns the issues, the rules kept in every row (as told), and every rule found, kept or broken, unreduced.
pub fn order_rules(columns: &[(&str, &str, &[f64])]) -> (Vec<Issue>, Vec<Pair>, Vec<Pair>) {
    use rayon::prelude::*;
    let columns = &columns[..columns.len().min(60)];
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    // One quantity in several columns, by period or by place (y2001, y2002; ret1, ret2): an
    // order between them is a trend, and a year that falls is no mistake.
    let stem = |s: &str| -> Option<String> { s.chars().any(|c| c.is_ascii_digit()).then(|| s.chars().filter(|c| !c.is_ascii_digit()).collect()) };
    for a in 0..columns.len() {
        for b in a + 1..columns.len() {
            let same_stem = stem(columns[a].0).is_some() && stem(columns[a].0) == stem(columns[b].0);
            if columns[a].1 == columns[b].1 && !same_stem {
                pairs.push((a, b));
            }
        }
    }
    // Each column's 10th and 90th percentiles, from at most 20,000 of its values spread through it.
    let ends: Vec<(f64, f64)> = columns
        .par_iter()
        .map(|c| {
            let step = (c.2.len() / 20_000).max(1);
            let s = sorted_finite(c.2.iter().step_by(step).copied());
            if s.is_empty() { (f64::NAN, f64::NAN) } else { (quantile(&s, 0.1), quantile(&s, 0.9)) }
        })
        .collect();
    // Each rule found: (lower column, upper column, rows breaking it, rows compared).
    let found: Vec<(usize, usize, Vec<usize>, usize)> = pairs
        .par_iter()
        .filter_map(|&(a, b)| {
            let (x, y) = (columns[a].2, columns[b].2);
            let (mut both, mut le, mut ge, mut lt, mut gt) = (0usize, 0usize, 0usize, 0usize, 0usize);
            for (i, (&u, &v)) in x.iter().zip(y).enumerate() {
                if u.is_finite() && v.is_finite() {
                    both += 1;
                    le += usize::from(u <= v);
                    ge += usize::from(u >= v);
                    lt += usize::from(u < v);
                    gt += usize::from(u > v);
                }
                // Most pairs show no order within their first rows: no need to read on.
                if i == 4095 && both >= 1000 && (both - le).min(both - ge) * 100 > both {
                    return None;
                }
            }
            if both < 200 {
                return None;
            }
            let (lo, hi, holds, strict) = if le >= ge { (a, b, le, lt) } else { (b, a, ge, gt) };
            let broken = both - holds;
            if broken as f64 > both as f64 * 0.005 || (strict as f64) < both as f64 * 0.2 {
                return None;
            }
            // The ranges overlap: the lower column's upper values reach past the upper one's lower values.
            if !(ends[lo].1 > ends[hi].0) {
                return None;
            }
            let (l, h) = (columns[lo].2, columns[hi].2);
            if !columns[lo].1.to_ascii_uppercase().starts_with("DATE") && !columns[lo].1.to_ascii_uppercase().starts_with("TIMESTAMP") {
                let gaps = sorted_finite(l.iter().zip(h).filter(|(u, v)| u.is_finite() && v.is_finite()).take(20_000).map(|(&u, &v)| (v - u).abs() / u.abs().max(v.abs()).max(f64::MIN_POSITIVE)));
                if gaps.is_empty() || quantile(&gaps, 0.5) > 0.25 {
                    return None;
                }
            }
            let rows: Vec<usize> = (0..l.len()).filter(|&i| l[i].is_finite() && h[i].is_finite() && l[i] > h[i]).collect();
            Some((lo, hi, rows, both))
        })
        .collect();
    let found: Vec<Rule> = found
        .into_iter()
        .map(|(lo, hi, rows, both)| Rule { lower: columns[lo].0.to_string(), upper: columns[hi].0.to_string(), broken: rows.len(), rows, compared: both })
        .collect();
    let all = found.iter().map(|r| (r.lower.clone(), r.upper.clone())).collect();
    let (issues, held) = tell_orders(found);
    (issues, held, all)
}

/// An order between two columns, over the rows compared: those breaking it (all, or the first many).
#[derive(Clone, Debug, Default)]
pub struct Rule {
    pub lower: String,
    pub upper: String,
    pub compared: usize,
    pub broken: usize,
    pub rows: Vec<usize>,
}

/// Orders found in nearly every row, in words: those broken in a few rows as
/// issues (rules broken in mostly the same rows told as one), those kept in
/// every row as what was found to hold. Rules given by two others are left out.
pub fn tell_orders(found: Vec<Rule>) -> (Vec<Issue>, Vec<(String, String)>) {
    let pair = |r: &Rule| (r.lower.clone(), r.upper.clone());
    let all: HashSet<(String, String)> = found.iter().map(pair).collect();
    let (held, found): (Vec<Rule>, Vec<Rule>) = found.into_iter().partition(|r| r.broken == 0);
    let kept: HashSet<(String, String)> = held.iter().map(pair).collect();
    let given = |edges: &HashSet<(String, String)>, r: &Rule| edges.iter().any(|(a, b)| *a == r.lower && edges.contains(&(b.clone(), r.upper.clone())));
    let held: Vec<(String, String)> = held.iter().filter(|r| !given(&kept, r)).map(pair).collect();
    // A broken rule is left unnamed only where a rule giving it is broken too, and so told: one
    // given by two kept in every row (where the middle value is missing) is told itself.
    let rows_of: HashMap<(String, String), HashSet<usize>> = found.iter().map(|r| (pair(r), r.rows.iter().copied().collect())).collect();
    let none = HashSet::new();
    let told_by_others = |r: &Rule| {
        all.iter().any(|(a, b)| {
            let (first, second) = ((a.clone(), b.clone()), (b.clone(), r.upper.clone()));
            *a == r.lower
                && all.contains(&second)
                && (rows_of.contains_key(&first) || rows_of.contains_key(&second))
                && r.rows.iter().all(|x| rows_of.get(&first).unwrap_or(&none).contains(x) || rows_of.get(&second).unwrap_or(&none).contains(x))
        })
    };
    let found: Vec<Rule> = found.into_iter().filter(|r| !told_by_others(r)).collect();
    // Rules broken in mostly the same rows are one issue (low ≤ open, low ≤ close: one bad low).
    let mut groups: Vec<(Vec<Rule>, HashSet<usize>)> = Vec::new();
    for r in found {
        let set: HashSet<usize> = r.rows.iter().copied().collect();
        let near = groups.iter_mut().find(|g| g.1.intersection(&set).count() * 2 >= g.1.len().min(set.len()));
        match near {
            Some(g) => {
                g.1.extend(set);
                g.0.push(r);
            }
            None => groups.push((vec![r], set)),
        }
    }
    let issues = groups
        .into_iter()
        .map(|(rules, set)| {
            let mut rows: Vec<usize> = set.iter().copied().collect();
            rows.sort_unstable();
            // Rows kept only up to a limit: then the most any rule has broken.
            let count = rows.len().max(rules.iter().map(|r| r.broken).max().unwrap_or(0));
            let compared = rules.iter().map(|r| r.compared).max().unwrap_or(0);
            rows.truncate(5);
            let names: Vec<Value> = rules.iter().map(|r| json!([r.lower, r.upper])).collect();
            let condition = rules.iter().map(|r| format!("{} > {}", q(&r.lower), q(&r.upper))).collect::<Vec<_>>().join(" OR ");
            // A likely error only where the rule held over many rows: on few, an exception may be the data's own.
            let weight = if compared >= 10_000 && count * 1000 <= compared { 3 } else { 2 };
            Issue::new("order", weight, Some(&rules[0].lower), count, rows, json!({ "rules": names, "compared": compared })).when(condition)
        })
        .collect();
    (issues, held)
}

/// Periods a measure stays put, counted in series order: the steps from one
/// period to the next, those with no change, and the stretches of at least
/// `RUN` periods at one value (not zero). Adds up over parts of a file.
#[derive(Clone, Default, Debug)]
pub struct Held {
    pub steps: usize,
    pub still: usize,
    pub runs: usize,
    /// Values repeating the one before, in the stretches.
    pub count: usize,
    pub longest: usize,
    pub series: HashSet<u64>,
    /// The first rows repeating, a few.
    pub rows: Vec<usize>,
}

/// Periods in a row at one value that make a stretch worth telling.
pub const RUN: usize = 5;

impl Held {
    /// `order`: rows in series order (by series, then time); `series`: each row's series, if any;
    /// `row`: a row's number in the file.
    pub fn add(&mut self, v: &[f64], order: &[usize], series: Option<&[u64]>, row: impl Fn(usize) -> usize) {
        let same = |a: usize, b: usize| series.is_none_or(|e| e[a] == e[b]);
        for w in order.windows(2) {
            let (a, b) = (w[0], w[1]);
            if same(a, b) && v[a].is_finite() && v[b].is_finite() {
                self.steps += 1;
                self.still += usize::from(v[a] == v[b]);
            }
        }
        let mut i = 0;
        while i < order.len() {
            let start = i;
            let x = v[order[i]];
            while i + 1 < order.len() && same(order[i], order[i + 1]) && x.is_finite() && v[order[i + 1]] == x {
                i += 1;
            }
            let len = i - start + 1;
            if len >= RUN && x != 0.0 {
                self.runs += 1;
                self.count += len - 1;
                self.longest = self.longest.max(len);
                if let Some(e) = series {
                    self.series.insert(e[order[start]]);
                }
                if self.rows.len() < 5 {
                    self.rows.push(row(order[start + 1]));
                }
            }
            i += 1;
        }
    }

    pub fn merge(&mut self, o: Held) {
        self.steps += o.steps;
        self.still += o.still;
        self.runs += o.runs;
        self.count += o.count;
        self.longest = self.longest.max(o.longest);
        self.series.extend(o.series);
        let room = 5usize.saturating_sub(self.rows.len());
        self.rows.extend(o.rows.into_iter().take(room));
    }

    /// Told only of a measure that hardly ever stays put: one at rest, then, says something.
    pub fn issue(&self, name: &str) -> Option<Issue> {
        if self.steps < 200 || self.still as f64 > self.steps as f64 * 0.02 || self.runs == 0 {
            return None;
        }
        let mut rows = self.rows.clone();
        rows.sort_unstable();
        let weight = if self.count as f64 >= self.steps as f64 * 0.001 { 2 } else { 1 };
        Some(Issue::new("carried-forward", weight, Some(name), self.count, rows, json!({ "runs": self.runs, "longest": self.longest, "least": RUN, "series": self.series.len() })))
    }
}

/// Rows in series order (by series, then time): as they are, where the file has them so already.
pub fn series_order(n: usize, time: &[f64], series: Option<&[u64]>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).filter(|&i| time[i].is_finite()).collect();
    let before = |a: usize, b: usize| match series {
        Some(g) => g[a].cmp(&g[b]).then(time[a].total_cmp(&time[b])),
        None => time[a].total_cmp(&time[b]),
    };
    // Series need only be together, not sorted among themselves: a series whose rows run on in time is in order.
    let in_order = order.windows(2).all(|w| series.is_some_and(|g| g[w[0]] != g[w[1]]) || time[w[0]] <= time[w[1]]);
    if !in_order {
        order.sort_by(|&a, &b| before(a, b));
    }
    order
}

/// Values carried forward: a measure that changes nearly every period, held at
/// one value (not zero) for `RUN` periods or more in a row within a series.
/// `order` is the rows in series order: by series, then time; `series` is each row's.
pub fn carried_forward(columns: &[(&str, &[f64])], order: &[usize], series: Option<&[u64]>) -> Vec<Issue> {
    use rayon::prelude::*;
    columns
        .par_iter()
        .filter_map(|&(name, v)| {
            let mut h = Held::default();
            h.add(v, order, series, |r| r);
            h.issue(name)
        })
        .collect()
}

/// The step of a gap between dates, in days, as a frequency: day, week, month, quarter or year.
fn step_of(days: f64) -> Option<&'static str> {
    match days {
        d if (0.5..=1.5).contains(&d) => Some("day"),
        d if (6.0..=8.0).contains(&d) => Some("week"),
        d if (27.0..=32.0).contains(&d) => Some("month"),
        d if (88.0..=93.0).contains(&d) => Some("quarter"),
        d if (360.0..=370.0).contains(&d) => Some("year"),
        _ => None,
    }
}

/// Dates that step at one frequency, then at another from some date on (yearly, then
/// quarterly): told with the date it changes. `times` are the distinct times, sorted.
pub fn frequency_change(name: &str, dtype: &str, times: &[f64]) -> Option<Issue> {
    let d = dtype.to_ascii_uppercase();
    if !(d.starts_with("DATE") || d.starts_with("TIMESTAMP")) || times.len() < 16 {
        return None;
    }
    let per_day = if d.starts_with("TIMESTAMP") { 86_400.0 } else { 1.0 };
    let steps: Vec<Option<&str>> = times.windows(2).map(|w| step_of((w[1] - w[0]) / per_day)).collect();
    // Business days step by one day, or three over a weekend: both days.
    let steps: Vec<Option<&str>> = times.windows(2).zip(steps).map(|(w, s)| if s.is_none() && (2.5..=3.5).contains(&((w[1] - w[0]) / per_day)) { Some("day") } else { s }).collect();
    let n = steps.len();
    // The cut where the steps before are mostly one kind and those after mostly another:
    // running counts of each kind, so one pass over the cuts.
    const KINDS: [&str; 5] = ["day", "week", "month", "quarter", "year"];
    let index = |s: &str| KINDS.iter().position(|k| *k == s).unwrap();
    let mut total = [0usize; 5];
    for s in steps.iter().flatten() {
        total[index(s)] += 1;
    }
    let mut before_counts = [0usize; 5];
    let mut best: Option<(usize, &str, &str, f64)> = None;
    for cut in 1..n {
        if let Some(s) = steps[cut - 1] {
            before_counts[index(s)] += 1;
        }
        if cut < 6 || cut + 5 > n {
            continue;
        }
        let (a, ka) = (0..5).map(|k| (k, before_counts[k])).max_by_key(|x| x.1).unwrap();
        let (b, kb) = (0..5).map(|k| (k, total[k] - before_counts[k])).max_by_key(|x| x.1).unwrap();
        let (fa, fb) = (ka as f64 / cut as f64, kb as f64 / (n - cut) as f64);
        if a != b && fa >= 0.9 && fb >= 0.9 && best.is_none_or(|x| fa.min(fb) > x.3) {
            best = Some((cut, KINDS[a], KINDS[b], fa.min(fb)));
        }
    }
    let (cut, before, after, _) = best?;
    // The first date one step of the new kind after the last of the old.
    let from = times[cut + 1];
    Some(Issue::new("frequency-change", 2, Some(name), n - cut, vec![], json!({ "from": from, "before": before, "after": after, "dtype": dtype })).when(format!("{} >= {}", q(name), time_literal(from, dtype))))
}

/// Rows of an entity whose times run backwards from the row before: a file not sorted by time within entity.
/// Only steps back beside another (a block reversed, rows shuffled): one wrong date makes a lone step
/// back, and is told as a date far from the rest. Times outside `span` are left out.
pub fn out_of_order(name: &str, time: &[f64], entity: Option<&[f64]>, span: Option<(f64, f64)>) -> Option<Issue> {
    out_of_order_by(name, time, |i, j| entity.is_none_or(|e| e[i] == e[j]), span)
}

/// As `out_of_order`, with whether two rows are of one series given: in one pass, nothing kept but a few rows.
pub fn out_of_order_by(name: &str, time: &[f64], same: impl Fn(usize, usize) -> bool, span: Option<(f64, f64)>) -> Option<Issue> {
    let ok = |x: f64| x.is_finite() && span.is_none_or(|(a, b)| x >= a && x <= b);
    let (mut back, mut rows) = (0usize, Vec::new());
    let mut last: Option<usize> = None;
    // The step before: its row, whether it went back, and whether it was counted.
    let mut before: Option<(usize, bool, bool)> = None;
    let mut count = |r: usize, rows: &mut Vec<usize>| {
        back += 1;
        if rows.len() < 5 {
            rows.push(r);
        }
    };
    for i in 0..time.len() {
        if !ok(time[i]) {
            continue;
        }
        let is_back = last.is_some_and(|j| same(i, j) && time[i] < time[j]);
        last = Some(i);
        let mut counted = false;
        if is_back {
            if let Some((r, true, done)) = before {
                if !done {
                    count(r, &mut rows);
                }
                count(i, &mut rows);
                counted = true;
            }
        }
        before = Some((i, is_back, counted));
    }
    (back > 0).then(|| Issue::new("out-of-order", 1, Some(name), back, rows, json!({})))
}

/// Attributes fixed for each entity (a firm's industry, a person's birth year) but for a few
/// rows: told, with how many entities. Columns are `(name, values)`, text as codes.
pub fn constant_within(columns: &[(&str, &[f64])], entity: &[f64]) -> Vec<Issue> {
    use rayon::prelude::*;
    columns
        .par_iter()
        .filter_map(|&(name, v)| {
            let mut per: HashMap<u64, HashMap<u64, Vec<usize>>> = HashMap::new();
            for i in 0..v.len() {
                if entity[i].is_nan() || v[i].is_nan() {
                    continue;
                }
                per.entry(entity[i].to_bits()).or_default().entry(v[i].to_bits()).or_default().push(i);
            }
            let (mut many, mut constant, mut odd_entities, mut odd_rows) = (0usize, 0usize, 0usize, Vec::new());
            let mut values: HashSet<u64> = HashSet::new();
            for m in per.values() {
                let rows: usize = m.values().map(Vec::len).sum();
                if rows < 3 {
                    continue;
                }
                many += 1;
                values.extend(m.keys().copied());
                if m.len() == 1 {
                    constant += 1;
                    continue;
                }
                // One value in most rows, the others in a few: a slip, not a change.
                let top = m.values().map(Vec::len).max().unwrap_or(0);
                if rows - top <= 2.max(rows / 10) {
                    odd_entities += 1;
                    let main = m.iter().max_by_key(|(_, r)| r.len()).map(|(k, _)| *k);
                    odd_rows.extend(m.iter().filter(|(k, _)| Some(**k) != main).flat_map(|(_, r)| r.iter().copied()));
                }
            }
            // A true attribute: fixed for nearly every entity, and not the same for all.
            if many < 20 || values.len() < 2 || odd_entities == 0 || (constant as f64) < many as f64 * 0.95 {
                return None;
            }
            odd_rows.sort_unstable();
            let count = odd_rows.len();
            odd_rows.truncate(5);
            Some(Issue::new("not-constant", 2, Some(name), count, odd_rows, json!({ "entities": odd_entities, "of": many })))
        })
        .collect()
}

/// A total equal to the sum of two or three other columns in nearly every row (assets =
/// liabilities + equity), and the rows where it is not. Columns are `(name, values)`.
pub fn totals(columns: &[(&str, &[f64])]) -> Vec<Issue> {
    use rayon::prelude::*;
    let cols = &columns[..columns.len().min(16)];
    let k = cols.len();
    let mut sets: Vec<(usize, Vec<usize>)> = Vec::new();
    for t in 0..k {
        for a in 0..k {
            for b in a + 1..k {
                if a == t || b == t {
                    continue;
                }
                sets.push((t, vec![a, b]));
                for c in b + 1..k {
                    if c != t {
                        sets.push((t, vec![a, b, c]));
                    }
                }
            }
        }
    }
    let near = |x: f64, y: f64| (x - y).abs() <= 1e-6_f64.max(x.abs().max(y.abs()) * 0.005);
    let found: Vec<(usize, Vec<usize>, Vec<usize>, usize)> = sets
        .par_iter()
        .filter_map(|(t, parts)| {
            let (tv, n) = (cols[*t].1, cols[*t].1.len());
            let (mut both, mut equal, mut zero) = (0usize, 0usize, 0usize);
            let mut off = Vec::new();
            for i in 0..n {
                let sum: f64 = parts.iter().map(|&p| cols[p].1[i]).sum();
                if !sum.is_finite() || !tv[i].is_finite() {
                    continue;
                }
                both += 1;
                // Every part counts: a total that is one part, the others zero, says nothing.
                if parts.iter().any(|&p| cols[p].1[i] == 0.0) {
                    zero += 1;
                }
                if near(tv[i], sum) {
                    equal += 1;
                } else {
                    off.push(i);
                }
                if i == 2047 && both >= 500 && equal * 10 < both * 9 {
                    return None;
                }
            }
            (both >= 200 && zero * 2 < both && !off.is_empty() && off.len() as f64 <= both as f64 * 0.01).then(|| (*t, parts.clone(), off, both))
        })
        .collect();
    // Of one total, the fewest parts; a pair or triple said once.
    let mut seen: HashSet<usize> = HashSet::new();
    let mut found = found;
    found.sort_by_key(|f| (f.1.len(), f.2.len()));
    found
        .into_iter()
        .filter(|f| seen.insert(f.0))
        .map(|(t, parts, off, both)| {
            let names: Vec<&str> = parts.iter().map(|&p| cols[p].0).collect();
            let count = off.len();
            let rows: Vec<usize> = off.into_iter().take(5).collect();
            let sum = names.iter().map(|x| q(x)).collect::<Vec<_>>().join(" + ");
            Issue::new("total", 2, Some(cols[t].0), count, rows, json!({ "parts": names, "compared": both }))
                .when(format!("abs({} - ({sum})) > 0.005 * greatest(abs({}), abs({sum}), 1e-6)", q(cols[t].0), q(cols[t].0)))
        })
        .collect()
}

/// Each entity's usual step between its dates, as a frequency, where most of its steps are one.
/// `times` are one entity's times, in any order.
pub fn entity_step(times: &mut [f64], dtype: &str) -> Option<&'static str> {
    let d = dtype.to_ascii_uppercase();
    if !(d.starts_with("DATE") || d.starts_with("TIMESTAMP")) || times.len() < 4 {
        return None;
    }
    let per_day = if d.starts_with("TIMESTAMP") { 86_400.0 } else { 1.0 };
    times.sort_by(|a, b| a.total_cmp(b));
    let mut counts: HashMap<&'static str, usize> = HashMap::new();
    let mut steps = 0;
    for w in times.windows(2) {
        if w[1] > w[0] {
            steps += 1;
            if let Some(s) = step_of((w[1] - w[0]) / per_day) {
                *counts.entry(s).or_insert(0) += 1;
            }
        }
    }
    let (s, k) = counts.into_iter().max_by_key(|e| e.1)?;
    (k as f64 >= steps as f64 * 0.8).then_some(s)
}

/// Entities at different frequencies in one file (most firms by quarter, some by year): told
/// with how many at each. `steps` is each entity's usual step.
pub fn mixed_frequencies(name: &str, steps: &HashMap<&'static str, usize>, entity: Option<&str>) -> Option<Issue> {
    let all: usize = steps.values().sum();
    let mut by: Vec<(&str, usize)> = steps.iter().map(|(k, v)| (*k, *v)).collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    // Two frequencies at least, the second held by a few entities or more.
    if all < 10 || by.len() < 2 || by[1].1 < 3.max(all / 100) {
        return None;
    }
    let others: usize = by[1..].iter().map(|x| x.1).sum();
    Some(Issue::new("mixed-frequencies", 2, Some(name), others, vec![], json!({ "steps": by, "entity": entity, "of": all })))
}
