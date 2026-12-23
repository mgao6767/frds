//! A column's values as a whole: codes standing for "missing", values held at a
//! bound, answers off their scale, and columns that repeat another.

use super::*;

/// Rows a value of that form is on, at the fewest, to be a code for missing.
pub const FEWEST_CODES: usize = 3;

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
        if k < FEWEST_CODES {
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
