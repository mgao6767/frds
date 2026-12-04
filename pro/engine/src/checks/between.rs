//! What holds between columns without being told: an order kept in nearly
//! every row, an attribute fixed for each entity, a total equal to its parts.

use super::*;

/// Orders between columns that hold in nearly every row (low ≤ high, bid ≤
/// ask, start ≤ end), and the few rows that break them. Only pairs whose
/// values overlap, so the order is not given by their ranges alone, and, for
/// numbers, whose gap is small beside their size (bounds of one quantity).
/// Columns are `(name, dtype, values)`; only those of one dtype are compared.
/// A order between two columns by name: (lower, upper).
pub type Pair = (String, String);

/// Returns the issues, the orders kept in every row (as told), and every order found, kept or broken, unreduced.
pub fn find_orders(columns: &[(&str, &str, &[f64])]) -> (Vec<Issue>, Vec<Pair>, Vec<Pair>) {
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
    // Each order found: (lower column, upper column, rows breaking it, rows compared).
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
    let found: Vec<Order> = found
        .into_iter()
        .map(|(lo, hi, rows, both)| Order { lower: columns[lo].0.to_string(), upper: columns[hi].0.to_string(), broken: rows.len(), rows, compared: both })
        .collect();
    let all = found.iter().map(|r| (r.lower.clone(), r.upper.clone())).collect();
    let (issues, held) = tell_orders(found);
    (issues, held, all)
}

/// An order between two columns, over the rows compared: those breaking it (all, or the first many).
#[derive(Clone, Debug, Default)]
pub struct Order {
    pub lower: String,
    pub upper: String,
    pub compared: usize,
    pub broken: usize,
    pub rows: Vec<usize>,
}

/// Orders found in nearly every row, in words: those broken in a few rows as
/// issues (orders broken in mostly the same rows told as one), those kept in
/// every row as what was found to hold. Orders given by two others are left out.
pub fn tell_orders(found: Vec<Order>) -> (Vec<Issue>, Vec<(String, String)>) {
    let pair = |r: &Order| (r.lower.clone(), r.upper.clone());
    let all: HashSet<(String, String)> = found.iter().map(pair).collect();
    let (held, found): (Vec<Order>, Vec<Order>) = found.into_iter().partition(|r| r.broken == 0);
    let kept: HashSet<(String, String)> = held.iter().map(pair).collect();
    let given = |edges: &HashSet<(String, String)>, r: &Order| edges.iter().any(|(a, b)| *a == r.lower && edges.contains(&(b.clone(), r.upper.clone())));
    let held: Vec<(String, String)> = held.iter().filter(|r| !given(&kept, r)).map(pair).collect();
    // A broken order is left unnamed only where a order giving it is broken too, and so told: one
    // given by two kept in every row (where the middle value is missing) is told itself.
    let rows_of: HashMap<(String, String), HashSet<usize>> = found.iter().map(|r| (pair(r), r.rows.iter().copied().collect())).collect();
    let none = HashSet::new();
    let told_by_others = |r: &Order| {
        all.iter().any(|(a, b)| {
            let (first, second) = ((a.clone(), b.clone()), (b.clone(), r.upper.clone()));
            *a == r.lower
                && all.contains(&second)
                && (rows_of.contains_key(&first) || rows_of.contains_key(&second))
                && r.rows.iter().all(|x| rows_of.get(&first).unwrap_or(&none).contains(x) || rows_of.get(&second).unwrap_or(&none).contains(x))
        })
    };
    let found: Vec<Order> = found.into_iter().filter(|r| !told_by_others(r)).collect();
    // Orders broken in mostly the same rows are one issue (low ≤ open, low ≤ close: one bad low).
    let mut groups: Vec<(Vec<Order>, HashSet<usize>)> = Vec::new();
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
        .map(|(orders, set)| {
            let mut rows: Vec<usize> = set.iter().copied().collect();
            rows.sort_unstable();
            // Rows kept only up to a limit: then the most any order has broken.
            let count = rows.len().max(orders.iter().map(|r| r.broken).max().unwrap_or(0));
            let compared = orders.iter().map(|r| r.compared).max().unwrap_or(0);
            rows.truncate(5);
            let names: Vec<Value> = orders.iter().map(|r| json!([r.lower, r.upper])).collect();
            let condition = orders.iter().map(|r| format!("{} > {}", q(&r.lower), q(&r.upper))).collect::<Vec<_>>().join(" OR ");
            // A likely error only where the order held over many rows: on few, an exception may be the data's own.
            let weight = if compared >= 10_000 && count * 1000 <= compared { 3 } else { 2 };
            Issue::new("order", weight, Some(&orders[0].lower), count, rows, json!({ "orders": names, "compared": compared })).when(condition)
        })
        .collect();
    (issues, held)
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
