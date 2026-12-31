//! Rows over time: placeholder dates, stretches of missing values, periods
//! with too few or too many rows, a level that changes for good, values
//! carried forward, a frequency that changes, and rows out of order.

use super::*;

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
    // Together: a panel kept by date, then firm, changes series at every row and has none of them together.
    let together = series.is_none_or(|g| {
        let mut seen = std::collections::HashSet::new();
        order.first().is_none_or(|&i| seen.insert(g[i])) && order.windows(2).all(|w| g[w[0]] == g[w[1]] || seen.insert(g[w[1]]))
    });
    let in_order = together && order.windows(2).all(|w| series.is_some_and(|g| g[w[0]] != g[w[1]]) || time[w[0]] <= time[w[1]]);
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

#[cfg(test)]
mod tests {
    use super::series_order;

    /// A panel kept by date, then firm, has no series together: its rows are put in series order, not left.
    #[test]
    fn rows_by_date_then_firm_are_put_in_series_order() {
        let time = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
        let firm = [7u64, 9, 7, 9, 7, 9];
        assert_eq!(series_order(6, &time, Some(&firm)), [0, 2, 4, 1, 3, 5]);
        // Series together and in time are left as they are, whatever the order of the series themselves.
        let firm = [9u64, 9, 9, 7, 7, 7];
        let time = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
        assert_eq!(series_order(6, &time, Some(&firm)), [0, 1, 2, 3, 4, 5]);
        assert_eq!(series_order(3, &[2.0, 1.0, 3.0], None), [1, 0, 2]);
    }
}
