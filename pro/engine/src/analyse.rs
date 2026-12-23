//! The whole analysis of a dataset: unusual values, unusual observations,
//! repeated keys and repeated rows, and where they gather (which columns,
//! which entities).
//!
//! Values are compared with their column, or within groups of rows that share
//! a key. Groups too small to compare with (under MIN_GROUP rows) fall back to
//! the column. With a time column, each group's rows are also read in time
//! order, for one-period spikes. An observation is unusual when several of its
//! values are past their columns' own extremes together, or when an Isolation
//! Forest isolates it far faster than the dataset's other rows.

use std::collections::{BTreeMap, HashMap};

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::cells::{group_rows, prefer, score_cells, ColumnCalib, Finding, Input, Reason, ScoreOptions};
use crate::checks::iso;
use crate::forest::forest_scores;
use crate::stats::{extremes, median, num_key, sorted_finite};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Fewer,
    Balanced,
    More,
}

impl Level {
    /// Value scores above this are listed (1 is a column's own extremes).
    pub fn value_cut(self) -> f64 {
        match self {
            Level::Fewer => 5.0,
            Level::Balanced => 3.0,
            Level::More => 2.0,
        }
    }
    /// A row's summed evidence above this lists it.
    fn row_cut(self) -> f64 {
        match self {
            Level::Fewer => 6.0,
            Level::Balanced => 4.0,
            Level::More => 3.0,
        }
    }
    /// A forest lift above this lists a row.
    fn forest_cut(self) -> f64 {
        match self {
            Level::Fewer => 3.0,
            Level::Balanced => 2.6,
            Level::More => 2.2,
        }
    }
}

/// Groups with fewer rows than this are compared with the whole column.
pub const MIN_GROUP: usize = 5;

/// A column that may group rows or order them: an identifier, a code, a date.
#[derive(Clone, Debug)]
pub struct KeyColumn {
    pub name: String,
    pub dtype: String,
    /// Numbers, or codes for text (see `labels`); NaN where missing.
    pub values: Vec<f64>,
    /// For text columns, the text of each code.
    pub labels: Option<Vec<String>>,
}

#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Key columns whose combined values group rows; empty for the whole column.
    pub within: Vec<String>,
    /// A column putting each group's rows in order, for spikes and repeated keys.
    pub time: Option<String>,
    pub level: Option<Level>,
    /// Columns that should pick out one row when rows are not grouped.
    pub key: Option<Vec<String>>,
    /// Whether rows in time order form series, for spikes.
    pub spikes: bool,
    /// Columns scored against a calibration from rows looked at before.
    pub calib: Option<HashMap<String, ColumnCalib>>,
    /// Whether to look for values out of line with the columns they move with.
    pub pairs: bool,
}

impl Options {
    pub fn level(&self) -> Level {
        self.level.unwrap_or(Level::Balanced)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ValueFinding {
    #[serde(flatten)]
    pub finding: Finding,
    /// The row's group, as an index into `groups`, or -1.
    pub group: i64,
    /// The row's time, if there is a time column (NaN otherwise): to count the periods an issue touches.
    #[serde(skip)]
    pub time: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Cell {
    pub column: String,
    pub value: f64,
    pub score: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Because {
    pub column: String,
    pub value: f64,
    pub share: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Observation {
    pub row: usize,
    /// How strongly it stands out: 1 is the cut-off.
    pub strength: f64,
    /// Its values past their columns' own extremes, most unusual first.
    pub cells: Vec<Cell>,
    /// The forest's lift, when the forest sets it apart.
    pub lift: Option<f64>,
    /// The variables the forest says set it apart, with their shares.
    pub because: Vec<Because>,
    pub group: i64,
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct Repeats {
    /// The columns whose values repeat; empty for whole rows.
    pub key: Vec<String>,
    /// How many distinct values (or rows) occur more than once.
    pub sets: usize,
    /// Rows involved.
    pub rows: usize,
    /// A few sets of rows that repeat, as row numbers.
    pub examples: Vec<Vec<usize>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Grouping {
    pub within: Vec<String>,
    pub groups: usize,
    pub typical: usize,
    pub ungrouped: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ByColumn {
    pub column: String,
    pub values: usize,
    pub worst: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ByGroup {
    pub group: i64,
    pub label: String,
    pub values: usize,
    pub observations: usize,
    pub rows: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Analysis {
    pub rows: usize,
    pub checked: Vec<String>,
    pub grouping: Option<Grouping>,
    pub values: Vec<ValueFinding>,
    /// Unusual values in all (`values` may be cut short).
    pub values_total: usize,
    /// Observations, once the forest has run.
    pub observations: Option<Vec<Observation>>,
    /// Rows scored by the forest, from the start.
    pub forest_rows: usize,
    pub repeated_keys: Option<Repeats>,
    pub repeated_rows: Option<Repeats>,
    pub by_column: Vec<ByColumn>,
    pub by_group: Vec<ByGroup>,
    pub group_labels: BTreeMap<i64, String>,
}

/// The first part's internals, which the second part needs.
pub struct Internal {
    pub a: Analysis,
    pub group_codes: Option<Vec<f64>>,
    pub row_cells: IndexMap<usize, Vec<Finding>>,
    /// Each checked column's group of related columns.
    pub cluster: HashMap<String, usize>,
    pub first_row: Vec<usize>,
    pub within: Vec<KeyColumn>,
    /// Each checked column's calibration, from these rows or as given.
    pub calib: Vec<(String, ColumnCalib)>,
}

/// Group codes from one or more key columns: NaN where a key is missing.
pub fn group_codes(keys: &[&KeyColumn], n: usize) -> (Vec<f64>, Vec<usize>, Vec<usize>) {
    let mut codes = vec![f64::NAN; n];
    let mut first_row = Vec::new();
    let mut sizes: Vec<usize> = Vec::new();
    if keys.is_empty() {
        return (codes, first_row, sizes);
    }
    let mut ids: HashMap<Vec<u64>, usize> = HashMap::new();
    for i in 0..n {
        if keys.iter().any(|k| k.values[i].is_nan()) {
            continue;
        }
        let k: Vec<u64> = keys.iter().map(|c| num_key(c.values[i])).collect();
        let id = *ids.entry(k).or_insert_with(|| {
            sizes.push(0);
            first_row.push(i);
            sizes.len() - 1
        });
        sizes[id] += 1;
        codes[i] = id as f64;
    }
    (codes, first_row, sizes)
}

/// A key's value as people read it.
pub fn key_text(k: &KeyColumn, row: usize) -> String {
    let x = k.values[row];
    if x.is_nan() {
        return "—".into();
    }
    if let Some(l) = &k.labels {
        return l.get(x as usize).cloned().unwrap_or_else(|| "—".into());
    }
    let d = k.dtype.to_ascii_uppercase();
    if d == "DATE" {
        return iso(x);
    }
    if d.starts_with("TIMESTAMP") {
        return crate::checks::iso_time(x);
    }
    crate::checks::num(x)
}

/// Sets of rows whose values in `cols` are all equal (every NaN alike), in
/// the order of each set's first row, with a flag per row that is in one.
pub fn repeats(cols: &[&[f64]], n: usize, limit: usize) -> (Repeats, Vec<bool>) {
    repeats_by(
        n,
        |i| cols.iter().all(|c| c[i].is_nan()),
        |i| cols.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, c| (h ^ num_key(c[i])).wrapping_mul(0x100_0000_01b3)),
        |a, b| cols.iter().all(|c| num_key(c[a]) == num_key(c[b])),
        limit,
    )
}

/// Sets of equal rows, found by a hash of each row (`hash`) and confirmed
/// value by value (`equal`), with no key built per row; rows `blank` in every
/// column are left out.
pub fn repeats_by(n: usize, blank: impl Fn(usize) -> bool, hash: impl Fn(usize) -> u64, equal: impl Fn(usize, usize) -> bool, limit: usize) -> (Repeats, Vec<bool>) {
    let mut first: HashMap<u64, usize> = HashMap::with_capacity(n);
    let mut multi: HashMap<u64, Vec<usize>> = HashMap::new();
    for i in 0..n {
        if blank(i) {
            continue;
        }
        let h = hash(i);
        match first.entry(h) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(i);
            }
            std::collections::hash_map::Entry::Occupied(e) => multi.entry(h).or_insert_with(|| vec![*e.get()]).push(i),
        }
    }
    let mut sets: Vec<Vec<usize>> = Vec::new();
    for list in multi.into_values() {
        // Usually one set per hash; split it where two rows only share a hash.
        let mut left = list;
        while left.len() > 1 {
            let head = left[0];
            let (set, rest): (Vec<usize>, Vec<usize>) = left.into_iter().partition(|&j| j == head || equal(head, j));
            if set.len() > 1 {
                sets.push(set);
            }
            left = rest;
        }
    }
    sets.sort_by_key(|s| s[0]);
    let mut member = vec![false; n];
    let mut r = Repeats::default();
    for set in &sets {
        r.sets += 1;
        r.rows += set.len();
        for &i in set {
            member[i] = true;
        }
        if r.examples.len() < limit {
            r.examples.push(set.iter().take(5).copied().collect());
        }
    }
    (r, member)
}

pub fn analyse_values(columns: &[Input], keys: &[KeyColumn], opts: &Options) -> Internal {
    let n = columns.first().map(|c| c.values.len()).or_else(|| keys.first().map(|k| k.values.len())).unwrap_or(0);
    let by_name: HashMap<&str, &KeyColumn> = keys.iter().map(|k| (k.name.as_str(), k)).collect();
    let within: Vec<&KeyColumn> = opts.within.iter().filter_map(|w| by_name.get(w.as_str()).copied()).collect();
    let time: Option<&[f64]> = opts
        .time
        .as_deref()
        .and_then(|t| by_name.get(t).map(|k| k.values.as_slice()).or_else(|| columns.iter().find(|c| c.name == t).map(|c| c.values)));

    // Groups, keeping those large enough to compare with.
    let mut codes: Option<Vec<f64>> = None;
    let mut grouping = None;
    let mut first_row = Vec::new();
    if !within.is_empty() {
        let (mut g, fr, sizes) = group_codes(&within, n);
        first_row = fr;
        let mut ungrouped = 0;
        for c in g.iter_mut() {
            if c.is_nan() || sizes[*c as usize] < MIN_GROUP {
                *c = f64::NAN;
                ungrouped += 1;
            }
        }
        let mut big: Vec<usize> = sizes.iter().copied().filter(|&s| s >= MIN_GROUP).collect();
        big.sort();
        grouping = Some(Grouping { within: within.iter().map(|k| k.name.clone()).collect(), groups: big.len(), typical: big.get(big.len() / 2).copied().unwrap_or(0), ungrouped });
        codes = Some(g);
    }

    // Each group's rows (or all rows) in time order: only where that is one series, its times (nearly) all different.
    let order: Option<Vec<Vec<usize>>> = time.filter(|_| opts.spikes).map(|t| {
        let parts = match &codes {
            Some(c) => group_rows(c, MIN_GROUP),
            None => vec![(0..n).collect()],
        };
        parts
            .into_iter()
            .map(|g| {
                let mut g: Vec<usize> = g.into_iter().filter(|&i| t[i].is_finite()).collect();
                g.sort_by(|&a, &b| t[a].total_cmp(&t[b]));
                g
            })
            .filter(|g| {
                let same = (1..g.len()).filter(|&k| t[g[k]] == t[g[k - 1]]).count();
                same as f64 <= g.len() as f64 * 0.05
            })
            .collect()
    });

    let cut = opts.level().value_cut();
    let (own, checked, calib) = score_cells(columns, codes.as_deref(), &ScoreOptions { floor: 1.0, order: order.as_deref(), calib: opts.calib.as_ref(), time: opts.time.as_deref() });
    // A value out of line with the columns it moves with, kept where it says more than the value's own checks.
    let mut best: IndexMap<(usize, String), Finding> = IndexMap::new();
    for f in own {
        best.insert((f.row, f.column.clone()), f);
    }
    let used: Vec<Input> = columns.iter().filter(|c| checked.iter().any(|x| x == c.name)).map(|c| Input { name: c.name, values: c.values }).collect();
    let mut cluster = HashMap::new();
    if opts.pairs {
        let scaled = scale_columns(&used, codes.as_deref());
        for f in pair_cells(&used, 1.0, &scaled) {
            // An existing cell keeps its place, as a JavaScript Map's key does.
            match best.get_mut(&(f.row, f.column.clone())) {
                Some(slot) => *slot = prefer(Some(slot.clone()), f),
                None => {
                    best.insert((f.row, f.column.clone()), f);
                }
            }
        }
        cluster = column_clusters(&used, codes.is_some(), &scaled);
    }
    let cells: Vec<Finding> = best.into_values().collect();

    // Evidence per row: its values past their columns' own extremes.
    let mut row_cells: IndexMap<usize, Vec<Finding>> = IndexMap::new();
    for f in &cells {
        row_cells.entry(f.row).or_default().push(f.clone());
    }
    let mut values: Vec<ValueFinding> = cells
        .into_iter()
        .filter(|f| f.score > cut)
        .map(|f| {
            let group = codes.as_ref().map_or(-1, |c| if c[f.row].is_nan() { -1 } else { c[f.row] as i64 });
            let at = time.map_or(f64::NAN, |t| t[f.row]);
            ValueFinding { finding: f, group, time: at }
        })
        .collect();
    values.sort_by(|a, b| b.finding.score.total_cmp(&a.finding.score));

    // Repeated keys: the group key and time together should be unique.
    let mut repeated_keys = None;
    let own_key: Vec<&KeyColumn> = if within.is_empty() {
        opts.key.iter().flatten().filter_map(|k| by_name.get(k.as_str()).copied()).collect()
    } else {
        vec![]
    };
    let time_key = opts.time.as_deref().and_then(|t| by_name.get(t).copied());
    let has_own = !own_key.is_empty() && opts.key.as_ref().is_some_and(|k| k.len() == own_key.len());
    if (!within.is_empty() && time.is_some()) || has_own {
        let parts: Vec<(String, &[f64])> = if has_own {
            own_key.iter().map(|k| (k.name.clone(), k.values.as_slice())).collect()
        } else {
            let mut p: Vec<(String, &[f64])> = within.iter().map(|k| (k.name.clone(), k.values.as_slice())).collect();
            let tname = opts.time.clone().unwrap_or_default();
            if !within.iter().any(|k| k.name == tname) {
                let tv = time_key.map(|k| k.values.as_slice()).or(time).unwrap_or(&[]);
                p.push((tname, tv));
            }
            p
        };
        let vals: Vec<&[f64]> = parts.iter().map(|p| p.1).collect();
        // A key with a part missing names no row, so is never a repeat.
        let (r, _) = repeats_by(
            n,
            |i| vals.iter().any(|c| c[i].is_nan()),
            |i| vals.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, c| (h ^ num_key(c[i])).wrapping_mul(0x100_0000_01b3)),
            |a, b| vals.iter().all(|c| num_key(c[a]) == num_key(c[b])),
            20,
        );
        repeated_keys = Some(Repeats { key: parts.into_iter().map(|p| p.0).collect(), ..r });
    }

    let mut by_column: IndexMap<String, (usize, f64)> = IndexMap::new();
    for f in &values {
        let c = by_column.entry(f.finding.column.clone()).or_insert((0, 0.0));
        c.0 += 1;
        c.1 = c.1.max(f.finding.score);
    }
    let mut by_column: Vec<ByColumn> = by_column.into_iter().map(|(column, (values, worst))| ByColumn { column, values, worst }).collect();
    by_column.sort_by(|a, b| b.values.cmp(&a.values).then(b.worst.total_cmp(&a.worst)));

    let total = values.len();
    let mut internal = Internal {
        a: Analysis {
            rows: n,
            checked,
            grouping,
            values,
            values_total: total,
            observations: None,
            forest_rows: 0,
            repeated_keys,
            repeated_rows: None,
            by_column,
            by_group: vec![],
            group_labels: BTreeMap::new(),
        },
        group_codes: codes,
        row_cells,
        cluster,
        first_row,
        within: within.into_iter().cloned().collect(),
        calib,
    };
    roll_up_groups(&mut internal);
    internal
}

/// The forest's lift: how far a score is above the dataset's median, in units of the gap to its 99th percentile.
pub fn lift(scores: &[f64], scored: usize) -> Vec<f64> {
    let s = sorted_finite(scores[..scored].iter().copied());
    let med = s[s.len() / 2];
    let q99 = s[(s.len() as f64 * 0.99).floor() as usize];
    let mut unit = q99 - med;
    if unit == 0.0 {
        unit = 1e-9;
    }
    scores.iter().map(|x| (x - med) / unit).collect()
}

/// The second part: unusual observations, from the values' evidence and the forest.
pub fn analyse_observations(mut a: Internal, columns: &[Input], opts: &Options) -> Internal {
    let measured: Vec<Input> = columns.iter().filter(|c| a.a.checked.iter().any(|x| x == c.name)).map(|c| Input { name: c.name, values: c.values }).collect();
    let forest = forest_scores(&measured, a.group_codes.as_deref());
    let lifts = forest.as_ref().map(|f| lift(&f.scores, f.scored));
    let level = opts.level();
    let (row_cut, forest_cut) = (level.row_cut(), level.forest_cut());
    let mut strength: IndexMap<usize, f64> = IndexMap::new();
    // Related columns move together: each group of related columns counts once, by its strongest value; a row needs two groups or more.
    for (&row, fs) in &a.row_cells {
        if fs.len() < 2 {
            continue;
        }
        let mut top: IndexMap<i64, f64> = IndexMap::new();
        for f in fs {
            let c = a.cluster.get(&f.column).map_or(-1, |&c| c as i64);
            // A value out of line with its partner is evidence of its own.
            let k = if matches!(f.reason, Reason::Pair { .. }) { 1000 + a.cluster.get(&f.column).map_or(0, |&c| c as i64) } else { c };
            let e = top.entry(k).or_insert(0.0);
            *e = e.max(f.score);
        }
        if top.len() < 2 {
            continue;
        }
        let evidence: f64 = top.values().sum();
        if evidence > row_cut {
            strength.insert(row, evidence / row_cut);
        }
    }
    if let (Some(l), Some(f)) = (&lifts, &forest) {
        for i in 0..f.scored {
            if l[i] > forest_cut {
                let e = strength.entry(i).or_insert(0.0);
                *e = e.max(l[i] / forest_cut);
            }
        }
    }
    let mut ranked: Vec<(usize, f64)> = strength.into_iter().collect();
    ranked.sort_by(|x, y| y.1.total_cmp(&x.1));
    ranked.truncate(500);
    let observations = ranked
        .into_iter()
        .map(|(row, st)| {
            let mut fs = a.row_cells.get(&row).cloned().unwrap_or_default();
            fs.sort_by(|x, y| y.score.total_cmp(&x.score));
            let is_forest = lifts.as_ref().is_some_and(|l| l[row] > forest_cut);
            Observation {
                row,
                strength: st,
                cells: fs.iter().map(|f| Cell { column: f.column.clone(), value: f.value, score: f.score }).collect(),
                lift: if is_forest { lifts.as_ref().map(|l| l[row]) } else { None },
                because: if is_forest { forest.as_ref().map(|f| f.explain(row)).unwrap_or_default() } else { vec![] },
                group: a.group_codes.as_ref().map_or(-1, |c| if c[row].is_nan() { -1 } else { c[row] as i64 }),
            }
        })
        .collect();
    a.a.observations = Some(observations);
    a.a.forest_rows = forest.as_ref().map_or(0, |f| f.scored);
    roll_up_groups(&mut a);
    a
}

fn roll_up_groups(a: &mut Internal) {
    let Some(codes) = &a.group_codes else { return };
    let mut counts: IndexMap<i64, (usize, usize)> = IndexMap::new();
    for f in &a.a.values {
        if f.group >= 0 {
            counts.entry(f.group).or_insert((0, 0)).0 += 1;
        }
    }
    for o in a.a.observations.iter().flatten() {
        if o.group >= 0 {
            counts.entry(o.group).or_insert((0, 0)).1 += 1;
        }
    }
    let mut sizes: HashMap<i64, usize> = HashMap::new();
    for &id in codes {
        if !id.is_nan() {
            *sizes.entry(id as i64).or_insert(0) += 1;
        }
    }
    let within = &a.within;
    let first_row = &a.first_row;
    let label = |g: i64| within.iter().map(|k| key_text(k, first_row[g as usize])).collect::<Vec<_>>().join(" · ");
    let mut by_group: Vec<ByGroup> =
        counts.into_iter().map(|(group, (values, observations))| ByGroup { group, label: label(group), values, observations, rows: sizes.get(&group).copied().unwrap_or(0) }).collect();
    by_group.sort_by(|x, y| (y.values + y.observations).cmp(&(x.values + x.observations)));
    by_group.truncate(100);
    let mut labels = BTreeMap::new();
    for f in a.a.values.iter().take(2000) {
        if f.group >= 0 {
            labels.entry(f.group).or_insert_with(|| label(f.group));
        }
    }
    for o in a.a.observations.iter().flatten() {
        if o.group >= 0 {
            labels.entry(o.group).or_insert_with(|| label(o.group));
        }
    }
    for g in &by_group {
        labels.insert(g.group, g.label.clone());
    }
    a.a.by_group = by_group;
    a.a.group_labels = labels;
}

/// A column on the log scale if it holds positive amounts, with each row's entity median (or the column's).
pub struct Scaled {
    pub logged: bool,
    pub u: Vec<f64>,
    pub centre: Vec<f64>,
    /// The spread of `u - centre`, robustly.
    pub spread: f64,
}

/// Each column scaled once, for the out-of-line check and for finding related columns.
pub fn scale_columns(columns: &[Input], codes: Option<&[f64]>) -> Vec<Scaled> {
    let n = columns.first().map_or(0, |c| c.values.len());
    let groups = match codes {
        Some(c) => group_rows(c, MIN_GROUP),
        None => vec![(0..n).collect()],
    };
    let step = (n / 20_000).max(1);
    columns
        .iter()
        .map(|c| {
            let v = c.values;
            let (mut pos, mut fin) = (0usize, 0usize);
            for i in (0..n).step_by(step) {
                if v[i].is_finite() {
                    fin += 1;
                    if v[i] > 0.0 {
                        pos += 1;
                    }
                }
            }
            let logged = fin > 0 && pos as f64 / fin as f64 > 0.999;
            let u: Vec<f64> = if logged { v.iter().map(|&x| if x > 0.0 { x.ln() } else { f64::NAN }).collect() } else { v.to_vec() };
            let mut centre = vec![f64::NAN; n];
            for g in &groups {
                let buf = sorted_finite(g.iter().map(|&i| u[i]));
                if buf.len() < 3 {
                    continue;
                }
                let m = median(&buf);
                for &i in g {
                    centre[i] = m;
                }
            }
            let d = sorted_finite((0..n).step_by(step).map(|i| (u[i] - centre[i]).abs()));
            let mut spread = median(&d) * 1.4826;
            if spread == 0.0 || spread.is_nan() {
                spread = 1.0;
            }
            Scaled { logged, u, centre, spread }
        })
        .collect()
}

/// Values out of line with a column they usually move with: for each pair of
/// columns correlated at least 0.9 on their own scales, a row's distance from
/// the pair's usual line, scored against the pair's own extremes.
pub fn pair_cells(columns: &[Input], floor: f64, scaled: &[Scaled]) -> Vec<Finding> {
    let n = columns.first().map_or(0, |c| c.values.len());
    if n < 50 || columns.len() < 2 {
        return vec![];
    }
    let z: Vec<Vec<f64>> = scaled.iter().map(|s| s.u.iter().zip(&s.centre).map(|(x, c)| (x - c) / s.spread).collect()).collect();
    let step = (n / 20_000).max(1);
    let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
    for a in 0..z.len() {
        for b in a + 1..z.len() {
            let (mut sxy, mut sxx, mut syy, mut k) = (0.0, 0.0, 0.0, 0usize);
            for i in (0..n).step_by(step) {
                let (x, y) = (z[a][i], z[b][i]);
                if !x.is_finite() || !y.is_finite() || x.abs() > 10.0 || y.abs() > 10.0 {
                    continue;
                }
                sxy += x * y;
                sxx += x * x;
                syy += y * y;
                k += 1;
            }
            let r = sxy / (sxx * syy).sqrt();
            if k >= 30 && r.abs() >= 0.9 && r.abs() < 0.99999 {
                pairs.push((a, b, r));
            }
        }
    }
    pairs.sort_by(|x, y| y.2.abs().total_cmp(&x.2.abs()));
    struct Hit {
        score: f64,
        other: usize,
        slope: f64,
        pairs: usize,
    }
    let mut out: IndexMap<usize, IndexMap<usize, Hit>> = IndexMap::new();
    for &(a, b, r) in pairs.iter().take(20) {
        let e: Vec<f64> = (0..n).map(|i| z[a][i] - r * z[b][i]).collect();
        let mut se = crate::stats::median_of(e.iter().map(|x| x.abs())) * 1.4826;
        if se == 0.0 || se.is_nan() {
            se = 1.0;
        }
        let d: Vec<f64> = e.iter().map(|x| x.abs() / se).collect();
        let q = extremes(&d);
        for i in 0..n {
            let sc = d[i] / q;
            if !(sc > floor) {
                continue;
            }
            let row = out.entry(i).or_default();
            for (col, other) in [(a, b), (b, a)] {
                match row.get_mut(&col) {
                    None => {
                        row.insert(col, Hit { score: sc, other, slope: r, pairs: 1 });
                    }
                    Some(h) => {
                        h.pairs += 1;
                        if sc > h.score {
                            h.score = sc;
                            h.other = other;
                            h.slope = r;
                        }
                    }
                }
            }
        }
    }
    let mut findings = Vec::new();
    for (row, hits) in out {
        // The column in the most out-of-line pairs; on a tie, the one further from its own usual value.
        let mut blame = 0;
        let mut best = f64::NEG_INFINITY;
        for (&col, h) in &hits {
            let key = h.pairs as f64 * 1e6 + z[col][row].abs();
            if key > best {
                best = key;
                blame = col;
            }
        }
        let h = &hits[&blame];
        let zhat = h.slope * z[h.other][row];
        let u = scaled[blame].centre[row] + scaled[blame].spread * zhat;
        let expected = if scaled[blame].logged { u.exp() } else { u };
        findings.push(Finding {
            row,
            column: columns[blame].name.to_string(),
            value: columns[blame].values[row],
            score: h.score,
            reason: Reason::Pair { other: columns[h.other].name.to_string(), expected },
        });
    }
    findings
}

/// Groups of related columns: those correlated at least 0.6 in size, on the
/// log scale for positive amounts, across the whole column or within groups
/// of rows. Returns each column's group.
pub fn column_clusters(columns: &[Input], grouped: bool, prepared: &[Scaled]) -> HashMap<String, usize> {
    let n = columns.first().map_or(0, |c| c.values.len());
    let mut parent: Vec<usize> = (0..columns.len()).collect();
    fn find(p: &mut [usize], i: usize) -> usize {
        if p[i] == i {
            i
        } else {
            let r = find(p, p[i]);
            p[i] = r;
            r
        }
    }
    let step = (n / 20_000).max(1);
    let rows: Vec<usize> = (0..n).step_by(step).collect();
    let scaled = |in_group: bool| -> Vec<Vec<f64>> {
        prepared
            .iter()
            .map(|s| {
                let z: Vec<f64> = if in_group {
                    rows.iter().map(|&i| s.u[i] - s.centre[i]).collect()
                } else {
                    let m = crate::stats::median_of(rows.iter().map(|&i| s.u[i]));
                    rows.iter().map(|&i| s.u[i] - m).collect()
                };
                let mut sd = crate::stats::median_of(z.iter().map(|x| x.abs())) * 1.4826;
                if sd == 0.0 || sd.is_nan() {
                    sd = 1.0;
                }
                z.iter().map(|x| x / sd).collect()
            })
            .collect()
    };
    let sets = if grouped { vec![scaled(false), scaled(true)] } else { vec![scaled(false)] };
    for zs in sets {
        for a in 0..zs.len() {
            for b in a + 1..zs.len() {
                let (mut sxy, mut sxx, mut syy, mut k) = (0.0, 0.0, 0.0, 0usize);
                for i in 0..rows.len() {
                    let (x, y) = (zs[a][i], zs[b][i]);
                    if !x.is_finite() || !y.is_finite() || x.abs() > 10.0 || y.abs() > 10.0 {
                        continue;
                    }
                    sxy += x * y;
                    sxx += x * x;
                    syy += y * y;
                    k += 1;
                }
                if k >= 30 && (sxy / (sxx * syy).sqrt()).abs() >= 0.6 {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    parent[ra] = rb;
                }
            }
        }
    }
    (0..columns.len()).map(|i| (columns[i].name.to_string(), find(&mut parent, i))).collect()
}
