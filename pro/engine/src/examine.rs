//! The whole examination of a dataset: what it is (plan.rs), checks of whole
//! columns (checks.rs), then values and rows (analyse.rs), all gathered into
//! issues ranked by how likely each is a mistake.
//!
//! Codes for "missing" and placeholder dates are found first and treated as
//! missing afterwards, so that 150 answers of -99 are one issue, not 150
//! unusual values.

use std::collections::{HashMap, HashSet};

use indexmap::IndexMap;
use serde::Serialize;
use serde_json::{json, Value};

use crate::analyse::{analyse_observations, analyse_values, repeats, Analysis, Internal, KeyColumn, Options, ValueFinding};
use crate::cells::{Input, Reason};
use crate::checks::{at_bound, at_edge, bounds_together, coverage, level_shifts, missing_codes, missing_stretches, off_scale, placeholder_dates, q, same_columns, text_checks, Issue};
use crate::plan::{as_codes, Column, Data, Plan, Role, Values};
use crate::rules::Active;

#[derive(Clone, Debug, Serialize)]
pub struct Examined {
    #[serde(flatten)]
    pub analysis: Analysis,
    pub issues: Vec<Issue>,
    /// Orders between columns kept in every row compared (lower, upper): what was found to hold.
    pub orders: Vec<(String, String)>,
    /// What became of each rule: ran, turned off, or not applying to this file (and why).
    pub ran: Vec<crate::rules::Ran>,
    /// Every order found in nearly every row, kept or broken: to count over every row of a large file.
    #[serde(skip)]
    pub candidates: Vec<(String, String)>,
    /// Each column's calibration from these rows: kept so a check of every row starts from it, not from checking them again.
    #[serde(skip)]
    pub calib: Vec<(String, crate::cells::ColumnCalib)>,
}

/// What the examination is asked to do, beside the analysis options.
#[derive(Clone, Debug, Default)]
pub struct Settings {
    pub options: Options,
    /// Measured columns left out of the checks.
    pub exclude: Vec<String>,
    /// Rows read in blocks from across a file: patterns over time are not looked for.
    pub sampled: bool,
    /// Whether every column of the dataset was read, so rows equal in them are copies.
    pub whole_rows: bool,
    /// Rules turned off, by id (see `rules::RULES`): their work is not done, their issues not told.
    pub off: Vec<String>,
}

impl Settings {
    /// What a file suggests: each value compared within the plan's own grouping, in its time's
    /// order, at the balanced level, on every column of rows read whole and in order.
    pub fn guessed(plan: &Plan) -> Settings {
        let s = &plan.shape;
        Settings {
            options: Options { within: s.within.clone(), time: s.time.clone(), level: Some(crate::analyse::Level::Balanced), pairs: true, ..Default::default() },
            exclude: vec![],
            sampled: false,
            whole_rows: true,
            off: vec![],
        }
    }
}

/// A column to group or order by, from any column read: numbers as they are, text as codes in the order first seen.
pub fn key_of(c: &Column, numbers: Option<&[f64]>) -> KeyColumn {
    match &c.values {
        Values::Numbers(v) => KeyColumn { name: c.name.clone(), dtype: c.dtype.clone(), values: numbers.unwrap_or(v).to_vec(), labels: None },
        Values::Codes(_) => KeyColumn { name: c.name.clone(), dtype: c.dtype.clone(), values: crate::plan::as_codes(c), labels: None },
        Values::Texts(t) => {
            let mut m: HashMap<&str, usize> = HashMap::new();
            let mut labels: Vec<String> = Vec::new();
            let values = t
                .iter()
                .map(|s| match s.as_deref() {
                    None => f64::NAN,
                    Some(s) => *m.entry(s).or_insert_with(|| {
                        labels.push(s.to_string());
                        labels.len() - 1
                    }) as f64,
                })
                .collect();
            KeyColumn { name: c.name.clone(), dtype: c.dtype.clone(), values, labels: Some(labels) }
        }
    }
}

pub struct First {
    pub internal: Internal,
    /// The measured columns' values as checked (codes for missing set aside).
    pub checked: Vec<(String, Vec<f64>)>,
    pub issues: Vec<Issue>,
    pub orders: Vec<(String, String)>,
    pub candidates: Vec<(String, String)>,
}

/// The first part: column checks, values, repeats.
pub fn examine_values(d: &Data, plan: &Plan, s: &Settings) -> First {
    let role: HashMap<&str, Role> = plan.roles.iter().map(|p| (p.name.as_str(), p.role)).collect();
    let by: HashMap<&str, &Column> = d.columns.iter().map(|c| (c.name.as_str(), c)).collect();
    let mut issues: Vec<Issue> = Vec::new();
    let used = |name: &str| !s.exclude.iter().any(|x| x == name);
    let opts = &s.options;
    let rules = Active::of(plan, s);
    // Values at a bound are found for the rule itself, and so that they are not also told as far off.
    let bounds = rules.any(&["bounds", "far"]);

    // Codes for missing, and placeholder dates: issues, then missing for the rest.
    // Each column on its own thread, gathered in column order.
    use rayon::prelude::*;
    let per: Vec<_> = d
        .columns
        .par_iter()
        .filter_map(|c| {
            let v = c.numbers()?;
            if !used(&c.name) {
                return None;
            }
            let mut issues = Vec::new();
            let r = role.get(c.name.as_str()).copied();
            let mut m: HashSet<usize> = HashSet::new();
            if matches!(r, Some(Role::Measure | Role::Code)) {
                let (found, mask) = missing_codes(&c.name, v);
                issues.extend(found);
                m = mask;
                if r == Some(Role::Measure) && bounds {
                    // After the codes for missing are set aside: -99 is not a floor.
                    let rest: Vec<f64> = v.iter().enumerate().map(|(i, &x)| if m.contains(&i) { f64::NAN } else { x }).collect();
                    issues.extend(at_bound(&c.name, &rest));
                }
            } else if r == Some(Role::Time) {
                let span = if Some(&c.name) == plan.shape.time.as_ref() { plan.shape.span } else { None };
                let (found, mask) = placeholder_dates(&c.name, &c.dtype, v, span);
                issues.extend(found);
                m = mask;
            }
            let kept = (!m.is_empty()).then(|| (c.name.clone(), v.iter().enumerate().map(|(i, &x)| if m.contains(&i) { f64::NAN } else { x }).collect()));
            Some((issues, kept))
        })
        .collect();
    let mut masked: HashMap<String, Vec<f64>> = HashMap::new();
    for (found, kept) in per {
        issues.extend(found);
        if let Some((name, v)) = kept {
            masked.insert(name, v);
        }
    }
    // A column's numbers as checked: with its codes for missing set aside, where it has any. Borrowed, not copied.
    fn values_of<'a>(masked: &'a HashMap<String, Vec<f64>>, c: &'a Column) -> &'a [f64] {
        masked.get(&c.name).map(Vec::as_slice).unwrap_or_else(|| c.numbers().unwrap_or(&[]))
    }
    let values = |c| values_of(&masked, c);

    for c in &d.columns {
        if !used(&c.name) {
            continue;
        }
        let r = role.get(c.name.as_str()).copied();
        if r == Some(Role::Code) && c.numbers().is_some() && rules.enabled("scales") {
            issues.extend(off_scale(&c.name, values(c)));
        }
        // Spellings are found for their own rule, and so that an attribute fixed for each entity is not told of them too.
        if matches!(r, Some(Role::Category | Role::Text)) && rules.any(&["spelling", "padded-codes", "fixed-attributes"]) {
            if let Some(t) = c.texts() {
                issues.extend(text_checks(&c.name, t));
            }
        }
        // Identifiers: only whether codes padded with zeros lost some.
        if r == Some(Role::Id) && rules.enabled("padded-codes") {
            if let Some(t) = c.texts() {
                issues.extend(crate::checks::id_checks(&c.name, t));
            }
        }
    }
    let numeric: Vec<(&str, &[f64])> = d
        .columns
        .iter()
        .filter(|c| used(&c.name) && matches!(role.get(c.name.as_str()), Some(Role::Measure | Role::Code)))
        .filter_map(|c| c.numbers().map(|v| (c.name.as_str(), v)))
        .collect();
    if rules.enabled("columns") {
        issues.extend(same_columns(&numeric));
    }

    let time_col = opts.time.as_deref().and_then(|t| by.get(t).copied()).filter(|c| c.numbers().is_some());
    let time = time_col.map(|c| (c.name.as_str(), c.dtype.as_str(), values(c)));
    let span = time.filter(|t| Some(t.0) == plan.shape.time.as_deref()).and(plan.shape.span);
    let measured: Vec<&Column> = d.columns.iter().filter(|c| c.numbers().is_some() && used(&c.name) && role.get(c.name.as_str()) == Some(&Role::Measure)).collect();
    // Each row's entity: one column's values, or one code for each combination of several.
    let entity: Option<Vec<f64>> = match opts.within.len() {
        0 => None,
        1 => by.get(opts.within[0].as_str()).map(|c| as_codes(c)),
        _ => {
            let keys: Option<Vec<KeyColumn>> = opts.within.iter().map(|w| by.get(w.as_str()).map(|c| key_of(c, None))).collect();
            keys.map(|k| crate::analyse::group_codes(&k.iter().collect::<Vec<_>>(), d.rows).0)
        }
    };
    // Patterns over time need the rows in one run: not blocks sampled from across a file.
    let series = if s.sampled { None } else { time };
    let stretch_cols: Vec<(&str, &[f64])> =
        d.columns.iter().filter(|c| used(&c.name) && role.get(c.name.as_str()) != Some(&Role::Id)).filter_map(|c| c.numbers().map(|v| (c.name.as_str(), v))).collect();
    if rules.enabled("columns") {
        issues.extend(missing_stretches(&stretch_cols, series, span));
    }
    // Periods missing are counted by the entity alone (a ticker), whatever its series under it.
    if series.is_some() && opts.within.first() == plan.shape.entity.as_ref() && rules.enabled("coverage") {
        let own = plan.shape.entity.as_deref().and_then(|e| by.get(e)).map(|c| as_codes(c));
        issues.extend(coverage(&plan.shape, own.as_deref(), series));
    }
    let measured_values: Vec<(String, Vec<f64>)> = measured.iter().map(|c| (c.name.clone(), values(c).to_vec())).collect();
    if let Some(t) = series {
        let cols: Vec<(&str, &[f64])> = measured_values.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
        if rules.enabled("level-shifts") {
            issues.extend(level_shifts(&cols, t, span, entity.as_deref()));
        }
        // The dates' own steps: a frequency that changes from some date on.
        let frequency = rules.enabled("frequency");
        let mut distinct: Vec<f64> = t.2.iter().copied().filter(|x| x.is_finite() && span.is_none_or(|(a, b)| *x >= a && *x <= b)).collect();
        distinct.sort_by(|a, b| a.total_cmp(b));
        distinct.dedup();
        if frequency {
            issues.extend(crate::checks::frequency_change(t.0, t.1, &distinct));
        }
        // Entities at different frequencies: each one's usual step between its dates.
        if let Some(own) = plan.shape.entity.as_deref().and_then(|e| by.get(e)).filter(|_| frequency).map(|c| as_codes(c)) {
            let mut per: HashMap<u64, Vec<f64>> = HashMap::new();
            for (i, &x) in t.2.iter().enumerate() {
                if x.is_finite() && !own[i].is_nan() && span.is_none_or(|(a, b)| x >= a && x <= b) {
                    per.entry(own[i].to_bits()).or_default().push(x);
                }
            }
            let mut steps: HashMap<&'static str, usize> = HashMap::new();
            for v in per.values_mut() {
                if let Some(s) = crate::checks::entity_step(v, t.1) {
                    *steps.entry(s).or_insert(0) += 1;
                }
            }
            issues.extend(crate::checks::mixed_frequencies(t.0, &steps, plan.shape.entity.as_deref()));
        }
        // Order matters where rows follow a series in time (lags, changes), not among events.
        if matches!(plan.shape.kind, crate::plan::Kind::Panel | crate::plan::Kind::Series) && rules.enabled("time-order") {
            issues.extend(crate::checks::out_of_order(t.0, t.2, entity.as_deref(), span));
        }
        // Values held still: in series order, where time steps regularly.
        if plan.shape.frequency.is_some_and(|f| f != crate::plan::Frequency::Irregular) && rules.enabled("carried-forward") {
            let ids: Option<Vec<u64>> = entity.as_deref().map(|e| e.iter().map(|x| x.to_bits()).collect());
            let order = crate::checks::series_order(d.rows, t.2, ids.as_deref());
            issues.extend(crate::checks::carried_forward(&cols, &order, ids.as_deref()));
        }
    }
    // Totals equal to the sum of their parts in nearly every row.
    if rules.enabled("totals") {
        let cols: Vec<(&str, &[f64])> = measured_values.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
        issues.extend(crate::checks::totals(&cols));
    }
    // Attributes fixed for each entity but for a few rows: categories, codes, other identifiers.
    if let Some(e) = plan.shape.entity.as_deref().and_then(|e| by.get(e)).filter(|_| rules.enabled("fixed-attributes")) {
        let own = as_codes(e);
        let attrs: Vec<(String, Vec<f64>)> = d
            .columns
            .iter()
            .filter(|c| used(&c.name) && c.name != e.name && !opts.within.contains(&c.name) && Some(&c.name) != opts.time.as_ref())
            .filter(|c| matches!(role.get(c.name.as_str()), Some(Role::Category | Role::Code | Role::Id)))
            .map(|c| (c.name.clone(), as_codes(c)))
            .collect();
        let cols: Vec<(&str, &[f64])> = attrs.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
        // A column whose spellings differ is told so already: the same rows, not a second issue.
        let spelt: HashSet<String> = issues.iter().filter(|i| matches!(i.kind, "text-variants" | "misspelt")).filter_map(|i| i.column.clone()).collect();
        issues.extend(crate::checks::constant_within(&cols, &own).into_iter().filter(|i| !i.column.as_ref().is_some_and(|c| spelt.contains(c))));
    }
    // Orders that hold between columns in nearly every row: measures, and dates with dates.
    let ordered: Vec<(&str, &str, &[f64])> = d
        .columns
        .iter()
        .filter(|c| used(&c.name) && c.numbers().is_some() && matches!(role.get(c.name.as_str()), Some(Role::Measure | Role::Time)))
        .map(|c| (c.name.as_str(), c.dtype.as_str(), values(c)))
        .collect();
    let (broken, orders, candidates) = if rules.enabled("orders") { crate::checks::find_orders(&ordered) } else { Default::default() };
    issues.extend(broken);

    // Values: the measurements, and the time column (a date ninety years off is worth finding).
    let mut checked = measured_values;
    if let Some((tname, _, tv)) = time {
        if !checked.iter().any(|c| c.0 == tname) && role.get(tname) == Some(&Role::Time) {
            checked.push((tname.to_string(), tv.to_vec()));
        }
    }
    let keys: Vec<KeyColumn> = d
        .columns
        .iter()
        .filter(|c| opts.within.contains(&c.name) || Some(&c.name) == opts.time.as_ref() || matches!(role.get(c.name.as_str()), Some(Role::Id | Role::Code | Role::Category)))
        .map(|c| key_of(c, c.numbers().map(|_| values(c))))
        .collect();
    // Spikes only where time steps regularly: rows of events at irregular times are not a series.
    let spikes = plan.shape.frequency.is_some_and(|f| f != crate::plan::Frequency::Irregular) && rules.enabled("spikes");
    let inputs: Vec<Input> = checked.iter().map(|(n, v)| Input { name: n, values: v }).collect();
    let mut internal = analyse_values(&inputs, &keys, &Options { spikes, pairs: opts.pairs && rules.enabled("pairs"), key: plan.shape.key.clone(), ..opts.clone() });
    // Copies of whole rows: equal in every column read, and only when every column of the dataset was read.
    // Found for their own rule, and so that keys repeated only because whole rows are can be told as copies.
    if s.whole_rows && rules.any(&["copied-rows", "repeated-keys"]) {
        let all: Vec<Vec<f64>> = d.columns.iter().map(|c| key_of(c, None).values).collect();
        let refs: Vec<&[f64]> = all.iter().map(|v| v.as_slice()).collect();
        let (r, _) = repeats(&refs, d.rows, 20);
        internal.a.repeated_rows = Some(r);
    }
    First { internal, checked, issues: bounds_together(issues), orders, candidates }
}

/// Issues made of value findings: one per column and kind of reason.
pub fn value_issues(values: &[ValueFinding], times: &HashSet<String>) -> Vec<Issue> {
    let mut groups: IndexMap<(String, String), Vec<&ValueFinding>> = IndexMap::new();
    for f in values {
        let r = &f.finding.reason;
        let k = match r {
            Reason::Pair { other, .. } => format!("pair:{other}"),
            _ => r.name().to_string(),
        };
        groups.entry((f.finding.column.clone(), k)).or_default().push(f);
    }
    let mut out = Vec::new();
    for ((column, k), fs) in groups {
        let kind = k.split(':').next().unwrap().to_string();
        // Dates far from the rest are mistakes more often than measurements far out are.
        let weight = match kind.as_str() {
            "sign" | "shift" => 3,
            "far" if times.contains(&column) => 3,
            "far" => {
                if fs.len() <= 20 {
                    2
                } else {
                    1
                }
            }
            _ => 2,
        };
        // A change of units: how many values at each power of ten, most first.
        let mut ratios: IndexMap<u64, (f64, usize)> = IndexMap::new();
        if kind == "shift" {
            for f in &fs {
                let r = f.finding.reason.ratio().unwrap();
                ratios.entry(r.to_bits()).or_insert((r, 0)).1 += 1;
            }
        }
        let mut ratios: Vec<(f64, usize)> = ratios.into_values().collect();
        ratios.sort_by(|a, b| b.1.cmp(&a.1));
        // Ten times is often real (a day's volume, a firm's growth); a hundred or a thousand rarely is.
        let weight = if kind == "shift" && ratios.iter().all(|(r, _)| r.log10().abs() < 1.5) { 2 } else { weight };
        let other = if kind == "pair" { Value::String(k[5..].to_string()) } else { Value::Null };
        let mut issue = Issue::new(
            "values",
            weight,
            Some(&column),
            fs.len(),
            fs.iter().take(50).map(|f| f.finding.row).collect(),
            json!({ "reason": kind, "ratios": ratios, "other": other, "top": fs[0], "flagged": fs.iter().map(|f| f.finding.value).filter(|x| x.is_finite()).sum::<f64>(), "flaggedSquares": fs.iter().map(|f| f.finding.value).filter(|x| x.is_finite()).map(|x| x * x).sum::<f64>(), "series": fs.iter().filter(|f| f.group >= 0).map(|f| f.group).collect::<HashSet<i64>>().len(), "periods": fs.iter().filter(|f| f.time.is_finite()).map(|f| f.time.to_bits()).collect::<HashSet<u64>>().len() }),
        );
        if kind == "sign" {
            issue = issue.when(format!("{} < 0", q(&column)));
        }
        issue.drill = Some(json!({ "tab": "values", "filter": { "column": column, "kind": kind } }));
        out.push(issue);
    }
    together(out, values)
}

/// One code for missing used in several columns (-99 in a survey's every
/// question), told once with the columns it is in.
fn codes_together(issues: Vec<Issue>) -> Vec<Issue> {
    let code = |i: &Issue| (i.kind == "missing-code").then(|| i.p.get("value").and_then(Value::as_f64)).flatten();
    let mut by: IndexMap<u64, Vec<usize>> = IndexMap::new();
    for (k, i) in issues.iter().enumerate() {
        if let Some(v) = code(i) {
            by.entry(v.to_bits()).or_default().push(k);
        }
    }
    let mut out: Vec<Option<Issue>> = issues.into_iter().map(Some).collect();
    for members in by.into_values().filter(|m| m.len() > 1) {
        let mut parts: Vec<Issue> = members.iter().map(|&k| out[k].take().unwrap()).collect();
        parts.sort_by(|a, b| b.count.cmp(&a.count));
        let columns: Vec<String> = parts.iter().filter_map(|i| i.column.clone()).collect();
        let condition = parts.iter().filter_map(|i| i.condition.as_ref().map(|c| format!("({c})"))).collect::<Vec<_>>().join(" OR ");
        // Each example row with the column it is in, so a jump lands on the cell.
        let mut cells: Vec<(usize, String)> = parts.iter().flat_map(|i| i.rows.iter().map(move |&r| (r, i.column.clone().unwrap_or_default()))).collect();
        cells.sort();
        cells.dedup_by_key(|c| c.0);
        cells.truncate(50);
        let rows: Vec<usize> = cells.iter().map(|c| c.0).collect();
        let mut first = parts.remove(0);
        first.count += parts.iter().map(|i| i.count).sum::<usize>();
        first.rows = rows;
        first.condition = Some(condition);
        first.p.insert("columns".into(), json!(columns));
        first.p.insert("cells".into(), json!(cells));
        out[members[0]] = Some(first);
    }
    out.into_iter().flatten().collect()
}

/// Columns whose values stand out on the same rows, as moving averages of
/// one measure do, told as one issue: one event seen in several columns, not
/// a list of near-identical lines. Two columns go together when at least half
/// the rows of the one with fewer are rows of the other.
fn together(issues: Vec<Issue>, values: &[ValueFinding]) -> Vec<Issue> {
    // Far values, one-period spikes and changes of units, each told together with their own kind.
    fn kind(i: &Issue) -> Option<&'static str> {
        match (i.kind, i.reason()) {
            ("values", Some("far")) => Some("far"),
            ("values", Some("spike")) => Some("spike"),
            ("values", Some("shift")) => Some("shift"),
            _ => None,
        }
    }
    let mut rows_of: IndexMap<&str, HashSet<usize>> = IndexMap::new();
    for f in values {
        rows_of.entry(f.finding.column.as_str()).or_default().insert(f.finding.row);
    }
    let empty = HashSet::new();
    let rows = |i: &Issue| i.column.as_deref().and_then(|c| rows_of.get(c)).unwrap_or(&empty);
    // Each issue joins the first family of its kind it overlaps, in order (most first within a family).
    let mut families: Vec<(Vec<usize>, HashSet<usize>, &'static str)> = Vec::new();
    for (k, i) in issues.iter().enumerate() {
        let Some(kd) = kind(i) else { continue };
        let r = rows(i);
        let joined = families.iter_mut().filter(|f| f.2 == kd).find(|(_, fr, _)| {
            let small = r.len().min(fr.len());
            small > 0 && r.iter().filter(|x| fr.contains(x)).count() * 2 >= small
        });
        match joined {
            Some((members, fr, _)) => {
                members.push(k);
                fr.extend(r);
            }
            None => families.push((vec![k], r.clone(), kd)),
        }
    }
    let mut merged: Vec<Option<Issue>> = issues.into_iter().map(Some).collect();
    for (members, fr, kd) in families.into_iter().filter(|(m, _, _)| m.len() > 1) {
        let mut parts: Vec<Issue> = members.iter().map(|&k| merged[k].take().unwrap()).collect();
        parts.sort_by(|a, b| b.count.cmp(&a.count));
        let columns: Vec<String> = parts.iter().filter_map(|i| i.column.clone()).collect();
        // Each example row with the column that stood out on it, so a jump lands on the cell.
        let mut cells: Vec<(usize, String)> = values.iter().filter(|f| columns.contains(&f.finding.column) && fr.contains(&f.finding.row)).map(|f| (f.finding.row, f.finding.column.clone())).collect();
        cells.sort();
        cells.dedup_by_key(|c| c.0);
        cells.truncate(50);
        let rows: Vec<usize> = cells.iter().map(|c| c.0).collect();
        let mut first = parts.remove(0);
        first.count += parts.iter().map(|i| i.count).sum::<usize>();
        first.weight = parts.iter().map(|i| i.weight).fold(first.weight, u8::max);
        first.rows = rows;
        // Ratios of a change of units, summed over the columns.
        if kd == "shift" {
            let mut ratios: IndexMap<u64, (f64, u64)> = IndexMap::new();
            for i in std::iter::once(&first).chain(parts.iter()) {
                for x in i.p.get("ratios").and_then(Value::as_array).into_iter().flatten() {
                    if let (Some(r), Some(c)) = (x.get(0).and_then(Value::as_f64), x.get(1).and_then(Value::as_u64)) {
                        ratios.entry(r.to_bits()).or_insert((r, 0)).1 += c;
                    }
                }
            }
            let mut ratios: Vec<(f64, u64)> = ratios.into_values().collect();
            ratios.sort_by(|a, b| b.1.cmp(&a.1));
            first.p.insert("ratios".into(), json!(ratios));
        }
        first.p.insert("columns".into(), json!(columns));
        first.p.insert("cells".into(), json!(cells));
        first.drill = Some(json!({ "tab": "values", "filter": { "columns": columns, "kind": kd } }));
        merged[members[0]] = Some(first);
    }
    merged.into_iter().flatten().collect()
}

/// Each checked column's sum, sum of squares and count of finite values (codes for missing set aside).
pub type Sums = HashMap<String, (f64, f64, usize)>;

/// What the telling of issues needs to know of the file, beside the findings.
pub struct Told<'a> {
    /// The time columns, whose far values weigh more.
    pub times: &'a HashSet<String>,
    /// To tell how far an issue's values move their column's mean and spread.
    pub sums: &'a Sums,
    /// For rows at irregular times (trades, visits), which have no key, the share of rows sharing their
    /// moment with another (as the plan counted it): where rows alike at one moment may be real.
    pub events: Option<f64>,
    /// The rules in force: what is turned off is not told.
    pub rules: &'a Active,
    /// Whether every row of a large file was read in one pass (some rules then tell of the rows read first).
    pub whole: bool,
}

/// Everything, for the window: the analysis cut short, and issues counted on the full lists.
pub fn finish(mut a: Analysis, column_issues: Vec<Issue>, told: &Told) -> Examined {
    let Told { times, sums, events, rules, whole } = *told;
    // Rows at one moment, many more than the copies among them: copies may be real (several fills
    // of an order); else copies stand out, as rows entered twice.
    let crowded_moments = events.zip(a.repeated_rows.as_ref()).is_some_and(|(share, r)| share >= 3.0 * r.rows as f64 / a.rows.max(1) as f64);
    if events.is_some() {
        a.repeated_keys = None;
    }
    // Values held at a bound are told as that, not as values out of place too.
    let pairs: Vec<(String, f64)> = column_issues
        .iter()
        .filter(|i| i.kind == "at-bound")
        .flat_map(|b| match b.p.get("bounds").and_then(Value::as_array) {
            Some(list) => list.iter().filter_map(|x| Some((x.get(0)?.as_str()?.to_string(), x.get(1)?.as_f64()?))).collect::<Vec<_>>(),
            None => vec![(b.column.clone().unwrap_or_default(), b.p.get("value").and_then(Value::as_f64).unwrap_or(f64::NAN))],
        })
        .collect();
    if !pairs.is_empty() {
        let before = a.values.len();
        a.values.retain(|f| !pairs.iter().any(|(c, edge)| *c == f.finding.column && at_edge(f.finding.value, *edge)));
        a.values_total -= before - a.values.len();
    }
    // Findings of rules turned off are not listed, after what one finding does to another is settled.
    let before = a.values.len();
    a.values.retain(|f| rules.tells_reason(f.finding.reason.name()));
    a.values_total -= before - a.values.len();
    let mut issues = codes_together(column_issues);
    let mut values = value_issues(&a.values, times);
    // What the values of one column's issue do to its mean: told where it moves by a twentieth or more.
    for i in values.iter_mut().filter(|i| !i.p.contains_key("columns") && i.reason() != Some("pair") && !times.contains(i.column.as_deref().unwrap_or(""))) {
        let (Some(&(sum, squares, n)), Some(f), Some(f2)) =
            (sums.get(i.column.as_deref().unwrap_or("")), i.p.get("flagged").and_then(Value::as_f64), i.p.get("flaggedSquares").and_then(Value::as_f64))
        else {
            continue;
        };
        if n <= i.count + 1 {
            continue;
        }
        let with = sum / n as f64;
        let m = (n - i.count) as f64;
        let without = (sum - f) / m;
        let sd = |s: f64, s2: f64, k: f64| ((s2 / k - (s / k).powi(2)).max(0.0) * k / (k - 1.0).max(1.0)).sqrt();
        let (sd_with, sd_without) = (sd(sum, squares, n as f64), sd(sum - f, squares - f2, m));
        if (with - without).abs() >= 0.05 * without.abs().max(f64::MIN_POSITIVE) && with.is_finite() && without.is_finite() {
            i.p.insert("mean".into(), json!([with, without]));
            // The spread too, where it moves by half or more.
            if sd_with.is_finite() && sd_without > 0.0 && (sd_with / sd_without >= 1.5 || sd_without / sd_with.max(f64::MIN_POSITIVE) >= 1.5) {
                i.p.insert("sd".into(), json!([sd_with, sd_without]));
            }
        }
    }
    issues.extend(values);
    // Keys repeated only because whole rows are: the copies say it all.
    let keys_are_copies = match (&a.repeated_keys, &a.repeated_rows) {
        (Some(k), Some(r)) => k.rows == r.rows && k.examples == r.examples,
        _ => false,
    };
    if let Some(k) = a.repeated_keys.as_ref().filter(|k| k.sets > 0 && !keys_are_copies) {
        let share = k.rows as f64 / a.rows.max(1) as f64;
        let mut i = Issue::new(
            "repeated-keys",
            if share > 0.2 { 1 } else { 3 },
            None,
            k.rows,
            k.examples.iter().flatten().take(50).copied().collect(),
            json!({ "key": k.key, "sets": k.sets, "share": share }),
        );
        i.drill = Some(json!({ "tab": "repeats" }));
        issues.push(i);
    }
    if let Some(r) = a.repeated_rows.as_ref().filter(|r| r.sets > 0) {
        let mut i = Issue::new("repeated-rows", if crowded_moments { 2 } else { 3 }, None, r.rows, r.examples.iter().flatten().take(50).copied().collect(), json!({ "sets": r.sets, "events": crowded_moments }));
        i.drill = Some(json!({ "tab": "repeats" }));
        issues.push(i);
    }
    if let Some(o) = a.observations.as_ref().filter(|o| !o.is_empty()) {
        let mut i = Issue::new("rows", 2, None, o.len(), o.iter().take(50).map(|o| o.row).collect(), json!({}));
        i.drill = Some(json!({ "tab": "observations" }));
        issues.push(i);
    }
    // What a rule turned off would have told is left out here, once every issue is settled:
    // so turning a rule off takes away its own issues and no others.
    issues.retain(|i| rules.tells(i));
    if !rules.enabled("repeated-keys") {
        a.repeated_keys = None;
    }
    if !rules.enabled("copied-rows") {
        a.repeated_rows = None;
    }
    if !rules.enabled("rows") {
        a.observations = None;
    }
    issues.sort_by(|x, y| y.weight.cmp(&x.weight).then(y.count.cmp(&x.count)));
    a.values.truncate(2000);
    let ran = rules.report(&issues, whole);
    Examined { analysis: a, issues, orders: vec![], ran, candidates: vec![], calib: vec![] }
}

/// The names of the time columns, whose far values weigh more.
pub fn times_of(plan: &Plan) -> HashSet<String> {
    plan.roles.iter().filter(|r| r.role == Role::Time).map(|r| r.name.clone()).collect()
}

/// Both parts at once.
pub fn examine_all(d: &Data, plan: &Plan, s: &Settings) -> Examined {
    let first = examine_values(d, plan, s);
    let calib = first.internal.calib.clone();
    let (orders, candidates) = (first.orders, first.candidates);
    let inputs: Vec<Input> = first.checked.iter().map(|(n, v)| Input { name: n, values: v }).collect();
    let sums: Sums = first
        .checked
        .iter()
        .map(|(n, v)| (n.clone(), v.iter().filter(|x| x.is_finite()).fold((0.0, 0.0, 0), |(s, s2, k), &x| (s + x, s2 + x * x, k + 1))))
        .collect();
    let rules = Active::of(plan, s);
    // Rows that do not fit across columns: the forest is grown only if its rule is on.
    let done = if rules.enabled("rows") { analyse_observations(first.internal, &inputs, &s.options) } else { first.internal };
    let mut e = finish(done.a, first.issues, &Told { times: &times_of(plan), sums: &sums, events: plan.shape.moments(), rules: &rules, whole: false });
    e.calib = calib;
    e.orders = orders;
    e.candidates = candidates;
    e
}
