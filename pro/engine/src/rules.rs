//! The checks as rules, as a linter has them: each with a name, the kinds of
//! issue it tells, and what a file must have for it to apply (a time column,
//! an entity, rows in order). A rule can be turned off; one that does not
//! apply to a file is not run, and says why.
//!
//! A rule is a function over what the file's rules share (`Context`), where
//! each shared piece is worked out once, the first time a rule asks. Five
//! rules have no function of their own: values far off, in other units, of
//! the wrong sign, spiking, or out of line with another column all come from
//! one scoring of each value against its column and series, and repeated keys,
//! copied rows and rows that do not fit from one look at whole rows. Those are
//! told by what that scoring found; turned off, spikes, pairs and rows save
//! their part of it.
//!
//! Over every row of a file too large to hold, a rule that one pass can serve
//! has a second form (`pass`, in `stream::counts`): what it counts in a batch
//! of rows, how batches' counts add up, and what it tells of them all. The
//! rest are told from the rows read first, and say so.
//!
//! Rules do not depend on one another: turning one off removes its issues and
//! no others. Where two share work (values far off, in other units and of the
//! wrong sign come from one scoring of each column), the work is done once if
//! either is on. Where one tells what another would have told differently (a
//! spelling written two ways is not also an attribute that changes), the
//! telling is settled before any rule's issues are left out.

use serde::Serialize;

use std::collections::{HashMap, HashSet};

use crate::checks::{self, Issue};
use crate::context::Context;
use crate::examine::Settings;
use crate::plan::{Frequency, Kind, Plan, Role};
use crate::stream::counts::{self, count, Count};

/// What a rule looks at: how the window lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Group {
    Values,
    Text,
    Time,
    Between,
    Rows,
}

/// Why a rule does not apply to a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Unmet {
    /// No column of the kind it looks at (measures, text, codes, dates).
    NoSuchColumns,
    /// No column orders the rows in time.
    NoTime,
    /// The times are at no regular step.
    IrregularTimes,
    /// The rows read are blocks from across a large file, not rows in order.
    RowsReadInBlocks,
    /// No column names what each row is of.
    NoEntity,
    /// Not entities followed over regular periods.
    NotAPanel,
    /// Some columns were not read, so rows alike in those read may differ.
    NotEveryColumnRead,
    /// Each series' rows are spread through the file, so one pass does not see them in order.
    SeriesSpread,
}

pub struct Rule {
    pub id: &'static str,
    pub group: Group,
    /// The kinds of issue it tells: an issue's kind, or `values:` and a reason.
    pub kinds: &'static [&'static str],
    /// Whether it needs rows together and in order, which one pass over a large file cannot give.
    pub needs_rows_together: bool,
    /// What it asks of a file: the one judgement both for whether it runs and for what the window says.
    applies: fn(&Facts) -> Option<Unmet>,
    /// Its check, over what the file's rules share; None where it is told by the scoring of values and rows.
    pub run: Option<fn(&Context) -> Vec<Issue>>,
    /// Its part in one pass over every row of a large file (`stream::counts`): None where one pass
    /// cannot serve it, and it is told from the rows read first, or it comes from the scoring.
    pub(crate) pass: Option<fn() -> Box<dyn Count>>,
}

/// What rules ask of a file, worked out once.
pub struct Facts {
    measures: usize,
    codes: usize,
    texts: usize,
    ids_as_text: usize,
    dates: usize,
    has_time: bool,
    regular: bool,
    in_order: bool,
    /// Whether each series' rows are spread through a file read in one pass.
    spread: bool,
    entity: bool,
    grouped_by_entity: bool,
    kind: Kind,
    whole_rows: bool,
    keyed: bool,
}

impl Facts {
    pub fn of(plan: &Plan, s: &Settings) -> Facts {
        let used = |name: &str| !s.exclude.iter().any(|x| x == name);
        let count = |f: &dyn Fn(Role) -> bool| plan.roles.iter().filter(|r| used(&r.name) && f(r.role)).count();
        let numeric = |dtype: &str| !dtype.to_ascii_uppercase().starts_with("VARCHAR");
        let sh = &plan.shape;
        Facts {
            measures: count(&|r| r == Role::Measure),
            codes: count(&|r| r == Role::Code),
            texts: count(&|r| matches!(r, Role::Category | Role::Text)),
            ids_as_text: plan.roles.iter().filter(|r| used(&r.name) && r.role == Role::Id && !numeric(&r.dtype)).count(),
            dates: count(&|r| r == Role::Time),
            has_time: s.options.time.is_some(),
            regular: sh.frequency.is_some_and(|f| f != Frequency::Irregular),
            in_order: !s.sampled,
            spread: false,
            entity: sh.entity.is_some(),
            grouped_by_entity: s.options.within.first() == sh.entity.as_ref(),
            kind: sh.kind,
            whole_rows: s.whole_rows,
            keyed: (!s.options.within.is_empty() && s.options.time.is_some()) || sh.key.is_some(),
        }
    }
}

fn measures(f: &Facts) -> Option<Unmet> {
    (f.measures == 0).then_some(Unmet::NoSuchColumns)
}

/// Over time, in the file's own order: a time column, and rows not read in blocks.
fn in_time(f: &Facts) -> Option<Unmet> {
    if !f.has_time {
        Some(Unmet::NoTime)
    } else if !f.in_order {
        Some(Unmet::RowsReadInBlocks)
    } else {
        None
    }
}

/// Series in order at a regular step: also not spread through a file read in one pass.
fn regular_series(f: &Facts) -> Option<Unmet> {
    in_time(f).or((!f.regular).then_some(Unmet::IrregularTimes)).or(f.spread.then_some(Unmet::SeriesSpread))
}

// --- Each rule's check ---------------------------------------------------------

fn run_scales(c: &Context) -> Vec<Issue> {
    c.columns(&[Role::Code]).filter(|x| x.numbers().is_some()).flat_map(|x| checks::off_scale(&x.name, c.values(x))).collect()
}

/// Columns that copy another or hold one value, and stretches or most of a column missing.
fn run_columns(c: &Context) -> Vec<Issue> {
    let numeric: Vec<(&str, &[f64])> = c.columns(&[Role::Measure, Role::Code]).filter_map(|x| x.numbers().map(|v| (x.name.as_str(), v))).collect();
    let mut out = checks::same_columns(&numeric);
    let all: Vec<(&str, &[f64])> = c.d.columns.iter().filter(|x| c.used(&x.name) && c.role(&x.name) != Some(Role::Id)).filter_map(|x| x.numbers().map(|v| (x.name.as_str(), v))).collect();
    out.extend(checks::missing_stretches(&all, c.series(), c.span()));
    out
}

fn run_spelling(c: &Context) -> Vec<Issue> {
    c.text().iter().filter(|i| i.kind != "zeros-lost").cloned().collect()
}

/// Codes padded with zeros that lost some: among categories, and among identifiers kept as text.
fn run_padded_codes(c: &Context) -> Vec<Issue> {
    let mut out: Vec<Issue> = c.text().iter().filter(|i| i.kind == "zeros-lost").cloned().collect();
    out.extend(c.columns(&[Role::Id]).filter_map(|x| x.texts().and_then(|t| checks::id_checks(&x.name, t))));
    out
}

fn run_level_shifts(c: &Context) -> Vec<Issue> {
    c.series().map_or(vec![], |t| checks::level_shifts(&c.measures(), t, c.span(), c.entity()))
}

fn run_carried_forward(c: &Context) -> Vec<Issue> {
    let Some(t) = c.series() else { return vec![] };
    let ids: Option<Vec<u64>> = c.entity().map(|e| e.iter().map(|x| x.to_bits()).collect());
    let order = checks::series_order(c.d.rows, t.2, ids.as_deref());
    checks::carried_forward(&c.measures(), &order, ids.as_deref())
}

/// Periods missing are counted by the entity alone (a ticker), whatever its series under it.
fn run_coverage(c: &Context) -> Vec<Issue> {
    checks::coverage(&c.plan.shape, c.own_entity(), c.series())
}

/// A frequency that changes from some date on, and entities at different frequencies.
fn run_frequency(c: &Context) -> Vec<Issue> {
    let Some(t) = c.series() else { return vec![] };
    let span = c.span();
    let within = |x: f64| x.is_finite() && span.is_none_or(|(a, b)| x >= a && x <= b);
    let mut distinct: Vec<f64> = t.2.iter().copied().filter(|x| within(*x)).collect();
    distinct.sort_by(|a, b| a.total_cmp(b));
    distinct.dedup();
    let mut out: Vec<Issue> = checks::frequency_change(t.0, t.1, &distinct).into_iter().collect();
    if let Some(own) = c.own_entity() {
        let mut per: HashMap<u64, Vec<f64>> = HashMap::new();
        for (i, &x) in t.2.iter().enumerate() {
            if within(x) && !own[i].is_nan() {
                per.entry(own[i].to_bits()).or_default().push(x);
            }
        }
        let mut steps: HashMap<&'static str, usize> = HashMap::new();
        for v in per.values_mut() {
            if let Some(s) = checks::entity_step(v, t.1) {
                *steps.entry(s).or_insert(0) += 1;
            }
        }
        out.extend(checks::mixed_frequencies(t.0, &steps, c.plan.shape.entity.as_deref()));
    }
    out
}

fn run_time_order(c: &Context) -> Vec<Issue> {
    c.series().and_then(|t| checks::out_of_order(t.0, t.2, c.entity(), c.span())).into_iter().collect()
}

/// Attributes fixed for each entity but for a few rows: categories, codes, other identifiers.
/// A column whose spellings differ is told so by its own rule: the same rows, not a second issue.
fn run_fixed_attributes(c: &Context) -> Vec<Issue> {
    let (Some(own), Some(entity)) = (c.own_entity(), c.plan.shape.entity.as_deref()) else { return vec![] };
    let opts = &c.s.options;
    let attrs: Vec<(String, Vec<f64>)> = c
        .columns(&[Role::Category, Role::Code, Role::Id])
        .filter(|x| x.name != entity && !opts.within.contains(&x.name) && Some(&x.name) != opts.time.as_ref())
        .map(|x| (x.name.clone(), crate::plan::as_codes(x)))
        .collect();
    let cols: Vec<(&str, &[f64])> = attrs.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
    let spelt: HashSet<&str> = c.text().iter().filter(|i| matches!(i.kind, "text-variants" | "misspelt")).filter_map(|i| i.column.as_deref()).collect();
    checks::constant_within(&cols, own).into_iter().filter(|i| !i.column.as_deref().is_some_and(|x| spelt.contains(x))).collect()
}

/// Every rule, in the order the window lists them.
pub static RULES: &[Rule] = &[
    Rule { id: "missing-codes", group: Group::Values, kinds: &["missing-code"], needs_rows_together: false, applies: |f| (f.measures + f.codes == 0).then_some(Unmet::NoSuchColumns), run: Some(|c| c.codes_for_missing.clone()), pass: Some(count::<counts::MissingCodes>) },
    Rule { id: "far", group: Group::Values, kinds: &["values:far"], needs_rows_together: false, applies: |f| (f.measures == 0 && !f.has_time).then_some(Unmet::NoSuchColumns), run: None, pass: None },
    Rule { id: "units", group: Group::Values, kinds: &["values:shift"], needs_rows_together: false, applies: measures, run: None, pass: None },
    Rule { id: "sign", group: Group::Values, kinds: &["values:sign"], needs_rows_together: false, applies: measures, run: None, pass: None },
    Rule { id: "bounds", group: Group::Values, kinds: &["at-bound"], needs_rows_together: false, applies: measures, run: Some(|c| c.bounds().to_vec()), pass: Some(count::<counts::Bounds>) },
    Rule { id: "scales", group: Group::Values, kinds: &["off-scale"], needs_rows_together: false, applies: |f| (f.codes == 0).then_some(Unmet::NoSuchColumns), run: Some(run_scales), pass: Some(count::<counts::Scales>) },
    Rule { id: "columns", group: Group::Values, kinds: &["identical", "constant", "mostly-missing", "missing-stretch"], needs_rows_together: false, applies: |_| None, run: Some(run_columns), pass: Some(count::<counts::Columns>) },
    Rule { id: "spelling", group: Group::Text, kinds: &["text-variants", "misspelt", "numbers-as-text"], needs_rows_together: false, applies: |f| (f.texts == 0).then_some(Unmet::NoSuchColumns), run: Some(run_spelling), pass: Some(count::<counts::Spelling>) },
    Rule { id: "padded-codes", group: Group::Text, kinds: &["zeros-lost"], needs_rows_together: false, applies: |f| (f.texts + f.ids_as_text == 0).then_some(Unmet::NoSuchColumns), run: Some(run_padded_codes), pass: Some(count::<counts::PaddedCodes>) },
    Rule { id: "placeholder-dates", group: Group::Time, kinds: &["placeholder-date"], needs_rows_together: false, applies: |f| (f.dates == 0).then_some(Unmet::NoSuchColumns), run: Some(|c| c.placeholder_dates.clone()), pass: Some(count::<counts::PlaceholderDates>) },
    Rule {
        id: "spikes",
        group: Group::Time,
        kinds: &["values:spike"],
        needs_rows_together: false,
        applies: |f| measures(f).or((!f.has_time).then_some(Unmet::NoTime)).or((!f.regular).then_some(Unmet::IrregularTimes)).or(f.spread.then_some(Unmet::SeriesSpread)), run: None, pass: None },
    Rule { id: "level-shifts", group: Group::Time, kinds: &["level-shift"], needs_rows_together: true, applies: |f| measures(f).or(in_time(f)), run: Some(run_level_shifts), pass: None },
    Rule { id: "carried-forward", group: Group::Time, kinds: &["carried-forward"], needs_rows_together: false, applies: |f| measures(f).or(regular_series(f)), run: Some(run_carried_forward), pass: Some(count::<counts::CarriedForward>) },
    Rule {
        id: "coverage",
        group: Group::Time,
        kinds: &["gaps", "thin-periods", "crowded-periods"],
        needs_rows_together: true,
        applies: |f| in_time(f).or((f.kind != Kind::Panel || !f.grouped_by_entity).then_some(Unmet::NotAPanel)).or((!f.regular).then_some(Unmet::IrregularTimes)),
        run: Some(run_coverage),
        pass: None,
    },
    Rule { id: "frequency", group: Group::Time, kinds: &["frequency-change", "mixed-frequencies"], needs_rows_together: false, applies: in_time, run: Some(run_frequency), pass: Some(count::<counts::Frequency>) },
    Rule {
        id: "time-order",
        group: Group::Time,
        kinds: &["out-of-order"],
        needs_rows_together: false,
        applies: |f| in_time(f).or((!matches!(f.kind, Kind::Panel | Kind::Series)).then_some(Unmet::NotAPanel)).or(f.spread.then_some(Unmet::SeriesSpread)),
        run: Some(run_time_order),
        pass: Some(count::<counts::TimeOrder>),
    },
    Rule { id: "pairs", group: Group::Between, kinds: &["values:pair"], needs_rows_together: true, applies: |f| (f.measures + usize::from(f.has_time) < 2).then_some(Unmet::NoSuchColumns), run: None, pass: None },
    Rule { id: "orders", group: Group::Between, kinds: &["order"], needs_rows_together: false, applies: |f| (f.measures + f.dates < 2).then_some(Unmet::NoSuchColumns), run: Some(|c| c.orders().0.clone()), pass: Some(count::<counts::Orders>) },
    Rule { id: "totals", group: Group::Between, kinds: &["total"], needs_rows_together: true, applies: |f| (f.measures < 3).then_some(Unmet::NoSuchColumns), run: Some(|c| checks::totals(&c.measures())), pass: None },
    Rule { id: "fixed-attributes", group: Group::Between, kinds: &["not-constant"], needs_rows_together: true, applies: |f| (!f.entity).then_some(Unmet::NoEntity), run: Some(run_fixed_attributes), pass: None },
    Rule { id: "rows", group: Group::Rows, kinds: &["rows"], needs_rows_together: true, applies: |f| (f.measures + usize::from(f.has_time) < 2).then_some(Unmet::NoSuchColumns), run: None, pass: None },
    Rule { id: "repeated-keys", group: Group::Rows, kinds: &["repeated-keys"], needs_rows_together: false, applies: |f| (!f.keyed).then_some(Unmet::NoEntity), run: None, pass: None },
    Rule { id: "copied-rows", group: Group::Rows, kinds: &["repeated-rows"], needs_rows_together: false, applies: |f| (!f.whole_rows).then_some(Unmet::NotEveryColumnRead), run: None, pass: None },
];

/// What became of a rule on a file.
#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Ran {
    pub id: &'static str,
    pub group: Group,
    pub kinds: &'static [&'static str],
    /// "ran", "off" (turned off), or "skipped" (does not apply: see `unmet`).
    pub state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unmet: Option<Unmet>,
    /// Told from the rows read, where one pass over every row cannot tell it.
    pub from_rows_read: bool,
}

/// The rules in force for a check of a file: those turned off, and those that apply.
pub struct Active {
    states: Vec<(&'static Rule, Option<Unmet>, bool)>,
}

impl Active {
    pub fn of(plan: &Plan, s: &Settings) -> Active {
        let facts = Facts::of(plan, s);
        Active { states: RULES.iter().map(|r| (r, (r.applies)(&facts), s.off.iter().any(|x| x == r.id))).collect() }
    }

    /// The rules as one pass over every row of a large file had them. Rules that need rows together
    /// are told from the rows read first, and judged by those; the rest are judged by what the pass
    /// had: every row in the file's order, each series' rows together or (`spread`) not.
    pub fn of_pass(plan: &Plan, s: &Settings, spread: bool) -> Active {
        let read = Facts::of(plan, s);
        let pass = Facts { in_order: true, spread, ..Facts::of(plan, s) };
        Active { states: RULES.iter().map(|r| (r, (r.applies)(if r.needs_rows_together { &read } else { &pass }), s.off.iter().any(|x| x == r.id))).collect() }
    }

    /// Whether a rule runs: not turned off, and applying to the file.
    pub fn on(&self, id: &str) -> bool {
        self.states.iter().any(|(r, unmet, off)| r.id == id && unmet.is_none() && !off)
    }

    /// The part in one pass over every row of each rule that takes part in it, in the rules' order.
    pub(crate) fn counting(&self) -> impl Iterator<Item = fn() -> Box<dyn Count>> + '_ {
        // Values at a bound are told as that and not as far off too: counted for that, where
        // their own rule is off.
        let far = self.on("far");
        self.states.iter().filter(move |(r, unmet, off)| (unmet.is_none() && !off) || (r.id == "bounds" && far)).filter_map(|(r, _, _)| r.pass)
    }

    /// The rules that run, in order.
    pub fn running(&self) -> impl Iterator<Item = &'static Rule> + '_ {
        self.states.iter().filter(|(_, unmet, off)| unmet.is_none() && !off).map(|(r, _, _)| *r)
    }

    /// Whether a rule is not turned off, whether or not it applies: what it would tell is told.
    pub fn enabled(&self, id: &str) -> bool {
        self.states.iter().any(|(r, _, off)| r.id == id && !off)
    }

    /// Whether an issue's own rule was turned off. An issue is never left out because its rule
    /// "does not apply": that is judged before the work, and what was found is told.
    pub fn tells(&self, i: &Issue) -> bool {
        let key = match i.reason() {
            Some(r) if i.kind == "values" => format!("values:{r}"),
            _ => i.kind.to_string(),
        };
        !self.states.iter().any(|(r, _, off)| *off && r.kinds.contains(&key.as_str()))
    }

    /// Whether findings of values for this reason are told (`far`, `shift`, `sign`, `spike`, `pair`).
    pub fn tells_reason(&self, reason: &str) -> bool {
        let key = format!("values:{reason}");
        !self.states.iter().any(|(r, _, off)| *off && r.kinds.contains(&key.as_str()))
    }

    /// What became of each rule, given what was told; `whole` when every row of a large file was
    /// read in one pass. A rule that told something ran, whatever was thought of the file beforehand.
    pub fn report(&self, issues: &[Issue], whole: bool) -> Vec<Ran> {
        let key = |i: &Issue| match i.reason() {
            Some(r) if i.kind == "values" => format!("values:{r}"),
            _ => i.kind.to_string(),
        };
        let told: std::collections::HashSet<String> = issues.iter().map(key).collect();
        self.states
            .iter()
            .map(|(r, unmet, off)| {
                let found = r.kinds.iter().any(|k| told.contains(*k));
                let unmet = if *off || found { None } else { *unmet };
                Ran {
                    id: r.id,
                    group: r.group,
                    kinds: r.kinds,
                    state: if *off { "off" } else if unmet.is_some() { "skipped" } else { "ran" },
                    unmet,
                    from_rows_read: whole && r.needs_rows_together,
                }
            })
            .collect()
    }
}
