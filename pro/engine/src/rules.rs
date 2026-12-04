//! The checks as rules, as a linter has them: each with a name, the kinds of
//! issue it tells, and what a file must have for it to apply (a time column,
//! an entity, rows in order). A rule can be turned off; one that does not
//! apply to a file is not run, and says why.
//!
//! Rules do not depend on one another: turning one off removes its issues and
//! no others. Where two share work (values far off, in other units and of the
//! wrong sign come from one scoring of each column), the work is done once if
//! either is on. Where one tells what another would have told differently (a
//! spelling written two ways is not also an attribute that changes), the
//! telling is settled before any rule's issues are left out.

use serde::Serialize;

use crate::checks::Issue;
use crate::examine::Settings;
use crate::plan::{Frequency, Kind, Plan, Role};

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
}

pub struct Rule {
    pub id: &'static str,
    pub group: Group,
    /// The kinds of issue it tells: an issue's kind, or `values:` and a reason.
    pub kinds: &'static [&'static str],
    /// Whether it needs rows together and in order, which one pass over a large file cannot give.
    pub needs_rows_together: bool,
    applies: fn(&Facts) -> Option<Unmet>,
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

fn regular_series(f: &Facts) -> Option<Unmet> {
    in_time(f).or((!f.regular).then_some(Unmet::IrregularTimes))
}

/// Every rule, in the order the window lists them.
pub static RULES: &[Rule] = &[
    Rule { id: "missing-codes", group: Group::Values, kinds: &["missing-code"], needs_rows_together: false, applies: |f| (f.measures + f.codes == 0).then_some(Unmet::NoSuchColumns) },
    Rule { id: "far", group: Group::Values, kinds: &["values:far"], needs_rows_together: false, applies: |f| (f.measures == 0 && !f.has_time).then_some(Unmet::NoSuchColumns) },
    Rule { id: "units", group: Group::Values, kinds: &["values:shift"], needs_rows_together: false, applies: measures },
    Rule { id: "sign", group: Group::Values, kinds: &["values:sign"], needs_rows_together: false, applies: measures },
    Rule { id: "bounds", group: Group::Values, kinds: &["at-bound"], needs_rows_together: false, applies: measures },
    Rule { id: "scales", group: Group::Values, kinds: &["off-scale"], needs_rows_together: false, applies: |f| (f.codes == 0).then_some(Unmet::NoSuchColumns) },
    Rule { id: "columns", group: Group::Values, kinds: &["identical", "constant", "mostly-missing", "missing-stretch"], needs_rows_together: false, applies: |_| None },
    Rule { id: "spelling", group: Group::Text, kinds: &["text-variants", "misspelt", "numbers-as-text"], needs_rows_together: false, applies: |f| (f.texts == 0).then_some(Unmet::NoSuchColumns) },
    Rule { id: "padded-codes", group: Group::Text, kinds: &["zeros-lost"], needs_rows_together: false, applies: |f| (f.texts + f.ids_as_text == 0).then_some(Unmet::NoSuchColumns) },
    Rule { id: "placeholder-dates", group: Group::Time, kinds: &["placeholder-date"], needs_rows_together: false, applies: |f| (f.dates == 0).then_some(Unmet::NoSuchColumns) },
    Rule { id: "spikes", group: Group::Time, kinds: &["values:spike"], needs_rows_together: false, applies: |f| measures(f).or((!f.has_time).then_some(Unmet::NoTime)).or((!f.regular).then_some(Unmet::IrregularTimes)) },
    Rule { id: "level-shifts", group: Group::Time, kinds: &["level-shift"], needs_rows_together: true, applies: |f| measures(f).or(in_time(f)) },
    Rule { id: "carried-forward", group: Group::Time, kinds: &["carried-forward"], needs_rows_together: false, applies: |f| measures(f).or(regular_series(f)) },
    Rule {
        id: "coverage",
        group: Group::Time,
        kinds: &["gaps", "thin-periods", "crowded-periods"],
        needs_rows_together: true,
        applies: |f| in_time(f).or((f.kind != Kind::Panel || !f.grouped_by_entity).then_some(Unmet::NotAPanel)).or((!f.regular).then_some(Unmet::IrregularTimes)),
    },
    Rule { id: "frequency", group: Group::Time, kinds: &["frequency-change", "mixed-frequencies"], needs_rows_together: false, applies: in_time },
    Rule {
        id: "time-order",
        group: Group::Time,
        kinds: &["out-of-order"],
        needs_rows_together: false,
        applies: |f| in_time(f).or((!matches!(f.kind, Kind::Panel | Kind::Series)).then_some(Unmet::NotAPanel)),
    },
    Rule { id: "pairs", group: Group::Between, kinds: &["values:pair"], needs_rows_together: true, applies: |f| (f.measures < 2).then_some(Unmet::NoSuchColumns) },
    Rule { id: "orders", group: Group::Between, kinds: &["order"], needs_rows_together: false, applies: |f| (f.measures + f.dates < 2).then_some(Unmet::NoSuchColumns) },
    Rule { id: "totals", group: Group::Between, kinds: &["total"], needs_rows_together: true, applies: |f| (f.measures < 3).then_some(Unmet::NoSuchColumns) },
    Rule { id: "fixed-attributes", group: Group::Between, kinds: &["not-constant"], needs_rows_together: true, applies: |f| (!f.entity).then_some(Unmet::NoEntity) },
    Rule { id: "rows", group: Group::Rows, kinds: &["rows"], needs_rows_together: true, applies: |f| (f.measures < 2).then_some(Unmet::NoSuchColumns) },
    Rule { id: "repeated-keys", group: Group::Rows, kinds: &["repeated-keys"], needs_rows_together: false, applies: |f| (!f.keyed).then_some(Unmet::NoEntity) },
    Rule { id: "copied-rows", group: Group::Rows, kinds: &["repeated-rows"], needs_rows_together: false, applies: |f| (!f.whole_rows).then_some(Unmet::NotEveryColumnRead) },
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

    /// Every rule on, whatever the file: for telling issues where nothing is to be left out.
    pub fn all() -> Active {
        Active { states: RULES.iter().map(|r| (r, None, false)).collect() }
    }

    /// Whether a rule is to do its work: unless turned off. One that does not apply finds nothing
    /// of itself, as its check asks the same of the file before it looks.
    pub fn enabled(&self, id: &str) -> bool {
        self.states.iter().any(|(r, _, off)| r.id == id && !off)
    }

    /// Whether any of these rules is to do its work: for work that several share.
    pub fn any(&self, ids: &[&str]) -> bool {
        ids.iter().any(|id| self.enabled(id))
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
