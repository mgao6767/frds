//! What rules share of a file being checked. Each piece is worked out once,
//! the first time a rule asks for it, so rules stay independent of one another
//! without any paying for what another has already done: the columns as
//! checked (codes for missing set aside), each row's entity, the time column
//! and its span, text and bounds as other rules need them.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::analyse::KeyColumn;
use crate::checks::{at_bound, missing_codes, placeholder_dates, text_checks, Issue, Pair};
use crate::examine::{key_of, Settings};
use crate::plan::{as_codes, Column, Data, Frequency, Plan, Role};

/// What setting a column's codes for missing or placeholder dates aside gave: the issues of
/// each, and the column without them where it had any.
type SetAside = (Vec<Issue>, Vec<Issue>, Option<(String, Vec<f64>)>);

/// The time column as rules take it: its name, its type, and its values as checked.
pub type Time<'a> = (&'a str, &'a str, &'a [f64]);

pub struct Context<'a> {
    pub d: &'a Data,
    pub plan: &'a Plan,
    pub s: &'a Settings,
    role: HashMap<&'a str, Role>,
    by: HashMap<&'a str, &'a Column>,
    /// Columns with codes for missing or placeholder dates, those set to missing.
    masked: HashMap<String, Vec<f64>>,
    /// What setting them aside found: told by their own rules.
    pub codes_for_missing: Vec<Issue>,
    pub placeholder_dates: Vec<Issue>,
    entity: OnceLock<Option<Vec<f64>>>,
    own_entity: OnceLock<Option<Vec<f64>>>,
    measured: OnceLock<Vec<(String, Vec<f64>)>>,
    bounds: OnceLock<Vec<Issue>>,
    text: OnceLock<Vec<Issue>>,
    orders: OnceLock<(Vec<Issue>, Vec<Pair>, Vec<Pair>)>,
}

impl<'a> Context<'a> {
    /// Codes for missing and placeholder dates are set aside here, whatever rules are on: every
    /// other rule looks at the values without them. Each column on its own thread, in column order.
    pub fn new(d: &'a Data, plan: &'a Plan, s: &'a Settings) -> Context<'a> {
        let role: HashMap<&str, Role> = plan.roles.iter().map(|p| (p.name.as_str(), p.role)).collect();
        let by: HashMap<&str, &Column> = d.columns.iter().map(|c| (c.name.as_str(), c)).collect();
        let used = |name: &str| !s.exclude.iter().any(|x| x == name);
        let per: Vec<SetAside> = d
            .columns
            .par_iter()
            .filter_map(|c| {
                let v = c.numbers()?;
                if !used(&c.name) {
                    return None;
                }
                let r = role.get(c.name.as_str()).copied();
                let (mut codes, mut dates) = (Vec::new(), Vec::new());
                let mut m: HashSet<usize> = HashSet::new();
                if matches!(r, Some(Role::Measure | Role::Code)) {
                    (codes, m) = missing_codes(&c.name, v);
                } else if r == Some(Role::Time) {
                    let span = if Some(&c.name) == plan.shape.time.as_ref() { plan.shape.span } else { None };
                    (dates, m) = placeholder_dates(&c.name, &c.dtype, v, span);
                }
                let kept = (!m.is_empty()).then(|| (c.name.clone(), v.iter().enumerate().map(|(i, &x)| if m.contains(&i) { f64::NAN } else { x }).collect()));
                Some((codes, dates, kept))
            })
            .collect();
        let mut masked = HashMap::new();
        let (mut codes_for_missing, mut dates) = (Vec::new(), Vec::new());
        for (c, p, kept) in per {
            codes_for_missing.extend(c);
            dates.extend(p);
            if let Some((name, v)) = kept {
                masked.insert(name, v);
            }
        }
        Context {
            d,
            plan,
            s,
            role,
            by,
            masked,
            codes_for_missing,
            placeholder_dates: dates,
            entity: OnceLock::new(),
            own_entity: OnceLock::new(),
            measured: OnceLock::new(),
            bounds: OnceLock::new(),
            text: OnceLock::new(),
            orders: OnceLock::new(),
        }
    }

    /// Whether a column is checked: not left out by the person.
    pub fn used(&self, name: &str) -> bool {
        !self.s.exclude.iter().any(|x| x == name)
    }

    pub fn role(&self, name: &str) -> Option<Role> {
        self.role.get(name).copied()
    }

    pub fn column(&self, name: &str) -> Option<&'a Column> {
        self.by.get(name).copied()
    }

    /// The columns checked that hold one of these roles.
    pub fn columns(&self, roles: &'static [Role]) -> impl Iterator<Item = &'a Column> + '_ {
        self.d.columns.iter().filter(move |c| self.used(&c.name) && self.role(&c.name).is_some_and(|r| roles.contains(&r)))
    }

    /// A column's numbers as checked: with its codes for missing set aside, where it has any. Borrowed, not copied.
    pub fn values(&self, c: &'a Column) -> &[f64] {
        self.masked.get(&c.name).map(Vec::as_slice).unwrap_or_else(|| c.numbers().unwrap_or(&[]))
    }

    /// The column putting rows in order, if one was chosen and holds numbers.
    pub fn time(&self) -> Option<Time<'_>> {
        let c = self.s.options.time.as_deref().and_then(|t| self.column(t)).filter(|c| c.numbers().is_some())?;
        Some((c.name.as_str(), c.dtype.as_str(), self.values(c)))
    }

    /// The first and last time, where the time column is the file's own.
    pub fn span(&self) -> Option<(f64, f64)> {
        self.time().filter(|t| Some(t.0) == self.plan.shape.time.as_deref()).and(self.plan.shape.span)
    }

    /// The time column where rows are in the file's order: patterns over time need the rows in
    /// one run, not blocks read from across a file.
    pub fn series(&self) -> Option<Time<'_>> {
        if self.s.sampled { None } else { self.time() }
    }

    /// Whether time steps regularly, so rows in order form series.
    pub fn regular(&self) -> bool {
        self.plan.shape.frequency.is_some_and(|f| f != Frequency::Irregular)
    }

    /// Each row's group: one column's values, or one code for each combination of several.
    pub fn entity(&self) -> Option<&[f64]> {
        self.entity
            .get_or_init(|| {
                let within = &self.s.options.within;
                match within.len() {
                    0 => None,
                    1 => self.column(&within[0]).map(as_codes),
                    _ => {
                        let keys: Option<Vec<KeyColumn>> = within.iter().map(|w| self.column(w).map(|c| key_of(c, None))).collect();
                        keys.map(|k| crate::analyse::group_codes(&k.iter().collect::<Vec<_>>(), self.d.rows).0)
                    }
                }
            })
            .as_deref()
    }

    /// Each row's entity by the file's own entity column alone (a ticker, whatever its series under it).
    pub fn own_entity(&self) -> Option<&[f64]> {
        self.own_entity.get_or_init(|| self.plan.shape.entity.as_deref().and_then(|e| self.column(e)).map(as_codes)).as_deref()
    }

    /// The measures, each with its values as checked.
    pub fn measured(&self) -> &[(String, Vec<f64>)] {
        self.measured.get_or_init(|| self.columns(&[Role::Measure]).filter(|c| c.numbers().is_some()).map(|c| (c.name.clone(), self.values(c).to_vec())).collect())
    }

    pub fn measures(&self) -> Vec<(&str, &[f64])> {
        self.measured().iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect()
    }

    /// Values held at a bound, in each measure: told by their rule, and kept from being told as far off.
    pub fn bounds(&self) -> &[Issue] {
        self.bounds.get_or_init(|| self.measured().par_iter().flat_map_iter(|(name, v)| at_bound(name, v)).collect())
    }

    /// What the text columns' values show: spellings, numbers kept as text, codes that lost their
    /// zeros. Told by two rules, and kept from being told as attributes that change.
    pub fn text(&self) -> &[Issue] {
        self.text.get_or_init(|| self.columns(&[Role::Category, Role::Text]).filter_map(|c| c.texts().map(|t| text_checks(&c.name, t))).flatten().collect())
    }

    /// Orders kept between columns in nearly every row: the rows breaking one, the orders kept
    /// in every row, and every order found (to count over every row of a large file).
    pub fn orders(&self) -> &(Vec<Issue>, Vec<Pair>, Vec<Pair>) {
        self.orders.get_or_init(|| {
            let cols: Vec<(&str, &str, &[f64])> =
                self.columns(&[Role::Measure, Role::Time]).filter(|c| c.numbers().is_some()).map(|c| (c.name.as_str(), c.dtype.as_str(), self.values(c))).collect();
            crate::checks::find_orders(&cols)
        })
    }
}
