//! Match without being told how: from the two tables and any helper tables,
//! find which columns correspond and what each helper is, then match.
//!
//! Everything is found by counting, the same way for any data:
//!
//! - **What a column is**: names, years, sizes, shares, codes, identifiers
//!   or categories, read from its values.
//! - **Which columns correspond** between two tables: among names that are
//!   the same on both sides and held by one record on each (anchors), a
//!   column of A that agrees with a column of B far more often than among
//!   pairs drawn at random.
//! - **Which identifiers join**: two columns of identifiers whose values
//!   overlap far beyond chance (for whole numbers, beyond what the density
//!   of the numbers would give), or overlap and share a word in their names.
//! - **What a helper is**, from how it joins:
//!   - a chain of joins from A to B gives pairs (`helpers::Links`);
//!   - a table of names that joins one table gives that table other names,
//!     dated by the helper's own dates;
//!   - two columns of one table that join the same identifier are a family
//!     tree (child and parent, with the share held and dates if there are);
//!   - a family tree gives each firm its parents' and subsidiaries' names, as
//!     group names;
//!   - a table of names with a family tree and a chain of joins to B, which
//!     A does not join, is a route (`helpers::Route`).
//!
//! Each rule can be turned off in `Rules`. Whatever is found is reported.

use crate::helpers::{each_year, held, pairs_of, Span};
use crate::{fields, name, route, run_with, Alias, Compare, Field, Links, Outcome, Recipe, Route, Side, Values};
use crate::knowledge::columns::Meaning;
use crate::knowledge::tuning::TUNING as T;
use std::collections::{HashMap, HashSet};

/// A table as given: columns of values, nothing said about them.
#[derive(Debug, Clone, Default)]
pub struct Table {
    pub label: String,
    pub columns: Vec<(String, Values)>,
}

impl Table {
    pub fn rows(&self) -> usize {
        self.columns.first().map_or(0, |c| c.1.len())
    }
}

/// What each column of a table means, where the base pack knows (a CUSIP, a
/// ticker): used to decide which helper packs apply.
pub fn meanings(t: &Table) -> Vec<&'static str> {
    t.columns.iter().filter_map(|(n, v)| profile(n, v).meaning.map(|m| m.id)).collect()
}

/// A table's first column of names, if it has one.
pub fn name_column(t: &Table) -> Option<usize> {
    t.columns.iter().position(|(n, v)| profile(n, v).kind == Kind::Name)
}

/// A table's first column of years or dates, if it has one.
pub fn years_column(t: &Table) -> Option<usize> {
    t.columns.iter().position(|(n, v)| profile(n, v).kind == Kind::Years)
}

/// What each column means, where the base pack knows.
pub fn column_meanings(t: &Table) -> Vec<Option<String>> {
    t.columns.iter().map(|(n, v)| profile(n, v).meaning.map(|m| m.id.to_string())).collect()
}

/// The names in a table's first column of names (none if it has none).
pub fn names(t: &Table) -> Vec<String> {
    t.columns.iter().find(|(n, v)| profile(n, v).kind == Kind::Name).map(|(_, v)| (0..v.len()).filter_map(|i| v.text(i)).collect()).unwrap_or_default()
}

/// What a column holds, read from its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Name,
    Years,
    Number,
    Share,
    Code,
    Id,
    Category,
    Empty,
}

struct Col {
    name: String,
    kind: Kind,
    /// Values as identifiers: letters and digits, upper case, no leading zeros.
    key: Vec<Option<String>>,
    distinct: HashSet<String>,
    ints: Option<(i64, i64)>,
    filled: usize,
    mean_len: f64,
    /// What the column means, if the base pack knows (a CUSIP, a ticker).
    meaning: Option<&'static Meaning>,
}

/// An identifier as compared across tables.
fn key(s: &str) -> Option<String> {
    let s = s.trim();
    if let Ok(x) = s.parse::<f64>() {
        if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e15 && !s.contains('e') && !s.contains('E') {
            let i = x as i64;
            return (i != 0).then(|| i.to_string());
        }
    }
    let k: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_uppercase();
    if k.is_empty() {
        return None;
    }
    if k.bytes().all(|b| b.is_ascii_digit()) {
        let t = k.trim_start_matches('0');
        return (!t.is_empty()).then(|| t.to_string());
    }
    Some(k)
}

/// A date or a year by its shape: "1995", "19950331", "1995-03-31",
/// "1995/2003" (a year far off, such as 9999 for "still open", is a date too).
fn datey(s: &str) -> bool {
    let s = s.trim();
    let year = |t: &str| t.len() >= 4 && t[..4].parse::<u32>().is_ok_and(|y| (1000..=9999).contains(&y));
    if s.bytes().all(|b| b.is_ascii_digit()) {
        return (s.len() == 4 || s.len() == 8) && year(s) && fields::span(s).is_some();
    }
    s.len() >= 4 && s.chars().all(|c| c.is_ascii_digit() || "-/ :T.".contains(c)) && s.split(|c: char| !c.is_ascii_digit()).filter(|t| t.len() == 4).all(year) && s.split(|c: char| !c.is_ascii_digit()).any(|t| t.len() == 4 && year(t))
}

fn profile(name: &str, v: &Values) -> Col {
    let mut col = profile_values(name, v);
    // A small table (a few confirmed links) says too little by its values:
    // a column of known meaning is an identifier, and one headed as names
    // whose values have letters is names.
    if col.meaning.is_some() && matches!(col.kind, Kind::Category | Kind::Code | Kind::Share | Kind::Number) {
        col.kind = Kind::Id;
    } else if col.kind == Kind::Category && crate::knowledge::get().name_headers.contains(&name.trim().to_lowercase().as_str()) {
        let filled: Vec<String> = (0..v.len()).filter_map(|i| v.text(i)).collect();
        if !filled.is_empty() && filled.iter().filter(|s| s.chars().any(char::is_alphabetic)).count() * 10 >= filled.len() * 9 {
            col.kind = Kind::Name;
        }
    }
    col
}

fn profile_values(name: &str, v: &Values) -> Col {
    let n = v.len();
    let text: Vec<Option<String>> = (0..n).map(|i| v.text(i)).collect();
    let filled: Vec<&str> = text.iter().flatten().map(String::as_str).collect();
    let key_v: Vec<Option<String>> = text.iter().map(|t| t.as_deref().and_then(key)).collect();
    let distinct: HashSet<String> = key_v.iter().flatten().cloned().collect();
    let mut col = Col { name: name.to_string(), kind: Kind::Empty, key: key_v, distinct, ints: None, filled: filled.len(), mean_len: 0.0, meaning: None };
    if filled.is_empty() {
        return col;
    }
    let step = (filled.len() / 20_000).max(1);
    let sample: Vec<&str> = filled.iter().step_by(step).copied().collect();
    let m = sample.len() as f64;
    let share = |f: &dyn Fn(&str) -> bool| sample.iter().filter(|s| f(s)).count() as f64 / m;
    col.mean_len = sample.iter().map(|s| s.chars().count()).sum::<usize>() as f64 / m;
    col.meaning = crate::knowledge::columns::meaning(name, &sample);
    let uniq = col.distinct.len() as f64 / col.filled as f64;
    let nd = col.distinct.len();
    // Many distinct values, or a smaller table where they are nearly all different.
    let idlike = (nd >= 500 && uniq >= 0.05) || (nd >= 50 && uniq >= 0.5);
    // Dates by shape whose years are years a record could be about (codes
    // such as an industry's "3990" have the shape too). 9999 and the like
    // stand for "still open" and say nothing either way.
    let plausible = |s: &str| {
        let ys: Vec<u32> = s.split(|c: char| !c.is_ascii_digit()).filter(|t| t.len() >= 4).filter_map(|t| t[..4].parse().ok()).filter(|&y| y < 9000).collect();
        ys.is_empty() || ys.iter().all(|y| (1800..=2100).contains(y))
    };
    if share(&|s| datey(s)) >= 0.9 && share(&|s| datey(s) && plausible(s)) >= 0.9 {
        col.kind = Kind::Years;
        return col;
    }
    let nums: Vec<f64> = sample.iter().filter_map(|s| s.trim().replace(',', "").parse::<f64>().ok()).filter(|x| x.is_finite()).collect();
    if nums.len() as f64 >= 0.95 * m {
        let (lo, hi) = nums.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
        if nums.iter().all(|x| x.fract() == 0.0) {
            col.ints = Some((lo as i64, hi as i64));
            // A code's values come in one or two lengths ("2834", "0100"),
            // as written ("2834.0" is 2834), but for a few ("0" for unknown).
            let mut lens: HashMap<usize, usize> = HashMap::new();
            for s in &sample {
                let t = s.trim();
                let t = t.split_once('.').map_or(t, |(i, f)| if f.bytes().all(|b| b == b'0') { i } else { t });
                *lens.entry(t.len()).or_default() += 1;
            }
            let mut by: Vec<(usize, usize)> = lens.into_iter().collect();
            by.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
            let main: Vec<(usize, usize)> = by.into_iter().filter(|&(_, c)| c as f64 >= 0.05 * m).collect();
            let covered = main.len() <= 2 && main.iter().map(|&(_, c)| c).sum::<usize>() as f64 >= 0.95 * m;
            let main: Vec<usize> = main.into_iter().map(|(l, _)| l).collect();
            col.kind = if lo >= 0.0 && hi <= 100.0 {
                Kind::Share
            } else if hi < 10_000.0 && lo >= 0.0 && covered && main.iter().all(|l| (2..=6).contains(l)) {
                Kind::Code
            } else if idlike {
                Kind::Id
            } else {
                Kind::Category
            };
        } else {
            col.kind = if lo >= 0.0 && hi <= 1.0 { Kind::Share } else { Kind::Number };
        }
        return col;
    }
    let letters = share(&|s| s.chars().any(|c| c.is_alphabetic()));
    let words = sample.iter().map(|s| s.split_whitespace().count()).sum::<usize>() as f64 / m;
    let nospace = share(&|s| !s.trim().contains(' '));
    col.kind = if letters >= 0.9 && words >= 1.7 && col.mean_len >= 6.0 && uniq >= 0.3 && nd >= 50 {
        Kind::Name
    } else if nospace >= 0.95 && idlike && col.mean_len <= 20.0 {
        Kind::Id
    } else {
        Kind::Category
    };
    col
}

/// A table read: its columns' kinds, its main name, and each row's years.
struct Read<'t> {
    t: &'t Table,
    cols: Vec<Col>,
    name: Option<usize>,
    span: Vec<Span>,
    span_cols: Vec<usize>,
    /// Every pair of dates that reads as a start and an end, tightest first,
    /// as periods: which of them matters is for the anchors to say.
    periods: Vec<(String, Vec<Span>)>,
}

fn read(t: &Table) -> Read<'_> {
    let cols: Vec<Col> = t.columns.iter().map(|(n, v)| profile(n, v)).collect();
    // The column of names: the one with the most distinct values; among
    // near ties (a name and a description), one headed as names, then the
    // shorter.
    let most = cols.iter().filter(|c| c.kind == Kind::Name).map(|c| c.distinct.len()).max().unwrap_or(0);
    let headed = |c: &Col| crate::knowledge::get().name_headers.contains(&c.name.trim().to_lowercase().as_str());
    let name = cols
        .iter()
        .enumerate()
        .filter(|(_, c)| c.kind == Kind::Name && c.distinct.len() as f64 >= 0.98 * most as f64)
        .min_by(|(_, x), (_, y)| headed(y).cmp(&headed(x)).then(x.mean_len.total_cmp(&y.mean_len)))
        .map(|(k, _)| k);
    let rows = t.rows();
    let mut years: Vec<usize> = cols.iter().enumerate().filter(|(_, c)| c.kind == Kind::Years).map(|(k, _)| k).collect();
    // The present dates only records with no years of their own.
    if years.iter().any(|&k| cols[k].name != NOW) {
        years.retain(|&k| cols[k].name != NOW);
    }
    let parse = |k: usize| -> Vec<Span> { (0..rows).map(|i| t.columns[k].1.text(i).as_deref().and_then(fields::span)).collect() };
    let mut span = vec![None; rows];
    let mut span_cols = Vec::new();
    let mut periods = Vec::new();
    // A column of periods ("1995/2003"), else the tightest pair of dates
    // that run in order, else one date.
    let period = years.iter().copied().find(|&k| (0..rows).filter_map(|i| t.columns[k].1.text(i)).take(200).any(|s| s.contains('/') && fields::span(&s).is_some_and(|(a, b)| b > a)));
    if let Some(k) = period {
        span = parse(k);
        span_cols.push(k);
    } else if years.len() >= 2 {
        let parsed: Vec<Vec<Span>> = years.iter().map(|&k| parse(k)).collect();
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for x in 0..years.len() {
            for y in 0..years.len() {
                if x == y {
                    continue;
                }
                // A start and its end: in order nearly always, and mostly apart
                // (an end and a later end are often the same day).
                let both: Vec<(f64, f64)> = (0..rows).filter_map(|i| Some((parsed[x][i]?.0, parsed[y][i]?.1))).collect();
                let n = both.len() as f64;
                if both.len() < 10 || (both.iter().filter(|(a, b)| a <= b).count() as f64) < 0.98 * n || (both.iter().filter(|(a, b)| a < b).count() as f64) < 0.5 * n {
                    continue;
                }
                let mut gaps: Vec<f64> = both.iter().map(|(a, b)| b - a).collect();
                gaps.sort_by(f64::total_cmp);
                let g = gaps[gaps.len() / 2];
                pairs.push((g, x, y));
            }
        }
        pairs.sort_by(|p, q| p.0.total_cmp(&q.0));
        for (k, &(_, x, y)) in pairs.iter().take(6).enumerate() {
            let sp: Vec<Span> = (0..rows)
                .map(|i| match (parsed[x][i], parsed[y][i]) {
                    (None, None) => None,
                    (s, e) => Some((s.map_or(f64::NEG_INFINITY, |s| s.0), e.map_or(f64::INFINITY, |e| e.1))),
                })
                .collect();
            if k == 0 {
                span = sp.clone();
                span_cols = vec![years[x], years[y]];
            }
            periods.push((format!("{} to {}", cols[years[x]].name, cols[years[y]].name), sp));
        }
    } else if let Some(&k) = years.first() {
        span = parse(k);
        span_cols.push(k);
    }
    Read { t, cols, name, span, span_cols, periods }
}

/// A table with its rows' years as a column of its own ("1995/2003") when
/// they come from two dates, so they can be compared like any period.
fn with_years(t: &Table) -> Table {
    let r = read(t);
    let mut out = t.clone();
    for (label, sp) in r.periods {
        out.columns.push((label, Values::Text(sp.iter().map(|s| period_text(*s)).collect())));
    }
    out
}

fn tokens(name: &str) -> Vec<String> {
    let l = name.to_lowercase();
    let mut v: Vec<String> = l.split(|c: char| !c.is_ascii_alphabetic()).filter(|w| w.len() >= 4).map(String::from).collect();
    v.push(l.chars().filter(|c| c.is_ascii_alphanumeric()).collect());
    v
}

fn names_share(a: &str, b: &str) -> bool {
    let (la, lb) = (a.to_lowercase(), b.to_lowercase());
    tokens(a).iter().any(|t| t.len() >= 4 && lb.contains(t.as_str())) || tokens(b).iter().any(|t| t.len() >= 4 && la.contains(t.as_str()))
}

/// Whether the values of column `x` are found among those of `y` beyond chance.
fn joins(x: &Col, y: &Col) -> bool {
    let inter = x.distinct.iter().filter(|v| y.distinct.contains(*v)).count();
    // Two identifiers of one strict meaning (PERMNOs on both sides) join on
    // a few values: a small table of confirmed links has only a few.
    let one_key = matches!((x.meaning, y.meaning), (Some(p), Some(q)) if p.id == q.id && p.id != "ticker");
    if one_key && inter >= 1 && inter as f64 >= T.key_join_share * x.distinct.len().min(y.distinct.len()) as f64 {
        return true;
    }
    if inter < 20 {
        return false;
    }
    let c = inter as f64 / x.distinct.len() as f64;
    match (x.ints, y.ints) {
        (Some((xlo, xhi)), Some(_)) => {
            // Whole numbers used as codes crowd the same ranges, so two
            // unrelated ones overlap a lot by chance. Joined: the names agree,
            // or x is all but wholly found in y where y leaves gaps.
            let local = y.distinct.iter().filter(|v| v.parse::<i64>().is_ok_and(|v| (xlo..=xhi).contains(&v))).count() as f64 / (xhi - xlo + 1).max(1) as f64;
            (c >= 0.2 && names_share(&x.name, &y.name)) || (c >= 0.98 && local <= 0.8)
        }
        _ => c >= 0.3,
    }
}

type At = (usize, usize);
/// The rows holding each value of a column.
type Index = std::rc::Rc<HashMap<String, Vec<usize>>>;
/// A chain of joins: the column it starts from, its steps, the column it ends at.
type Chain = (usize, Vec<At2>, usize);

/// Words of a name, for agreement between names.
fn word_set(s: &str) -> HashSet<String> {
    name::read(s).words.into_iter().collect()
}

fn alike(a: &HashSet<String>, b: &HashSet<String>) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let i = a.intersection(b).count() as f64;
    i / (a.len() + b.len()) as f64 * 2.0 >= 0.5
}

struct Graph<'t> {
    tables: Vec<Read<'t>>,
    /// For each column, the columns of other tables (or its own) it joins.
    edges: HashMap<At, Vec<At>>,
    index: std::cell::RefCell<HashMap<At, Index>>,
}

impl<'t> Graph<'t> {
    fn index(&self, at: At) -> Index {
        if let Some(ix) = self.index.borrow().get(&at) {
            return ix.clone();
        }
        let mut ix: HashMap<String, Vec<usize>> = HashMap::new();
        for (r, k) in self.tables[at.0].cols[at.1].key.iter().enumerate() {
            if let Some(k) = k {
                ix.entry(k.clone()).or_default().push(r);
            }
        }
        let ix = std::rc::Rc::new(ix);
        self.index.borrow_mut().insert(at, ix.clone());
        ix
    }

    /// Chains of joins from a column of table `from` to a column of table
    /// `to`, through at most `hops` other tables, none of them in `avoid`.
    /// Each step is (table, column in, column out).
    fn chains(&self, from: usize, to: usize, hops: usize, avoid: &[usize]) -> Vec<Chain> {
        let mut out = Vec::new();
        for c in 0..self.tables[from].cols.len() {
            let mut path = Vec::new();
            let mut used = vec![from, to];
            used.extend_from_slice(avoid);
            self.walk((from, c), to, hops, &mut used, &mut path, c, &mut out);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(&self, at: At, to: usize, hops: usize, used: &mut Vec<usize>, path: &mut Vec<At2>, start: usize, out: &mut Vec<Chain>) {
        for &(t, c) in self.edges.get(&at).into_iter().flatten() {
            if t == to && !path.is_empty() {
                out.push((start, path.clone(), c));
            } else if t != to && !used.contains(&t) && path.len() < hops {
                for e in 0..self.tables[t].cols.len() {
                    if e != c && self.tables[t].cols[e].kind == Kind::Id {
                        used.push(t);
                        path.push((t, c, e));
                        self.walk((t, e), to, hops, used, path, start, out);
                        path.pop();
                        used.pop();
                    }
                }
            }
        }
    }

    /// Where a chain leads from a value: rows of the last table, with the
    /// years each step held.
    fn follow(&self, value: &str, chain: &[At2], end: At) -> Vec<(usize, Span)> {
        let mut front: Vec<(String, Span)> = vec![(value.to_string(), Some((f64::NEG_INFINITY, f64::INFINITY)))];
        for &(t, cin, cout) in chain {
            let ix = self.index((t, cin));
            let mut next: Vec<(String, Span)> = Vec::new();
            for (v, s) in &front {
                for &r in ix.get(v).into_iter().flatten() {
                    if let Some(k) = &self.tables[t].cols[cout].key[r] {
                        if let Some(s2) = meet(*s, self.tables[t].span[r]) {
                            next.push((k.clone(), Some(s2)));
                        }
                    }
                }
            }
            next.sort_by(|a, b| a.0.cmp(&b.0));
            next.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
            next.truncate(500);
            front = next;
        }
        let ix = self.index(end);
        let mut out = Vec::new();
        for (v, s) in front {
            for &r in ix.get(&v).into_iter().flatten() {
                if let Some(s2) = meet(s, self.tables[end.0].span[r]) {
                    out.push((r, Some(s2)));
                }
            }
        }
        out
    }
}

type At2 = (usize, usize, usize);
type PairSet = HashSet<(usize, usize)>;

/// Where two spans overlap; an unknown span holds always.
fn meet(a: Span, b: Span) -> Option<(f64, f64)> {
    let (a0, a1) = a.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    let (b0, b1) = b.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    let (lo, hi) = (a0.max(b0), a1.min(b1));
    (lo <= hi).then_some((lo, hi))
}

fn period_text(s: Span) -> Option<String> {
    let (lo, hi) = s?;
    if !lo.is_finite() && !hi.is_finite() {
        return None;
    }
    Some(format!("{}/{}", if lo.is_finite() { lo as i64 } else { 1800 }, if hi.is_finite() { hi as i64 } else { 2200 }))
}

/// Which columns of `a` correspond to which of `b`, and how to compare them,
/// found on the anchors. `skip` holds columns not to compare (names).
fn find_fields(a: &Read, b: &Read, report: &mut Vec<String>, label: &str) -> Vec<Field> {
    let (Some(na), Some(nb)) = (a.name, b.name) else { return Vec::new() };
    let joined = |r: &Read, k: usize| -> Vec<Option<String>> { (0..r.t.rows()).map(|i| r.t.columns[k].1.text(i).map(|s| name::read(&s).joined).filter(|s| !s.is_empty())).collect() };
    let (ja, jb) = (joined(a, na), joined(b, nb));
    let count = |v: &[Option<String>]| -> HashMap<String, (usize, usize)> {
        let mut m: HashMap<String, (usize, usize)> = HashMap::new();
        for (i, s) in v.iter().enumerate() {
            if let Some(s) = s {
                let e = m.entry(s.clone()).or_insert((0, i));
                e.0 += 1;
            }
        }
        m
    };
    let (ca, cb) = (count(&ja), count(&jb));
    let anchors: Vec<(usize, usize)> = ca.iter().filter(|(_, v)| v.0 == 1).filter_map(|(k, v)| cb.get(k).filter(|w| w.0 == 1).map(|w| (v.1, w.1))).collect();
    // Columns of one known meaning (a ticker on both sides) are tested on
    // fewer anchors than other pairs.
    let known = |x: usize, y: usize| matches!((a.cols[x].meaning, b.cols[y].meaning), (Some(p), Some(q)) if p.id == q.id);
    let few = anchors.len() < T.min_anchors;
    let any_known = (0..a.cols.len()).any(|x| (0..b.cols.len()).any(|y| known(x, y)));
    if few && !(any_known && anchors.len() >= T.min_anchors_known) {
        report.push(format!("{label}: {} names the same on both sides, too few to find which columns correspond", anchors.len()));
        // Text beside the name under one header on both sides (a
        // description) is compared on the header alone: a second comparison
        // is what lets EM tell links from the rest.
        let mut out = Vec::new();
        for (x, cx) in a.cols.iter().enumerate() {
            for (y, cy) in b.cols.iter().enumerate() {
                if cx.kind == Kind::Name && cy.kind == Kind::Name && Some(x) != a.name && Some(y) != b.name && cx.name.eq_ignore_ascii_case(&cy.name) {
                    report.push(format!("{label}: {} ~ {} as Text, by their header", cx.name, cy.name));
                    // Kept on its header alone, its m is held to a mild shape:
                    // EM let it outweigh the name.
                    out.push(Field { a: cx.name.clone(), b: cy.name.clone(), compare: Compare::Text, prior: Some(vec![0.4, 0.3, 0.2, 0.1]) });
                }
            }
        }
        return out;
    }
    if few {
        report.push(format!("{label}: {} names the same on both sides: only columns of one known meaning are tried", anchors.len()));
    }
    let random = crate::model::random_pairs(a.t.rows(), b.t.rows(), 20_000);
    let mut found: Vec<(f64, usize, usize, Compare, f64, f64)> = Vec::new();
    for (x, cx) in a.cols.iter().enumerate() {
        for (y, cy) in b.cols.iter().enumerate() {
            let ratio = Compare::Ratio { levels: vec![1.1, 2.0, 10.0], offset: None };
            let numeric = |c: &Col| c.kind == Kind::Number || (c.kind == Kind::Id && c.ints.is_some());
            let mut ways = match (cx.kind, cy.kind) {
                (Kind::Years, Kind::Years) => vec![Compare::Period { gap: 3.0 }],
                (Kind::Number, Kind::Number) => vec![ratio.clone()],
                (Kind::Code, Kind::Code) => vec![Compare::Code],
                (Kind::Id, Kind::Id) if cx.mean_len >= 6.0 && cy.mean_len >= 6.0 => vec![Compare::Identifier],
                (Kind::Id, Kind::Id) => vec![Compare::Exact],
                (Kind::Category, Kind::Category) | (Kind::Code, Kind::Category) | (Kind::Category, Kind::Code) => vec![Compare::Place],
                _ => Vec::new(),
            };
            // Whole numbers may be codes or sizes: both are tried, and the
            // anchors decide.
            if numeric(cx) && numeric(cy) && !ways.contains(&ratio) {
                ways.push(ratio.clone());
            }
            if known(x, y) {
                let c = if cx.meaning.unwrap().compare == "identifier" { Compare::Identifier } else { Compare::Exact };
                if few {
                    ways = vec![c];
                } else if !ways.contains(&c) {
                    ways.insert(0, c);
                }
            } else if few {
                ways.clear();
            }
            for compare in ways {
            let (pa, pb) = (fields::prepare(&compare, &a.t.columns[x].1), fields::prepare(&compare, &b.t.columns[y].1));
            // Sizes agree within twice once the units are put right.
            let offset = if let (fields::Prepared::Number(p), fields::Prepared::Number(q)) = (&pa, &pb) {
                let mut d: Vec<f64> = anchors.iter().filter_map(|&(i, j)| Some(p[i]? - q[j]?)).collect();
                d.sort_by(f64::total_cmp);
                d.get(d.len() / 2).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            let agree = |pairs: &mut dyn Iterator<Item = (usize, usize)>| -> (f64, usize) {
                let (mut n, mut yes) = (0usize, 0usize);
                for (i, j) in pairs {
                    if let Some(l) = fields::level(&compare, &pa, i, &pb, j, offset) {
                        n += 1;
                        let ok = match &compare {
                            Compare::Ratio { .. } => l <= 1,
                            Compare::Period { .. } => l <= 1,
                            Compare::Code => l <= 1,
                            Compare::Text => l <= 1,
                            _ => l == 0,
                        };
                        yes += ok as usize;
                    }
                }
                (if n == 0 { 0.0 } else { yes as f64 / n as f64 }, n)
            };
            let (p1, n1) = agree(&mut anchors.iter().copied());
            let (p0, _) = agree(&mut random.iter().copied());
            // Kept when agreement is likelier among anchors (odds twice those
            // among random pairs): the model then learns what it is worth.
            let odds = |p: f64| p.clamp(0.001, 0.999) / (1.0 - p.clamp(0.001, 0.999));
            let need = if few { T.min_anchors_known } else { 10.max(anchors.len() / 20) };
            if n1 >= need && p1 >= T.field_min_agree && odds(p1) >= T.field_odds * odds(p0) {
                found.push((p1 - p0, x, y, compare, p1, p0));
            } else if (n1 >= 10 && matches!(compare, Compare::Period { .. } | Compare::Ratio { .. })) || (few && known(x, y)) {
                report.push(format!("{label}: {} ~ {} as {:?} not used: agree on {:.0}% of {n1} anchors with both, {:.0}% of random pairs", a.cols[x].name, b.cols[y].name, compare, p1 * 100.0, p0 * 100.0));
            }
            }
        }
    }
    found.sort_by(|p, q| q.0.total_cmp(&p.0));
    let (mut ua, mut ub) = (HashSet::new(), HashSet::new());
    let mut out = Vec::new();
    for (_, x, y, compare, p1, p0) in found {
        if ua.insert(x) && ub.insert(y) {
            report.push(format!("{label}: {} ~ {} as {:?}: agree on {:.0}% of {} anchors, {:.0}% of random pairs", a.cols[x].name, b.cols[y].name, compare, p1 * 100.0, anchors.len(), p0 * 100.0));
            // A known pair's usual agreement seeds m.
            let prior = (known(x, y) && matches!(compare, Compare::Exact | Compare::Identifier)).then(|| a.cols[x].meaning.and_then(|m| m.agree)).flatten().map(|p| vec![p, 1.0 - p]);
            out.push(Field { a: a.cols[x].name.clone(), b: b.cols[y].name.clone(), compare, prior });
        } else {
            ub.remove(&y);
            if !out.iter().any(|f: &Field| f.a == a.cols[x].name) {
                ua.remove(&x);
            }
        }
    }
    // The present stands in only for records with no years of their own.
    let own_years = out.iter().any(|f| matches!(f.compare, Compare::Period { .. }) && !f.a.contains(NOW));
    if own_years {
        let before = out.len();
        out.retain(|f| !(matches!(f.compare, Compare::Period { .. }) && f.a.contains(NOW)));
        if out.len() < before {
            report.push(format!("{label}: {NOW} left out: the records have years of their own"));
        }
    }
    out
}

/// A family tree found in a table: (table, child column, parent column,
/// share column).
struct Tree {
    t: usize,
    child: usize,
    parent: usize,
    share: Option<usize>,
}

/// Matches `a` to `b` using whatever the helpers offer. `a` and `b` are the
/// two tables; their main name columns are found unless `names` gives them.
/// Returns the outcome, the two sides as built (with the names found), and a
/// report of what each helper was taken to be.
/// The column that holds, for records with no years of their own, the
/// present.
const NOW: &str = "as of now";

/// Sets A's and B's columns of names to those the user chose, whatever
/// their kind.
fn choose_names(tables: &mut [Read], names: &[String; 2]) -> Result<(), String> {
    for k in 0..2 {
        let c = tables[k].cols.iter().position(|c| c.name == names[k]).ok_or_else(|| format!("{} has no column {}", tables[k].t.label, names[k]))?;
        tables[k].name = Some(c);
    }
    Ok(())
}

/// A column as the engine reads it, for a person to see.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ColumnInfo {
    pub name: String,
    /// "name", "years", "number", "share", "code", "id", "category" or "empty".
    pub kind: &'static str,
    /// What it means, where the base pack knows ("gvkey", "cusip").
    pub meaning: Option<String>,
    /// A few of its values.
    pub examples: Vec<String>,
}

/// What a match would compare, worked out before it runs.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Plan {
    pub a: Vec<ColumnInfo>,
    pub b: Vec<ColumnInfo>,
    /// The columns of names, by position in `a` and `b`.
    pub names: [Option<usize>; 2],
    /// The other pairs of columns it would compare.
    pub fields: Vec<Field>,
    /// How it found them, in words.
    pub report: Vec<String>,
}

fn kind_word(k: Kind) -> &'static str {
    match k {
        Kind::Name => "name",
        Kind::Years => "years",
        Kind::Number => "number",
        Kind::Share => "share",
        Kind::Code => "code",
        Kind::Id => "id",
        Kind::Category => "category",
        Kind::Empty => "empty",
    }
}

/// What a match of `a` to `b` would compare: each column's kind, the columns
/// of names (the user's, if `names` gives them), and the pairs of columns
/// found to correspond.
pub fn plan(a: &Table, b: &Table, names: Option<&[String; 2]>) -> Result<Plan, String> {
    let mut tables = vec![read(a), read(b)];
    if let Some(n) = names {
        choose_names(&mut tables, n)?;
    }
    let info = |r: &Read| -> Vec<ColumnInfo> {
        r.cols
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let v = &r.t.columns[k].1;
                let mut examples: Vec<String> = Vec::new();
                for i in 0..r.t.rows() {
                    if let Some(s) = v.text(i) {
                        if !examples.contains(&s) {
                            examples.push(s);
                        }
                    }
                    if examples.len() == 3 {
                        break;
                    }
                }
                ColumnInfo { name: c.name.clone(), kind: kind_word(c.kind), meaning: c.meaning.map(|m| m.id.to_string()), examples }
            })
            .collect()
    };
    let mut report = Vec::new();
    let fields = find_fields(&tables[0], &tables[1], &mut report, "A ~ B");
    Ok(Plan { a: info(&tables[0]), b: info(&tables[1]), names: [tables[0].name, tables[1].name], fields, report })
}

/// How a table that may help joins a match: its column of names, if any,
/// and which of its IDs share values with a column of A (side 0) or B (1).
/// Only joins are told here; what the table is taken to be (other names, a
/// link, a family tree) is for the match to find.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Connects {
    pub rows: usize,
    pub names: Option<String>,
    pub joins: Vec<Join>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Join {
    /// The helper's column.
    pub column: String,
    pub side: usize,
    /// The column of A or B it joins.
    pub with: String,
}

pub fn connects(a: &Table, b: &Table, h: &Table) -> Connects {
    let (ra, rb, rh) = (read(a), read(b), read(h));
    let mut out = Vec::new();
    for c in rh.cols.iter().filter(|c| c.kind == Kind::Id) {
        for (side, r) in [&ra, &rb].into_iter().enumerate() {
            if let Some(w) = r.cols.iter().find(|w| w.kind == Kind::Id && (joins(c, w) || joins(w, c))) {
                out.push(Join { column: c.name.clone(), side, with: w.name.clone() });
            }
        }
    }
    Connects { rows: h.rows(), names: rh.name.map(|k| rh.cols[k].name.clone()), joins: out }
}

/// How a pair of columns a person chose is compared, from what they hold.
pub fn way(a: &Table, col_a: &str, b: &Table, col_b: &str) -> Result<Compare, String> {
    let col = |t: &Table, n: &str| t.columns.iter().find(|c| c.0 == n).map(|(n, v)| profile(n, v)).ok_or_else(|| format!("{} has no column {n}", t.label));
    let (x, y) = (col(a, col_a)?, col(b, col_b)?);
    if let (Some(p), Some(q)) = (x.meaning, y.meaning) {
        if p.id == q.id {
            return Ok(if p.compare == "identifier" { Compare::Identifier } else { Compare::Exact });
        }
    }
    Ok(match (x.kind, y.kind) {
        (Kind::Years, Kind::Years) => Compare::Period { gap: 3.0 },
        (Kind::Number | Kind::Share, Kind::Number | Kind::Share) => Compare::Ratio { levels: vec![1.1, 2.0, 10.0], offset: None },
        (Kind::Code, Kind::Code) => Compare::Code,
        (Kind::Id, Kind::Id) if x.mean_len >= 6.0 && y.mean_len >= 6.0 => Compare::Identifier,
        (Kind::Id, Kind::Id) => Compare::Exact,
        (Kind::Category | Kind::Code, Kind::Category | Kind::Code) => Compare::Place,
        (Kind::Name, _) | (_, Kind::Name) => Compare::Text,
        _ => Compare::Exact,
    })
}

pub fn auto(a: &Table, b: &Table, helpers: &[Table], recipe: &Recipe) -> Result<(Outcome, Side, Side, Vec<String>), String> {
    let rules = recipe.rules.clone();
    let mut report = Vec::new();
    // A record with no years of its own is taken as about the present: the
    // latest year B knows. Whether that tells firms apart (today's firm from
    // an old one of the same name) is for the anchors to say, as for any
    // column; real years, where A has them, compare better and come first.
    let mut a_now = a.clone();
    let latest = read(b).span.iter().flatten().map(|s| s.1).filter(|&y| y.is_finite() && y < 9000.0).fold(f64::NEG_INFINITY, f64::max);
    if latest.is_finite() {
        a_now.columns.push((NOW.to_string(), Values::Text(vec![Some(format!("{}", latest.floor() as i64)); a.rows()])));
    }
    let owned: Vec<Table> = [&a_now, b].into_iter().chain(helpers.iter()).map(with_years).collect();
    let mut tables: Vec<Read> = owned.iter().map(read).collect();
    if let Some(names) = &recipe.names {
        choose_names(&mut tables, names)?;
    }
    for (k, r) in tables.iter().enumerate() {
        let kinds: Vec<String> = r.cols.iter().map(|c| format!("{} {:?}{}", c.name, c.kind, c.meaning.map_or(String::new(), |m| format!(" ({})", m.id)))).collect();
        report.push(format!("{} ({} rows): {}{}", r.t.label, r.t.rows(), kinds.join(", "), if r.span_cols.is_empty() { String::new() } else { format!("; dated by {}", r.span_cols.iter().map(|&c| r.cols[c].name.as_str()).collect::<Vec<_>>().join(" to ")) }));
        if k < 2 && r.name.is_none() {
            return Err(format!("{} has no column of names.", r.t.label));
        }
    }
    // Joins between identifiers (A and B never join each other directly:
    // what they share is compared, not joined).
    let ids: Vec<At> = tables.iter().enumerate().flat_map(|(t, r)| r.cols.iter().enumerate().filter(|(_, c)| c.kind == Kind::Id).map(move |(c, _)| (t, c))).collect();
    let mut edges: HashMap<At, Vec<At>> = HashMap::new();
    for &x in &ids {
        for &y in &ids {
            if x == y || (x.0 < 2 && y.0 < 2 && x.0 != y.0) {
                continue;
            }
            let (cx, cy) = (&tables[x.0].cols[x.1], &tables[y.0].cols[y.1]);
            if joins(cx, cy) || joins(cy, cx) {
                edges.entry(x).or_default().push(y);
            }
        }
    }
    for (x, ys) in &edges {
        for y in ys {
            if x < y {
                report.push(format!("join: {}.{} ~ {}.{}", tables[x.0].t.label, tables[x.0].cols[x.1].name, tables[y.0].t.label, tables[y.0].cols[y.1].name));
            }
        }
    }
    let g = Graph { tables, edges, index: Default::default() };
    let label = |t: usize| g.tables[t].t.label.clone();

    // Family trees: two identifiers of one table that join each other or the
    // same column; the child is the one whose values repeat less.
    let mut trees: Vec<Tree> = Vec::new();
    for t in 0..g.tables.len() {
        let cols = &g.tables[t].cols;
        for x in 0..cols.len() {
            for y in (x + 1)..cols.len() {
                if cols[x].kind != Kind::Id || cols[y].kind != Kind::Id {
                    continue;
                }
                let ex: HashSet<At> = g.edges.get(&(t, x)).into_iter().flatten().copied().collect();
                let ey: HashSet<At> = g.edges.get(&(t, y)).into_iter().flatten().copied().collect();
                let linked = ex.contains(&(t, y)) || ex.intersection(&ey).next().is_some();
                if !linked {
                    continue;
                }
                // A child is mostly not its own parent (two codes of one
                // thing, an old and a new, are the same most of the time).
                let (mut both, mut same) = (0, 0);
                for (p, q) in cols[x].key.iter().zip(&cols[y].key) {
                    if let (Some(p), Some(q)) = (p, q) {
                        both += 1;
                        same += (p == q) as usize;
                    }
                }
                if both == 0 || same * 2 >= both {
                    continue;
                }
                let u = |c: &Col| c.distinct.len() as f64 / c.filled.max(1) as f64;
                let (child, parent) = if u(&cols[x]) >= u(&cols[y]) { (x, y) } else { (y, x) };
                let share = cols.iter().enumerate().filter(|(_, c)| c.kind == Kind::Share).max_by_key(|(_, c)| c.distinct.len()).map(|(k, _)| k);
                report.push(format!("family tree: {} (child {}, parent {}{})", label(t), cols[child].name, cols[parent].name, share.map_or(String::new(), |s| format!(", share {}", cols[s].name))));
                trees.push(Tree { t, child, parent, share });
            }
        }
    }
    // The identifiers a tree's keys are: its own columns and all they join.
    let space = |tr: &Tree| -> HashSet<At> {
        let mut s: HashSet<At> = [(tr.t, tr.child), (tr.t, tr.parent)].into_iter().collect();
        for at in [(tr.t, tr.child), (tr.t, tr.parent)] {
            s.extend(g.edges.get(&at).into_iter().flatten().copied());
        }
        s
    };

    // Routes: a table of names with a tree over its key, a chain to B, and
    // no chain from A.
    // (table, key column, chains to B, tree)
    let mut routes: Vec<(usize, usize, Vec<Chain>, usize)> = Vec::new();
    if rules.routes {
        for (ti, tr) in trees.iter().enumerate() {
            let sp = space(tr);
            for t in 2..g.tables.len() {
                if t == tr.t || g.tables[t].name.is_none() {
                    continue;
                }
                // A table of firms has one row for each (a table with many
                // names for each key is other names, not firms).
                let Some(kc) = (0..g.tables[t].cols.len()).find(|&c| sp.contains(&(t, c))) else { continue };
                let kcol = &g.tables[t].cols[kc];
                if (kcol.distinct.len() as f64) < 0.9 * kcol.filled as f64 {
                    continue;
                }
                // A table A joins directly is A's own (its names and families
                // count for A), not a place to look A up.
                if (0..g.tables[0].cols.len()).any(|c| g.edges.get(&(0, c)).is_some_and(|v| v.iter().any(|x| x.0 == t))) {
                    continue;
                }
                // The most direct chains only: each step is a chance to go astray.
                let mut to_b: Vec<_> = g.chains(t, 1, 3, &[]).into_iter().filter(|(c, _, _)| *c == kc).collect();
                let fewest = to_b.iter().map(|x| x.1.len()).min().unwrap_or(0);
                to_b.retain(|x| x.1.len() == fewest);
                if to_b.is_empty() || routes.iter().any(|r| r.0 == t) {
                    continue;
                }
                report.push(format!("route: A is matched to {} by name, climbs {}, and reaches B {}", label(t), label(tr.t), to_b.iter().map(|(_, ch, e)| format!("through {} to {}", ch.iter().map(|s| label(s.0)).collect::<Vec<_>>().join(", "), g.tables[1].cols[*e].name)).collect::<Vec<_>>().join("; ")));
                routes.push((t, kc, to_b, ti));
            }
        }
    }
    let route_tables: Vec<usize> = routes.iter().map(|r| r.0).collect();

    // Sides: names, other name columns as other names, the rest as columns.
    let side_of = |t: usize| -> Side {
        let r = &g.tables[t];
        let n = r.t.rows();
        let main = r.name.unwrap();
        let names = (0..n).map(|i| r.t.columns[main].1.text(i).unwrap_or_default()).collect();
        let mut aliases: Vec<Vec<Alias>> = vec![Vec::new(); n];
        for (k, c) in r.cols.iter().enumerate() {
            if k != main && c.kind == Kind::Name {
                for (i, al) in aliases.iter_mut().enumerate() {
                    if let Some(s) = r.t.columns[k].1.text(i) {
                        al.push(Alias::from(s.as_str()));
                    }
                }
            }
        }
        Side { names, aliases, columns: r.t.columns.clone() }
    };
    let mut sides: HashMap<usize, Side> = HashMap::new();
    for t in [0, 1].into_iter().chain(route_tables.iter().copied()) {
        sides.insert(t, side_of(t));
    }
    // A vendor's abbreviations in alias mode: the spelled-out name is another
    // name, the record's own is kept.
    // So are the word swaps the user's confirmed pairs teach.
    let mut alias: Vec<(String, String)> = crate::knowledge::get().vocab.alias_abbreviations.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    {
        let picked = recipe.choices.iter().filter_map(|c| c.picked.map(|p| (c.a, p)));
        let confirmed: Vec<(usize, usize)> = recipe.confirmed.iter().copied().chain(picked).collect();
        let (na, nb) = (&sides[&0].names, &sides[&1].names);
        let pairs: Vec<(&str, &str)> = confirmed.iter().filter(|p| p.0 < na.len() && p.1 < nb.len()).map(|&(x, y)| (na[x].as_str(), nb[y].as_str())).collect();
        let learned = crate::feedback::swaps(&pairs);
        if !learned.is_empty() {
            report.push(format!("word swaps learned from your answers: {}", learned.iter().map(|(a, b)| format!("{a} = {b}")).collect::<Vec<_>>().join(", ")));
        }
        alias.extend(learned);
    }
    if !alias.is_empty() {
        let mut added = 0;
        for t in [0usize, 1] {
            let side = sides.get_mut(&t).unwrap();
            for i in 0..side.names.len() {
                let mut changed = false;
                let spelled: Vec<String> = side.names[i]
                    .split_whitespace()
                    .map(|w| {
                        let k: String = w.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase();
                        match alias.iter().find(|(s, _)| *s == k) {
                            Some((_, l)) => {
                                changed = true;
                                l.to_string()
                            }
                            None => w.to_string(),
                        }
                    })
                    .collect();
                let v = spelled.join(" ");
                if changed && !side.aliases[i].iter().any(|x| x.name == v) {
                    side.aliases[i].push(Alias { name: v, period: None, group: false });
                    added += 1;
                }
            }
        }
        report.push(format!("names spelled out by the vendors' abbreviations: {added}"));
    }

    // Tables of names give other names to the one table they join best.
    if rules.helper_names {
        for t in 2..g.tables.len() {
            let Some(nc) = g.tables[t].name else { continue };
            if route_tables.contains(&t) {
                continue;
            }
            let rows = g.tables[t].t.rows();
            let step = (rows / 2000).max(1);
            // Strided passes over the rows; later passes only while too few
            // rows have joined (a register of millions, of which A holds 1%).
            let passes: Vec<Vec<usize>> = (0..step).map(|o| (o..rows).step_by(step).collect()).collect();
            let mut best: Option<(f64, usize, usize, Vec<At2>, usize)> = None;
            // The user's confirmations name B's records by B's own key: only a
            // direct join to B counts (through a ticker table they reached A,
            // whose names they already are).
            let trusted = recipe.trusted.iter().any(|x| *x == g.tables[t].t.label);
            let targets: Vec<usize> = if trusted { vec![1] } else { [0usize, 1].into_iter().chain(route_tables.iter().copied()).collect() };
            for &target in &targets {
                let mut chains = if trusted { Vec::new() } else { g.chains(t, target, 1, &route_tables) };
                // A direct join counts too.
                for c in 0..g.tables[t].cols.len() {
                    for &(u, d) in g.edges.get(&(t, c)).into_iter().flatten() {
                        if u == target {
                            chains.push((c, Vec::new(), d));
                        }
                    }
                }
                let tn = g.tables[target].name.unwrap();
                for (c, chain, end) in chains {
                    let (mut n, mut yes, mut chance) = (0, 0, 0);
                    for (k, pass) in passes.iter().enumerate() {
                        if k > 0 && n >= 20 {
                            break;
                        }
                        for &r in pass {
                            let (Some(v), Some(hn)) = (&g.tables[t].cols[c].key[r], g.tables[t].t.columns[nc].1.text(r)) else { continue };
                            let hits = g.follow(v, &chain, (target, end));
                            let Some(&(j, _)) = hits.first() else { continue };
                            n += 1;
                            let h = word_set(&hn);
                            let tn_of = |j: usize| word_set(&g.tables[target].t.columns[tn].1.text(j).unwrap_or_default());
                            yes += alike(&h, &tn_of(j)) as usize;
                            chance += alike(&h, &tn_of((j * 7919 + 13) % g.tables[target].t.rows())) as usize;
                        }
                    }
                    if n < 20 && !(trusted && n > 0) {
                        continue;
                    }
                    let (p, q) = (yes as f64 / n as f64, chance as f64 / n as f64);
                    if (trusted || (p >= T.names_min_agree && p >= T.names_over_chance * q + 0.02)) && best.as_ref().is_none_or(|b| p > b.0) {
                        best = Some((p, target, c, chain, end));
                    }
                }
            }
            let Some((p, target, c, chain, end)) = best else {
                report.push(format!("{}: names, but they join no table whose names they resemble; left out", label(t)));
                continue;
            };
            let side = sides.get_mut(&target).unwrap();
            let mut added = 0;
            for r in 0..rows {
                let (Some(v), Some(hn)) = (&g.tables[t].cols[c].key[r], g.tables[t].t.columns[nc].1.text(r)) else { continue };
                let own = g.tables[t].span[r];
                for (j, s) in g.follow(v, &chain, (target, end)) {
                    let al = &mut side.aliases[j];
                    if al.len() < T.max_aliases && side.names[j] != hn && !al.iter().any(|x| x.name == hn) {
                        al.push(Alias { name: hn.clone(), period: period_text(meet(own, s).map(|x| (x.0, x.1))), group: false });
                        added += 1;
                    }
                }
            }
            report.push(format!("{}: other names for {} ({} added; {:.0}% resemble the name they join){}", label(t), label(target), added, p * 100.0, if chain.is_empty() { String::new() } else { format!(", through {}", chain.iter().map(|s| label(s.0)).collect::<Vec<_>>().join(", ")) }));
        }
    }

    // Group names: each record of A and B gets the names of its parents and
    // subsidiaries in any family tree over its identifiers.
    if rules.group_names {
        for tr in &trees {
            if routes.iter().any(|r| trees[r.3].t == tr.t) {
                continue;
            }
            let sp = space(tr);
            let rows = g.tables[tr.t].t.rows();
            let mut up: HashMap<&str, Vec<(&str, f64)>> = HashMap::new();
            let mut down: HashMap<&str, Vec<&str>> = HashMap::new();
            for r in 0..rows {
                let (Some(c), Some(p)) = (&g.tables[tr.t].cols[tr.child].key[r], &g.tables[tr.t].cols[tr.parent].key[r]) else { continue };
                if c == p {
                    continue;
                }
                let q = tr.share.and_then(|s| g.tables[tr.t].t.columns[s].1.number(r)).unwrap_or(0.0);
                up.entry(c).or_default().push((p, q));
                down.entry(p).or_default().push(c);
            }
            // Names by key, from any table of names keyed in the same space.
            let mut names_of: HashMap<&str, String> = HashMap::new();
            for (t, tab) in g.tables.iter().enumerate() {
                let Some(nc) = tab.name else { continue };
                for c in 0..tab.cols.len() {
                    if sp.contains(&(t, c)) {
                        for r in 0..tab.t.rows() {
                            if let (Some(k), Some(n)) = (&tab.cols[c].key[r], tab.t.columns[nc].1.text(r)) {
                                names_of.entry(k.as_str()).or_insert(n);
                            }
                        }
                    }
                }
            }
            for side_t in [0usize, 1] {
                let Some(kc) = (0..g.tables[side_t].cols.len()).find(|&c| sp.contains(&(side_t, c))) else { continue };
                let side = sides.get_mut(&side_t).unwrap();
                let mut added = 0;
                for (i, k) in g.tables[side_t].cols[kc].key.iter().enumerate() {
                    let Some(k) = k.as_deref() else { continue };
                    let mut group: Vec<&str> = Vec::new();
                    let mut at = k;
                    while let Some(ps) = up.get(at) {
                        let p = ps.iter().max_by(|x, y| x.1.total_cmp(&y.1)).unwrap().0;
                        if p == k || group.contains(&p) || group.len() > 20 {
                            break;
                        }
                        group.push(p);
                        at = p;
                    }
                    let mut stack = vec![k];
                    while let Some(x) = stack.pop() {
                        for &c in down.get(x).into_iter().flatten() {
                            if c != k && !group.contains(&c) && group.len() < T.max_group {
                                group.push(c);
                                stack.push(c);
                            }
                        }
                    }
                    let own = name::read(&side.names[i]).joined;
                    for gk in group {
                        if let Some(n) = names_of.get(gk) {
                            if name::read(n).joined != own && !side.aliases[i].iter().any(|x| &x.name == n) {
                                side.aliases[i].push(Alias { name: n.clone(), period: None, group: true });
                                added += 1;
                            }
                        }
                    }
                }
                if added > 0 {
                    report.push(format!("{}: {} group names for {} (parents and subsidiaries)", label(tr.t), added, label(side_t)));
                }
            }
        }
    }

    let sa = sides.remove(&0).unwrap();
    let sb = sides.remove(&1).unwrap();
    // The years each record of A was about, for dated joins.
    let years: Vec<Span> = g.tables[0].span.clone();

    // Columns that correspond.
    let mut recipe_ab = recipe.clone();
    if recipe.fields.is_empty() && rules.find_columns {
        recipe_ab.fields = find_fields(&g.tables[0], &g.tables[1], &mut report, "A ~ B");
        // Numbers in names that are not firms' (model numbers), where both
        // sides' names hold enough of them.
        if let (Some(x), Some(y)) = (g.tables[0].name, g.tables[1].name) {
            let sa_names = |r: &Read, k: usize| -> Vec<String> { (0..r.t.rows()).filter_map(|i| r.t.columns[k].1.text(i)).collect() };
            let share = |r: &Read, k: usize| {
                let n = r.t.rows().max(1);
                (0..r.t.rows()).filter(|&i| r.t.columns[k].1.text(i).is_some_and(|s| !fields::numbers(&s).is_empty())).count() as f64 / n as f64
            };
            let (sa, sb) = (share(&g.tables[0], x), share(&g.tables[1], y));
            // Not on firms' names: firms rename around their numbers.
            let firm = name::firm_score(&sa_names(&g.tables[0], x), &sa_names(&g.tables[1], y));
            if sa >= T.numbers_min_share && sb >= T.numbers_min_share && firm < T.firm_none {
                let (ca, cb) = (g.tables[0].cols[x].name.clone(), g.tables[1].cols[y].name.clone());
                report.push(format!("A ~ B: numbers in {ca} ~ {cb}: in {:.0}% and {:.0}% of names", 100.0 * sa, 100.0 * sb));
                recipe_ab.fields.push(Field { a: ca, b: cb, compare: Compare::Numbers, prior: Some(vec![0.7, 0.2, 0.1]) });
            }
        }
    }

    // Chains of joins from A to B give pairs.
    let mut given: Vec<Links> = Vec::new();
    if rules.helper_links {
        let mut found: Vec<(usize, Links, PairSet)> = Vec::new();
        for (c, chain, end) in g.chains(0, 1, 3, &[]) {
            let mut pairs = Vec::new();
            let mut cache: HashMap<&str, Vec<(usize, Span)>> = HashMap::new();
            let mut covered = 0;
            for (i, v) in g.tables[0].cols[c].key.iter().enumerate() {
                let Some(v) = v.as_deref() else { continue };
                let hits = cache.entry(v).or_insert_with(|| g.follow(v, &chain, (1, end)));
                if hits.is_empty() {
                    continue;
                }
                let ys = each_year(&years[i]);
                let mut count: HashMap<usize, usize> = HashMap::new();
                for &t in &ys {
                    for (j, s) in hits.iter() {
                        if held(s, t) {
                            *count.entry(*j).or_default() += 1;
                        }
                    }
                }
                if !count.is_empty() {
                    covered += 1;
                    pairs.extend(pairs_of(i, count, ys.len(), true));
                }
            }
            if covered < (g.tables[0].t.rows() / 200).max(10) {
                continue;
            }
            let name = format!("{} → {} → {}", g.tables[0].cols[c].name, chain.iter().map(|s| label(s.0)).collect::<Vec<_>>().join(" → "), g.tables[1].cols[end].name);
            // A chain that only says what a compared column already says
            // (the same code on both sides) adds nothing.
            let same: Vec<(fields::Prepared, fields::Prepared, &Compare)> = recipe_ab
                .fields
                .iter()
                .filter(|f| matches!(f.compare, Compare::Exact | Compare::Identifier))
                .filter_map(|f| Some((fields::prepare(&f.compare, &sa.columns.iter().find(|x| x.0 == f.a)?.1), fields::prepare(&f.compare, &sb.columns.iter().find(|x| x.0 == f.b)?.1), &f.compare)))
                .collect();
            let echo = pairs.iter().filter(|p| same.iter().any(|(x, y, c)| fields::level(c, x, p.a, y, p.b, 0.0) == Some(0))).count();
            if echo as f64 >= T.chain_echo * pairs.len() as f64 {
                report.push(format!("link: {name}: {covered} records of A reach B, but {:.0}% of its pairs only repeat a compared column; left out", echo as f64 / pairs.len() as f64 * 100.0));
                continue;
            }
            // Two chains through the same tables are one: the one that gives
            // fewer records of B for each record of A is kept.
            let set: HashSet<(usize, usize)> = pairs.iter().map(|p| (p.a, p.b)).collect();
            let fan = set.len() as f64 / covered as f64;
            if let Some(k) = found.iter().position(|(_, l, other)| l.label == name || set.intersection(other).count() as f64 >= T.chain_same * set.len().max(other.len()) as f64) {
                if fan < found[k].2.len() as f64 / found[k].0 as f64 {
                    found[k] = (covered, Links { label: name, pairs }, set);
                }
                continue;
            }
            let near = found.iter().map(|(_, _, o)| set.intersection(o).count() as f64 / set.len().max(o.len()).max(1) as f64).fold(0.0, f64::max);
            report.push(format!("link: {name}: {covered} records of A reach B (overlap with others {near:.2})"));
            found.push((covered, Links { label: name, pairs }, set));
        }
        found.sort_by_key(|x| std::cmp::Reverse(x.0));
        given.extend(found.into_iter().take(3).map(|x| x.1));
    }

    // Routes.
    for (t, kc, to_b_chains, ti) in &routes {
        let tr = &trees[*ti];
        let tt = &g.tables[tr.t];
        let parents: Vec<(String, String, f64, Span)> = (0..tt.t.rows())
            .filter_map(|r| {
                let c = tt.cols[tr.child].key[r].clone()?;
                let p = tt.cols[tr.parent].key[r].clone()?;
                let q = tr.share.and_then(|s| tt.t.columns[s].1.number(r)).unwrap_or(0.0);
                (c != p).then_some((c, p, q, tt.span[r]))
            })
            .collect();
        let keys = g.tables[*t].cols[*kc].key.clone();
        let mut nodes: HashSet<&str> = keys.iter().flatten().map(String::as_str).collect();
        for (c, p, _, _) in &parents {
            nodes.insert(c);
            nodes.insert(p);
        }
        let mut to_b: HashMap<String, Vec<(usize, Span)>> = HashMap::new();
        for v in nodes {
            let hits: Vec<(usize, Span)> = to_b_chains.iter().flat_map(|(_, chain, end)| g.follow(v, chain, (1, *end))).collect();
            if !hits.is_empty() {
                to_b.insert(v.to_string(), hits);
            }
        }
        let mut recipe_e = Recipe { rules: rules.clone(), ..Recipe::default() };
        if rules.find_columns {
            recipe_e.fields = find_fields(&g.tables[0], &g.tables[*t], &mut report, &format!("A ~ {}", label(*t)));
        }
        let r = Route { label: format!("route through {}", label(*t)), entities: sides.remove(t).unwrap(), keys, recipe: recipe_e, parents, to_b, years: years.clone() };
        let (links, reached) = route(&sa, &r)?;
        report.push(format!("route through {}: {} records of A matched to it, {} reached B, {} surely", label(*t), reached.matched, reached.reached, reached.sure));
        given.push(links);
    }
    let firm = name::firm_score(&sa.names, &sb.names);
    let t = &T;
    if firm < t.firm_full {
        let w = ((firm - t.firm_none) / (t.firm_full - t.firm_none)).clamp(0.0, 1.0);
        report.push(if w > 0.0 {
            format!("names: {:.0}% have a legal form or firm word; firms' usual name agreement weighs {:.0}%", firm * 100.0, w * 100.0)
        } else {
            format!("names: {:.0}% have a legal form or firm word, so not firms': legal forms and firm words are not compared, and firms' usual name agreement is not assumed", firm * 100.0)
        });
    }
    let out = run_with(&sa, &sb, &recipe_ab, &given)?;
    Ok((out, sa, sb, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(label: &str, cols: Vec<(&str, Vec<String>)>) -> Table {
        Table { label: label.into(), columns: cols.into_iter().map(|(n, v)| (n.to_string(), Values::Text(v.into_iter().map(|s| (!s.is_empty()).then_some(s)).collect()))).collect() }
    }

    #[test]
    fn helpers_are_understood_from_how_they_join() {
        let n = 600;
        let word = |i: usize| format!("Zq{}v{}", (b'a' + (i % 26) as u8) as char, i);
        // A uses each firm's old name for half the firms; B has today's. Most
        // old names share a word with today's; some share none.
        let former = |i: usize| if i % 4 == 1 { format!("{} Mills Corp", word(i)) } else { format!("Xr{i}k Partners Ltd") };
        let a_names: Vec<String> = (0..n).map(|i| if i % 2 == 0 { format!("{} Holdings Inc", word(i)) } else { former(i) }).collect();
        let b_names: Vec<String> = (0..n).map(|i| format!("{} Holdings Inc", word(i))).collect();
        let states = ["CA", "NY", "TX", "IL", "OH", "WA", "MA", "GA"];
        let a = table("A", vec![("firm", a_names), ("st", (0..n).map(|i| states[i % 8].to_string()).collect())]);
        let b = table(
            "B",
            vec![("code", (0..n).map(|i| format!("{:07}", 100_000 + i * 7)).collect()), ("company", b_names), ("state", (0..n).map(|i| states[i % 8].to_string()).collect())],
        );
        // A table of former names, keyed by B's code under another column name.
        let old = table(
            "former_names",
            vec![
                ("code_b", (0..n).filter(|i| i % 2 == 1).map(|i| format!("{}", 100_000 + i * 7)).collect()),
                ("former", (0..n).filter(|i| i % 2 == 1).map(former).collect()),
                ("until", (0..n).filter(|i| i % 2 == 1).map(|_| "2001-06-30".to_string()).collect()),
            ],
        );
        // Before the match, the page is told how it joins: B's code, by its own.
        let c = connects(&a, &b, &old);
        assert_eq!((c.rows, c.names.as_deref()), (n / 2, Some("former")));
        assert!(c.joins.iter().any(|j| j.column == "code_b" && j.side == 1 && j.with == "code"), "{:?}", c.joins);
        assert!(!c.joins.iter().any(|j| j.side == 0));
        let (out, _, sb, report) = auto(&a, &b, &[old], &Recipe::default()).unwrap();
        assert!(report.iter().any(|l| l.starts_with("A ~ B: st ~ state")), "{report:?}");
        assert!(report.iter().any(|l| l.starts_with("former_names: other names for B")), "{report:?}");
        assert!(sb.aliases[3].iter().any(|x| x.name.starts_with("Xr")));
        let right = out.links.iter().filter(|l| l.a == l.b && l.a % 4 == 3).count();
        assert!(right >= n / 4 - 5, "found by former names alone: {right}");
    }

    #[test]
    fn a_plan_says_what_would_be_compared_and_the_user_may_choose_the_names() {
        let n = 400;
        let states = ["CA", "NY", "TX", "IL", "OH", "WA", "MA", "GA"];
        let word = |i: usize| format!("Zq{}v{} Holdings Inc", (b'a' + (i % 26) as u8) as char, i);
        let a = table("A", vec![("note", (0..n).map(|i| format!("loan {i} to them")).collect()), ("borrower", (0..n).map(word).collect()), ("st", (0..n).map(|i| states[i % 8].to_string()).collect())]);
        let b = table("B", vec![("conm", (0..n).map(word).collect()), ("state", (0..n).map(|i| states[i % 8].to_string()).collect())]);
        let p = plan(&a, &b, Some(&["borrower".to_string(), "conm".to_string()])).unwrap();
        assert_eq!(p.names, [Some(1), Some(0)]);
        assert_eq!(p.a[2].kind, "category");
        assert!(p.fields.iter().any(|f| f.a == "st" && f.b == "state"), "{:?}", p.report);
        assert!(matches!(way(&a, "st", &b, "state").unwrap(), Compare::Place));
        // The names the user chose are those matched on.
        let recipe = Recipe { names: Some(["borrower".into(), "conm".into()]), ..Recipe::default() };
        let (out, sa, _, _) = auto(&a, &b, &[], &recipe).unwrap();
        assert!(sa.names[0].starts_with("Zq"));
        assert!(out.links.iter().filter(|l| l.a == l.b).count() >= n - 5);
        assert!(plan(&a, &b, Some(&["nothing".to_string(), "conm".to_string()])).is_err());
    }
}
