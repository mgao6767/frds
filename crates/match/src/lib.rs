//! frds Match: links the firms in two tables, by name and any other columns
//! that help.
//!
//! A name is read into parts (`name`), compared word by word with rare words
//! counting most (`words`), and every other mapped column compares by its kind
//! (`fields`). How much each level of each comparison says is learned from the
//! two tables (Fellegi and Sunter's model, fitted by EM in `model`), so no
//! weight is set by hand and a column that does not help earns little. Every
//! score is the sum of its parts, and so explains itself.

pub mod auto;
pub mod fields;
pub mod feedback;
pub mod helpers;
pub mod knowledge;
pub mod model;
pub mod name;
pub mod words;

pub use auto::{auto, Table};
pub use fields::{Compare, Values};
pub use helpers::{route, Given, Links, Reached, Route};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// One of the two tables: its names and its other columns, row by row.
#[derive(Debug, Clone, Default)]
pub struct Side {
    pub names: Vec<String>,
    /// Other names each record goes by (former names, a parent's name), row by
    /// row; empty when there are none. A record matches by whichever of its
    /// names fits best.
    pub aliases: Vec<Vec<Alias>>,
    pub columns: Vec<(String, Values)>,
}

/// First and last year, where known.
type Span = Option<(f64, f64)>;

/// Every name of every record, one row each: the record it belongs to, its
/// own years, and whether it is a group's name.
struct Rows {
    names: Vec<String>,
    owner: Vec<usize>,
    spans: Vec<Span>,
    group: Vec<bool>,
}

/// Another name a record goes by, and when it went by it, if known ("1995/2003").
/// A dated name compares its own years with the other side's, in place of
/// the record's: an old name is a match for deals of its time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Alias {
    pub name: String,
    pub period: Option<String>,
    /// The name of the group the record belongs to (a parent's), not of the
    /// record itself: it finds the group, so a route looking for the record
    /// in another table leaves it out.
    pub group: bool,
}

impl From<&str> for Alias {
    fn from(name: &str) -> Self {
        Alias { name: name.to_string(), period: None, group: false }
    }
}

impl Side {
    /// The same table with only each record's own names.
    pub fn own_names(&self) -> Side {
        Side { names: self.names.clone(), aliases: self.aliases.iter().map(|v| v.iter().filter(|a| !a.group).cloned().collect()).collect(), columns: self.columns.clone() }
    }
}

impl Side {
    /// Every name each record goes by, as rows, with the record each belongs to.
    /// Each name row's years, where the name carries its own.
    fn expanded(&self, rules: &Rules) -> Rows {
        let split = |raw: &str| if rules.names_in_names { name::aliases(raw) } else { vec![raw.trim().to_string()] };
        let mut names = Vec::new();
        let mut owner = Vec::new();
        let mut spans = Vec::new();
        let mut group = Vec::new();
        for (r, raw) in self.names.iter().enumerate() {
            let mut all: Vec<(String, Span, bool)> = split(raw).into_iter().map(|n| (n, None, false)).collect();
            for extra in self.aliases.get(r).into_iter().flatten() {
                let span = if rules.dated_names { extra.period.as_deref().and_then(fields::span) } else { None };
                for n in split(&extra.name) {
                    match all.iter_mut().find(|(m, _, _)| *m == n) {
                        // A name held twice is held over both periods, and is
                        // the record's own if either says so.
                        Some((_, s, g)) => {
                            *g &= extra.group;
                            if let (Some(s), Some(t)) = (s.as_mut(), span) {
                                *s = (s.0.min(t.0), s.1.max(t.1));
                            }
                        }
                        None => all.push((n, span, extra.group)),
                    }
                }
            }
            for (n, s, g) in all {
                names.push(n);
                owner.push(r);
                spans.push(s);
                group.push(g);
            }
        }
        Rows { names, owner, spans, group }
    }

    fn column(&self, name: &str) -> Option<&Values> {
        self.columns.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }
}

/// A pair of columns to compare, and how.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Field {
    pub a: String,
    pub b: String,
    #[serde(flatten)]
    pub compare: Compare,
    /// For a pair of known meaning: how its levels usually fall among true
    /// links, which seeds m (a Dirichlet prior of weight `Tuning::alpha0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior: Option<Vec<f64>>,
}

/// How many links a record may have.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Cardinality {
    /// Each record of A links to at most one of B (many messy names, one
    /// reference firm each).
    #[default]
    ManyToOne,
    /// Each record on either side links at most once.
    OneToOne,
    /// Every pair that scores.
    ManyToMany,
}

/// What to match on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    #[serde(default)]
    pub fields: Vec<Field>,
    #[serde(default)]
    pub cardinality: Cardinality,
    /// At most this many candidates of B are scored for each record of A.
    #[serde(default = "default_per")]
    pub per_record: usize,
    /// Which rules are on.
    #[serde(default)]
    pub rules: Rules,
    /// Helper tables (by label) whose names are the user's own confirmations:
    /// they give other names wherever they join, without the test that they
    /// resemble the names they join (a few hard cases never would).
    #[serde(default)]
    pub trusted: Vec<String>,
    /// The columns of names to match on, A's and B's, when the user chose
    /// them; else the engine finds them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub names: Option<[String; 2]>,
    /// Pairs (record of A, record of B) the user said are the same.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub confirmed: Vec<(usize, usize)>,
    /// Pairs the user said are not.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rejected: Vec<(usize, usize)>,
    /// Of the answered pairs, those drawn at random from the links (not
    /// picked for doubt): a fair sample, so the confirmed among them say how
    /// often each level turns up among links.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sampled: Vec<(usize, usize)>,
    /// Records shown with their shortlist, and which candidate the user
    /// picked (or none), with the comparison that decided it, if they said.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<feedback::Choice>,
}

/// The engine's rules, each of which can be turned off. All are on unless
/// the recipe says otherwise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Rules {
    /// Names in brackets or after "formerly", "fka", "dba" are other names.
    pub names_in_names: bool,
    /// Shuffled words make another name ("City National" is not "National City").
    pub word_order: bool,
    /// Legal forms compare ("Inc" against "Ltd").
    pub legal_form: bool,
    /// Descriptors compare ("Holdings", "International").
    pub descriptors: bool,
    /// One name may be the other's initials ("IBM").
    pub initials: bool,
    /// A dated name compares its own years, not the record's.
    pub dated_names: bool,
    /// Columns that correspond are found from the two tables (else only the
    /// recipe's fields).
    pub find_columns: bool,
    /// Helper tables that join both sides give pairs, as evidence.
    pub helper_links: bool,
    /// Helper tables of names give other names to the side they join.
    pub helper_names: bool,
    /// A family tree gives each firm its parents' and subsidiaries' names,
    /// as group names.
    pub group_names: bool,
    /// A table of firms with a family tree and a way to B is a route: A is
    /// matched to it, climbs the tree as it stood each year, and arrives at B.
    pub routes: bool,
}

impl Default for Rules {
    fn default() -> Self {
        Rules { names_in_names: true, word_order: true, legal_form: true, descriptors: true, initials: true, dated_names: true, find_columns: true, helper_links: true, helper_names: true, group_names: true, routes: true }
    }
}

fn default_per() -> usize {
    50
}

impl Default for Recipe {
    fn default() -> Self {
        Recipe { fields: Vec::new(), cardinality: Cardinality::default(), per_record: default_per(), rules: Rules::default(), trusted: Vec::new(), names: None, confirmed: Vec::new(), rejected: Vec::new(), sampled: Vec::new(), choices: Vec::new() }
    }
}

/// A link, with its score and the level of each comparison.
#[derive(Debug, Clone, Serialize)]
pub struct Link {
    pub a: usize,
    pub b: usize,
    /// The score in bits: the prior plus each comparison's weight.
    pub bits: f64,
    pub probability: f64,
    /// How far ahead of the runner-up for the same record, in bits; `None`
    /// when there was no runner-up.
    pub margin: Option<f64>,
    /// How alike the names' words are, from 0 to 1; breaks ties between
    /// links of the same score.
    pub similarity: f64,
    /// Each comparison's level, `None` where a value was missing.
    pub levels: Vec<Option<u8>>,
}

/// A comparison as fitted: its levels, and what each says.
#[derive(Debug, Clone, Serialize)]
pub struct Comparison {
    pub label: String,
    pub levels: Vec<Level>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Level {
    pub label: String,
    /// How often true links show this level.
    pub m: f64,
    /// How often unrelated pairs show it.
    pub u: f64,
    /// What it adds to a score: log2(m / u).
    pub bits: f64,
}

/// What a run found.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Outcome {
    pub links: Vec<Link>,
    pub comparisons: Vec<Comparison>,
    /// The share of all pairs that are links, as bits of prior odds.
    pub prior_bits: f64,
    /// How many pairs were scored.
    pub candidates: usize,
    /// Each record of A's best few candidates, best first: what a user is
    /// shown to choose from.
    pub shortlist: Vec<Link>,
    /// For each size column, the powers of ten between A and B found from the
    /// names that match exactly, and how many such names there were.
    pub offsets: Vec<(String, f64, usize)>,
}

/// One part of a score, in words.
#[derive(Debug, Clone, Serialize)]
pub struct Part {
    pub comparison: String,
    pub level: String,
    pub bits: f64,
}

impl Outcome {
    /// Why a link scored as it did, part by part.
    pub fn explain(&self, link: &Link) -> Vec<Part> {
        self.comparisons
            .iter()
            .zip(&link.levels)
            .map(|(c, l)| match l {
                Some(l) => {
                    let lv = &c.levels[*l as usize];
                    Part { comparison: c.label.clone(), level: lv.label.clone(), bits: lv.bits }
                }
                None => Part { comparison: c.label.clone(), level: "missing".into(), bits: 0.0 },
            })
            .collect()
    }
}

/// The comparisons that are parts of the names, not columns of their own.
pub const LEGAL_FORM: &str = "legal form";
pub const DESCRIPTORS: &str = "words like Holdings, Group";

const NAME_LEVELS: &[&str] = &[
    "same core name, only these two",
    "same core name, others share it",
    "nearly all words alike",
    "most words alike",
    "many words alike",
    "one is the other's initials",
    "a few words alike",
    "not alike",
];


/// The part of a prepared identifier that candidates are found by: its first
/// six characters (an 8-character CUSIP meets a 9-character one), or all of a
/// shorter one, such as a GVKEY "001690" read as "1690", which `fields::level`
/// calls the same only when the whole is.
fn id_block(v: &str) -> &str {
    &v[..v.len().min(6)]
}

fn name_level(s: f64, acronym: bool, exact_shared: bool) -> u8 {
    if s >= 1.0 {
        return if exact_shared { 1 } else { 0 };
    }
    if s >= 0.9 {
        2
    } else if s >= 0.75 {
        3
    } else if s >= 0.55 {
        4
    } else if acronym {
        5
    } else if s >= 0.35 {
        6
    } else {
        7
    }
}

/// Links the firms of `a` to those of `b`.
pub fn run(a: &Side, b: &Side, recipe: &Recipe) -> Result<Outcome, String> {
    run_with(a, b, recipe, &[])
}

/// Links the firms of `a` to those of `b`, with the pairs helper tables give
/// as evidence (see `helpers`).
pub fn run_with(a: &Side, b: &Side, recipe: &Recipe, given: &[Links]) -> Result<Outcome, String> {
    if a.names.is_empty() || b.names.is_empty() {
        return Err("Both tables need at least one name.".into());
    }
    // Each record may go by several names; the work is on names, and each
    // name row knows its record (`oa`, `ob`) and its own years, if any.
    let rules = &recipe.rules;
    let Rows { names: na, owner: oa, spans: sa, group: ga } = a.expanded(rules);
    let Rows { names: nb, owner: ob, spans: sb, group: gb } = b.expanded(rules);
    // Whether a group's name met: a comparison of its own, so what it is
    // worth is learned, when there are any.
    let groups = ga.iter().chain(&gb).any(|&g| g);
    let given: Vec<(String, helpers::ByA)> = given.iter().map(|g| (g.label.clone(), g.by_a())).collect();
    let mut rows_of_b: Vec<Vec<u32>> = vec![Vec::new(); b.names.len()];
    for (j, &o) in ob.iter().enumerate() {
        rows_of_b[o].push(j as u32);
    }
    let (mut lex, ra, rb) = words::prepare(&na, &nb);
    lex.word_order = rules.word_order;
    let lex = lex;

    // How many firms in B share each exact name.
    let firms = |recs: &[words::Rec], owner: &[usize]| -> HashMap<String, u32> {
        // A set, not a list looked through: one name on a hundred thousand rows (or none on them) is still one pass.
        let mut seen: HashMap<&str, std::collections::HashSet<usize>> = HashMap::new();
        for (r, &o) in recs.iter().zip(owner) {
            seen.entry(r.name.joined.as_str()).or_default().insert(o);
        }
        seen.into_iter().map(|(k, v)| (k.to_string(), v.len() as u32)).collect()
    };
    let b_joined = firms(&rb, &ob);
    let a_joined = firms(&ra, &oa);

    // The other columns, made ready.
    let mut prepared = Vec::new();
    for f in &recipe.fields {
        let va = a.column(&f.a).ok_or_else(|| format!("A has no column {}.", f.a))?;
        let vb = b.column(&f.b).ok_or_else(|| format!("B has no column {}.", f.b))?;
        prepared.push((fields::prepare(&f.compare, va), fields::prepare(&f.compare, vb)));
    }

    // Anchors: names the same on both sides and held by one firm on each.
    // Among them, sizes give the units between the two tables.
    let mut by_joined: HashMap<&str, usize> = HashMap::new();
    for (j, r) in rb.iter().enumerate() {
        if b_joined[r.name.joined.as_str()] == 1 && !r.name.joined.is_empty() {
            by_joined.insert(r.name.joined.as_str(), j);
        }
    }
    let mut anchors: Vec<(usize, usize)> = ra
        .iter()
        .enumerate()
        .filter(|(_, r)| a_joined[r.name.joined.as_str()] == 1)
        .filter_map(|(i, r)| by_joined.get(r.name.joined.as_str()).map(|&j| (i, j)))
        .collect();
    // One anchor for each pair of records, however many names they share.
    let mut seen_pairs = std::collections::HashSet::new();
    anchors.retain(|&(i, j)| seen_pairs.insert((oa[i], ob[j])));
    let mut offsets_found = Vec::new();
    let mut offsets = Vec::new();
    for (f, (pa, pb)) in recipe.fields.iter().zip(&prepared) {
        let mut off = 0.0;
        if let (Compare::Ratio { offset, .. }, fields::Prepared::Number(x), fields::Prepared::Number(y)) = (&f.compare, pa, pb) {
            if let Some(o) = offset {
                off = *o;
            } else {
                let mut d: Vec<f64> = anchors.iter().filter_map(|&(i, j)| Some(x[oa[i]]? - y[ob[j]]?)).collect();
                if d.len() >= 10 {
                    d.sort_by(f64::total_cmp);
                    let median = d[d.len() / 2];
                    // A power of a thousand, nearly: thousands against millions.
                    let k = (median / 3.0).round() * 3.0;
                    off = if (median - k).abs() < 0.3 { k } else { median };
                }
                offsets_found.push((format!("{} / {}", f.a, f.b), off, d.len()));
            }
        }
        offsets.push(off);
    }

    // The comparisons, in order: name, legal form, descriptors, then fields.
    // How firm-like the names are (legal forms, descriptors). Products and
    // papers have neither: those comparisons say nothing there, and the firm
    // shape of the name's agreement does not hold.
    let firm = name::firm_score(&a.names, &b.names);
    let t = knowledge::tuning::TUNING;
    let firm_weight = ((firm - t.firm_none) / (t.firm_full - t.firm_none)).clamp(0.0, 1.0);
    let firm_words = firm_weight > 0.0;
    let levels_of = |i: usize, j: usize| -> Vec<Option<u8>> {
        let (x, y) = (&ra[i], &rb[j]);
        let s = words::similarity(&lex, x, y);
        let shared = b_joined.get(x.name.joined.as_str()).copied().unwrap_or(0) > 1;
        let mut v = Vec::with_capacity(3 + prepared.len());
        v.push(Some(name_level(s, rules.initials && words::acronym(x, y), shared)));
        v.push(match name::legal(&x.name, &y.name) {
            _ if !rules.legal_form || !firm_words => None,
            name::Legal::Same => Some(0),
            name::Legal::Compatible => Some(1),
            name::Legal::Conflict => Some(2),
            name::Legal::Absent => None,
        });
        v.push(match name::descriptors(&x.name, &y.name) {
            _ if !rules.descriptors || !firm_words => None,
            name::Descriptors::Same => Some(0),
            name::Descriptors::Extra => Some(1),
            name::Descriptors::Conflict => Some(2),
        });
        for ((f, (pa, pb)), off) in recipe.fields.iter().zip(&prepared).zip(&offsets) {
            v.push(match (&f.compare, pa, pb) {
                // A name with years of its own compares those.
                (Compare::Period { gap }, fields::Prepared::Span(x), fields::Prepared::Span(y)) => fields::period_level(*gap, sa[i].or(x[oa[i]]), sb[j].or(y[ob[j]])),
                _ => fields::level(&f.compare, pa, oa[i], pb, ob[j], *off),
            });
        }
        for (_, by_a) in &given {
            v.push(helpers::level(by_a, oa[i], ob[j]));
        }
        if groups {
            v.push(Some((ga[i] || gb[j]) as u8));
        }
        v
    };
    let mut labels: Vec<(String, Vec<String>)> = vec![
        ("name".into(), NAME_LEVELS.iter().map(|s| s.to_string()).collect()),
        (LEGAL_FORM.into(), vec!["the same".into(), "compatible".into(), "in conflict".into()]),
        (DESCRIPTORS.into(), vec!["the same".into(), "one has more".into(), "different".into()]),
    ];
    for f in &recipe.fields {
        let label = if f.a == f.b { f.a.clone() } else { format!("{} / {}", f.a, f.b) };
        // The numbers in the names are told apart from the names themselves.
        let label = if matches!(f.compare, Compare::Numbers) { format!("numbers in {label}") } else { label };
        labels.push((label, f.compare.labels()));
    }
    for (label, _) in &given {
        labels.push((label.clone(), helpers::LEVELS.iter().map(|s| s.to_string()).collect()));
    }
    if groups {
        labels.push(("names met".into(), vec!["own names".into(), "a group's name".into()]));
    }
    let sizes: Vec<usize> = labels.iter().map(|(_, l)| l.len()).collect();

    // Candidates: by name, and by any identifier both sides carry.
    let mut ident: HashMap<String, Vec<u32>> = HashMap::new();
    for (f, (_, pb)) in recipe.fields.iter().zip(&prepared) {
        if let (Compare::Identifier, fields::Prepared::Text(y)) = (&f.compare, pb) {
            for (j, &o) in ob.iter().enumerate() {
                if let Some(v) = &y[o] {
                    ident.entry(format!("{}:{}", f.b, id_block(v))).or_default().push(j as u32);
                }
            }
        }
    }
    ident.retain(|_, v| v.len() <= 20);
    let extra = |i: usize| -> Vec<u32> {
        let mut out = Vec::new();
        for (f, (pa, _)) in recipe.fields.iter().zip(&prepared) {
            if let (Compare::Identifier, fields::Prepared::Text(x)) = (&f.compare, pa) {
                if let Some(v) = &x[oa[i]] {
                    if let Some(js) = ident.get(&format!("{}:{}", f.b, id_block(v))) {
                        out.extend_from_slice(js);
                    }
                }
            }
        }
        // Each record a helper gives, by its name most like this one.
        for (_, by_a) in &given {
            for &(rec, _) in by_a.get(&oa[i]).into_iter().flatten() {
                let near = rows_of_b[rec].iter().copied().max_by(|&x, &y| words::similarity(&lex, &ra[i], &rb[x as usize]).total_cmp(&words::similarity(&lex, &ra[i], &rb[y as usize])).then(y.cmp(&x)));
                out.extend(near);
            }
        }
        out
    };
    let cands = words::candidates(&lex, &ra, &rb, recipe.per_record.max(1), &extra);
    // For each pair of records, the pair of their names most alike.
    let mut best: HashMap<(usize, usize), (f64, usize, usize)> = HashMap::new();
    let found: Vec<(usize, usize, f64)> = cands
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, v)| v.iter().map(move |&j| (i, j as usize)).collect::<Vec<_>>())
        .map(|(i, j)| (i, j, words::similarity(&lex, &ra[i], &rb[j])))
        .collect();
    for (i, j, s) in found {
        let e = best.entry((oa[i], ob[j])).or_insert((-1.0, i, j));
        if s > e.0 {
            *e = (s, i, j);
        }
    }
    // Pairs the user confirmed are scored, candidates or not.
    if !recipe.confirmed.is_empty() {
        let mut rows_of_a: Vec<Vec<usize>> = vec![Vec::new(); a.names.len()];
        for (i, &o) in oa.iter().enumerate() {
            rows_of_a[o].push(i);
        }
        for &(x, y) in &recipe.confirmed {
            if best.contains_key(&(x, y)) || x >= rows_of_a.len() || y >= rows_of_b.len() {
                continue;
            }
            let mut top: Option<(f64, usize, usize)> = None;
            for &i in &rows_of_a[x] {
                for &j in &rows_of_b[y] {
                    let s = words::similarity(&lex, &ra[i], &rb[j as usize]);
                    if top.is_none_or(|t| s > t.0) {
                        top = Some((s, i, j as usize));
                    }
                }
            }
            if let Some(t) = top {
                best.insert((x, y), t);
            }
        }
    }
    let mut pairs: Vec<(usize, usize)> = best.into_values().map(|(_, i, j)| (i, j)).collect();
    pairs.sort_unstable();
    let scored: Vec<Vec<Option<u8>>> = pairs.par_iter().map(|&(i, j)| levels_of(i, j)).collect();

    // Unrelated pairs, drawn at random, say how often each level turns up by chance.
    let random = model::random_pairs(ra.len(), rb.len(), 200_000);
    // (Name rows drawn at random stand for record pairs drawn at random.)
    let chance: Vec<Vec<Option<u8>>> = random.par_iter().map(|&(i, j)| levels_of(i, j)).collect();

    // What the anchors say about every comparison but the name.
    let anchored: Vec<Vec<Option<u8>>> = anchors.par_iter().map(|&(i, j)| levels_of(i, j)).collect();
    let mut fixed: Vec<Option<Vec<f64>>> = sizes.iter().enumerate().map(|(k, &n)| if k == 0 { None } else { model::counted(&anchored, k, n, 30) }).collect();
    // A pair of known meaning: m from the anchors with its usual shape as a
    // prior, however few the anchors (with many, the anchors dominate).
    let alpha0 = knowledge::tuning::TUNING.alpha0;
    for (k, f) in recipe.fields.iter().enumerate() {
        let Some(shape) = f.prior.as_ref().filter(|s| s.len() == sizes[k + 3]) else { continue };
        let mut c: Vec<f64> = shape.iter().map(|x| x * alpha0).collect();
        for p in &anchored {
            if let Some(l) = p[k + 3] {
                c[l as usize] += 1.0;
            }
        }
        let t: f64 = c.iter().sum();
        fixed[k + 3] = Some(c.iter().map(|x| x / t).collect());
    }
    // Anchors are own names by how they are found, so they cannot say how
    // often a group's name meets among links: EM does.
    if groups {
        let k = sizes.len() - 1;
        fixed[k] = None;
    }
    // The name's m: from candidates whose identifier agrees, which are links
    // almost always and whose names are no more alike than any link's; else
    // EM, held near the shape names of one firm take in two sources.
    // (Not a helper's pairs: a helper may give pairs whose names are
    // unrelated, which no identifier would, and the name's m would sink.)
    let ident_k: Vec<usize> = recipe.fields.iter().enumerate().filter(|(_, f)| f.compare == Compare::Identifier).map(|(k, _)| k + 3).collect();
    let labelled: Vec<Vec<Option<u8>>> = scored.iter().filter(|v| ident_k.iter().any(|&k| v[k] == Some(0))).cloned().collect();
    fixed[0] = model::counted(&labelled, 0, sizes[0], 50);
    let mut prior: Vec<Option<(Vec<f64>, f64)>> = vec![None; sizes.len()];
    // How the name's levels fall among true links, as measured on firms
    // linked across two sources: the starting shape for EM.
    // It weighs as much as the names are firms'.
    if firm_words {
        // A Dirichlet prior of weight α₀ × firm score, α₀ a multiple of |A|.
        prior[0] = Some((knowledge::get().shapes.name.clone(), t.name_alpha0 * a.names.len() as f64 * firm));
    }
    let mut fit = model::fit(&scored, &chance, &sizes, &fixed, &prior, a.names.len() as f64 * b.names.len() as f64, &[(0, vec![0, 1, 2, 3, 4, 5])]);
    // Links confirmed among pairs drawn at random say how often each level
    // turns up among links: m leans their way, by as many answers as there are.
    {
        let at: HashMap<(usize, usize), usize> = pairs.iter().enumerate().map(|(k, &(i, j))| ((oa[i], ob[j]), k)).collect();
        let yes: HashSet<(usize, usize)> = recipe.confirmed.iter().copied().collect();
        let seen: Vec<&Vec<Option<u8>>> = recipe.sampled.iter().filter(|p| yes.contains(p)).filter_map(|p| at.get(p)).map(|&k| &scored[k]).collect();
        feedback::lean(&mut fit.m, &seen);
    }
    let mut comparisons: Vec<Comparison> = labels
        .into_iter()
        .enumerate()
        .map(|(k, (label, ls))| Comparison {
            label,
            levels: ls
                .into_iter()
                .enumerate()
                .map(|(l, label)| {
                    let (m, u) = (fit.m[k][l], fit.u[k][l]);
                    Level { label, m, u, bits: (m / u).log2() }
                })
                .collect(),
        })
        .collect();
    // A name more alike never counts for less: EM on one comparison can bend
    // the order, so the name's levels are pooled where they would.
    // A name the same as several firms' in B still beats one only nearly
    // alike: the nearly alike is right only if every firm of that very name
    // is wrong.
    monotone(&mut comparisons[0].levels, &[0, 2, 3, 4, 6, 7]);
    if comparisons[0].levels[1].bits < comparisons[0].levels[2].bits {
        comparisons[0].levels[1].bits = comparisons[0].levels[2].bits;
    }
    if comparisons[0].levels[1].bits > comparisons[0].levels[0].bits {
        comparisons[0].levels[1].bits = comparisons[0].levels[0].bits;
    }
    // Initials are ambiguous ("ABC"); they never count for more than many
    // words alike.
    if comparisons[0].levels[5].bits > comparisons[0].levels[4].bits {
        comparisons[0].levels[5].bits = comparisons[0].levels[4].bits;
    }
    // The user's choices among a record's candidates say how much each
    // comparison should count.
    let mut before: Option<Vec<f64>> = None;
    {
        let at: HashMap<(usize, usize), usize> = pairs.iter().enumerate().map(|(k, &(i, j))| ((oa[i], ob[j]), k)).collect();
        let labels: Vec<&str> = comparisons.iter().map(|c| c.label.as_str()).collect();
        let parts = |a: usize, b: usize| -> Option<Vec<f64>> { at.get(&(a, b)).map(|&k| scored[k].iter().enumerate().map(|(c, l)| l.map_or(0.0, |l| comparisons[c].levels[l as usize].bits)).collect()) };
        let w = feedback::weigh(&recipe.choices, &labels, &parts);
        if w.iter().any(|x| (x - 1.0).abs() > 1e-9) {
            before = Some(scored.iter().map(|v| v.iter().enumerate().map(|(c, l)| l.map_or(0.0, |l| comparisons[c].levels[l as usize].bits)).sum::<f64>()).collect::<Vec<f64>>());
        }
        for (c, x) in comparisons.iter_mut().zip(&w) {
            for l in c.levels.iter_mut() {
                l.bits *= x;
            }
        }
    }
    let comparisons = comparisons;
    // Reweighed, the scores keep their meaning: one shift for all, so the
    // links expected among the candidates are as many as before.
    let shift = match &before {
        Some(old) => {
            let now: Vec<f64> = scored.iter().map(|v| v.iter().enumerate().map(|(c, l)| l.map_or(0.0, |l| comparisons[c].levels[l as usize].bits)).sum::<f64>()).collect();
            let expected = |xs: &[f64], d: f64| xs.iter().map(|x| 1.0 / (1.0 + (-(fit.prior_bits + x + d)).exp2())).sum::<f64>();
            let target = expected(old, 0.0);
            let (mut lo, mut hi) = (-64.0, 64.0);
            for _ in 0..60 {
                let mid = (lo + hi) / 2.0;
                if expected(&now, mid) < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (lo + hi) / 2.0
        }
        None => 0.0,
    };
    let bits_of = |levels: &[Option<u8>]| -> f64 {
        fit.prior_bits + shift + levels.iter().enumerate().map(|(k, l)| l.map_or(0.0, |l| comparisons[k].levels[l as usize].bits)).sum::<f64>()
    };

    let alike: Vec<f64> = pairs.par_iter().map(|&(i, j)| words::similarity(&lex, &ra[i], &rb[j])).collect();
    let mut all: Vec<Link> = pairs
        .iter()
        .zip(scored)
        .zip(alike)
        .map(|((&(a, b), levels), similarity)| {
            // Levels pooled to one weight tie many pairs: the names' own
            // likeness orders them, by at most a hundredth of a bit.
            let bits = bits_of(&levels) + 0.01 * similarity;
            Link { a: oa[a], b: ob[b], bits, probability: 1.0 / (1.0 + (-bits).exp2()), margin: None, similarity, levels }
        })
        .collect();
    feedback::apply(&mut all, &recipe.confirmed, &recipe.rejected);
    let candidates = all.len();
    let shortlist = feedback::shortlist(&all, 3);
    let links = choose(&mut all, recipe.cardinality);
    Ok(Outcome { links, comparisons, prior_bits: fit.prior_bits, candidates, shortlist, offsets: offsets_found })
}

/// Pools neighbouring levels (in `order`, most alike first) until their bits
/// never rise going down.
fn monotone(levels: &mut [Level], order: &[usize]) {
    let mut blocks: Vec<(f64, usize)> = Vec::new();
    for &l in order {
        blocks.push((levels[l].bits, 1));
        while blocks.len() >= 2 {
            let (b2, n2) = blocks[blocks.len() - 1];
            let (b1, n1) = blocks[blocks.len() - 2];
            if b2 <= b1 {
                break;
            }
            blocks.pop();
            let last = blocks.len() - 1;
            blocks[last] = ((b1 * n1 as f64 + b2 * n2 as f64) / (n1 + n2) as f64, n1 + n2);
        }
    }
    let mut k = 0;
    for (b, n) in blocks {
        for _ in 0..n {
            levels[order[k]].bits = b;
            k += 1;
        }
    }
}

/// Keeps the links the cardinality allows, each with its margin over the
/// runner-up for the same record.
fn choose(all: &mut [Link], cardinality: Cardinality) -> Vec<Link> {
    all.sort_by(|x, y| y.bits.total_cmp(&x.bits).then(y.similarity.total_cmp(&x.similarity)).then(x.a.cmp(&y.a)).then(x.b.cmp(&y.b)));
    // Runner-up for each record of A, and of B.
    let mut best_a: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut best_b: HashMap<usize, Vec<f64>> = HashMap::new();
    for l in all.iter() {
        let e = best_a.entry(l.a).or_default();
        if e.len() < 2 {
            e.push(l.bits);
        }
        let e = best_b.entry(l.b).or_default();
        if e.len() < 2 {
            e.push(l.bits);
        }
    }
    let margin = |own: &Vec<f64>, bits: f64| -> Option<f64> { if own.len() < 2 { None } else if own[0] == bits { Some(bits - own[1]) } else { Some(bits - own[0]) } };
    let mut out = Vec::new();
    match cardinality {
        Cardinality::ManyToOne => {
            let mut used = std::collections::HashSet::new();
            for l in all.iter() {
                if used.insert(l.a) {
                    let mut l = l.clone();
                    l.margin = margin(&best_a[&l.a], l.bits);
                    out.push(l);
                }
            }
        }
        Cardinality::OneToOne => {
            let (mut ua, mut ub) = (std::collections::HashSet::new(), std::collections::HashSet::new());
            for l in all.iter() {
                if !ua.contains(&l.a) && !ub.contains(&l.b) {
                    ua.insert(l.a);
                    ub.insert(l.b);
                    let mut l = l.clone();
                    let (ma, mb) = (margin(&best_a[&l.a], l.bits), margin(&best_b[&l.b], l.bits));
                    l.margin = match (ma, mb) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (x, y) => x.or(y),
                    };
                    out.push(l);
                }
            }
        }
        Cardinality::ManyToMany => {
            for l in all.iter() {
                let mut l = l.clone();
                l.margin = margin(&best_a[&l.a], l.bits);
                out.push(l);
            }
        }
    }
    out.sort_by(|x, y| x.a.cmp(&y.a).then(y.bits.total_cmp(&x.bits)).then(x.b.cmp(&y.b)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_id_is_found_by_all_of_it() {
        let c = Compare::Identifier;
        let (a, b) = (fields::prepare(&c, &Values::Text(vec![Some("001690".into())])), fields::prepare(&c, &Values::Text(vec![Some("1690.0".into())])));
        let (fields::Prepared::Text(a), fields::Prepared::Text(b)) = (a, b) else { panic!() };
        assert_eq!(id_block(a[0].as_deref().unwrap()), "1690");
        assert_eq!(id_block(a[0].as_deref().unwrap()), id_block(b[0].as_deref().unwrap()));
        assert_eq!(id_block("03783310"), id_block("037833100"));
    }

    #[test]
    fn a_short_id_alone_finds_its_record() {
        // Names that share no word: only the GVKEY, written two ways, joins them.
        let a = Side { names: vec!["Zyx Quorn".into()], aliases: Vec::new(), columns: vec![("gvkey".into(), Values::Text(vec![Some("001690".into())]))] };
        let mut names: Vec<String> = (0..30).map(|i| format!("Other Firm {i}")).collect();
        let mut keys: Vec<Option<String>> = (0..30).map(|i| Some(format!("{}.0", 5000 + i))).collect();
        names.push("Plumb Vexing".into());
        keys.push(Some("1690.0".into()));
        let b = Side { names, aliases: Vec::new(), columns: vec![("gvkey".into(), Values::Text(keys))] };
        let recipe = Recipe { fields: vec![Field { a: "gvkey".into(), b: "gvkey".into(), compare: Compare::Identifier, prior: None }], ..Recipe::default() };
        let o = run(&a, &b, &recipe).unwrap();
        assert!(o.links.iter().chain(&o.shortlist).any(|l| l.a == 0 && l.b == 30), "{:?}", o.links);
    }

    fn side(names: &[&str], state: &[&str]) -> Side {
        Side { names: names.iter().map(|s| s.to_string()).collect(), aliases: Vec::new(), columns: vec![("state".into(), Values::Text(state.iter().map(|s| Some(s.to_string())).collect()))] }
    }

    #[test]
    fn a_second_column_tells_two_like_names_apart() {
        let mut an = vec![];
        let mut bn = vec![];
        let mut sa = vec![];
        let mut sb = vec![];
        // Firms with names of their own, to learn from.
        let states = ["CA", "NY", "TX", "IL", "OH", "WA", "MA", "GA"];
        for i in 0..400 {
            let w = format!("Zq{}x{}", (b'a' + (i % 26) as u8) as char, i);
            an.push(format!("{w} Holdings Inc"));
            bn.push(format!("{w} Holdings Corp"));
            sa.push(states[i % 8]);
            sb.push(states[i % 8]);
        }
        an.push("First National Bank".into());
        sa.push("TX");
        bn.push("First National Bank".into());
        sb.push("CA");
        bn.push("First National Bank".into());
        sb.push("TX");
        let a = side(&an.iter().map(|s| s.as_str()).collect::<Vec<_>>(), &sa);
        let b = side(&bn.iter().map(|s| s.as_str()).collect::<Vec<_>>(), &sb);
        let recipe = Recipe { fields: vec![Field { a: "state".into(), b: "state".into(), compare: Compare::Place, prior: None }], ..Recipe::default() };
        let out = run(&a, &b, &recipe).unwrap();
        let bank = out.links.iter().find(|l| l.a == 400).unwrap();
        assert_eq!(bank.b, 401, "the bank in Texas");
        assert!(out.links.iter().filter(|l| l.a < 400).all(|l| l.a == l.b && l.probability > 0.9));
        let parts = out.explain(bank);
        assert_eq!(parts[0].comparison, "name");
        assert!(parts.iter().any(|p| p.comparison == "state" && p.bits > 0.0));
    }

    fn years(names: &[String], years: &[String]) -> Side {
        Side { names: names.to_vec(), aliases: vec![Vec::new(); names.len()], columns: vec![("years".into(), Values::Text(years.iter().map(|s| Some(s.clone())).collect()))] }
    }

    #[test]
    fn an_old_name_matches_deals_of_its_time_and_a_helper_finds_what_names_cannot() {
        let mut an: Vec<String> = (0..400).map(|i| format!("Zq{i}w Holdings Inc")).collect();
        let mut bn = an.clone();
        let mut ay = vec!["1990/2000".to_string(); 400];
        let mut by = ay.clone();
        // A bank's old name, used by the firm it became in the 1990s, and
        // later by an unrelated firm.
        an.push("Chase Mercantile Corp".into());
        ay.push("1995/1998".into());
        bn.push("Morgan Mercantile Group".into());
        by.push("1960/2020".into());
        bn.push("Chase Mercantile Corp".into());
        by.push("2012/2020".into());
        // A lender whose name shares nothing with the firm a helper says it is.
        an.push("Qx Leasing".into());
        ay.push("1995/1998".into());
        let a = years(&an, &ay);
        let mut b = years(&bn, &by);
        b.aliases[400].push(Alias { name: "Chase Mercantile Corp".into(), period: Some("1990/2000".into()), group: false });
        let recipe = Recipe { fields: vec![Field { a: "years".into(), b: "years".into(), compare: Compare::Period { gap: 3.0 }, prior: None }], ..Recipe::default() };
        let mut pairs: Vec<Given> = (0..400).step_by(2).map(|i| Given { a: i, b: i, sure: true }).collect();
        pairs.push(Given { a: 401, b: 7, sure: true });
        let out = run_with(&a, &b, &recipe, &[Links { label: "helper".into(), pairs }]).unwrap();
        assert_eq!(out.links.iter().find(|l| l.a == 400).unwrap().b, 400, "the firm that went by the name then");
        assert_eq!(out.links.iter().find(|l| l.a == 401).map(|l| l.b), Some(7), "found through the helper");
        // A group's name is not the record's own.
        let mut g = a.clone();
        g.aliases[0].push(Alias { name: "Parent Co".into(), period: None, group: true });
        assert!(g.own_names().aliases[0].is_empty());
    }
}
