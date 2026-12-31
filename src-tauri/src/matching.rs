//! Match: links the records of one dataset to those of another (firms,
//! people, products...), by name and any other columns that help (the
//! engine is `crates/match`). A match is a session kept in
//! memory while its tab is open: the two tables, the answers given so far
//! and the last result. Answers name rows of the tables as loaded, so they
//! hold only for this session; what is saved names firms by their values.
//!
//! Knowledge a person adds (tables of names keyed by an identifier, and
//! matches they confirmed) is kept as packs in frds's data folder, never in
//! a project, since it may hold licensed names. Packs join later matches
//! whose tables have the same kind of identifier.

use crate::engine::{self, Format};
use crate::error::{Error, Result};
use frds_match::knowledge::packs;
use frds_match::{auto, feedback, Cardinality, Field, Link, Outcome, Recipe, Rules, Table, Values};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Links at least this likely are "sure"; at least a half, "likely".
const SURE: f64 = 0.95;
/// How many columns of a record a question shows.
const SHOWN_COLUMNS: usize = 8;

/// The matches open, and where packs are kept.
pub struct Matches {
    pub packs: PathBuf,
    sessions: Mutex<HashMap<u64, Arc<Mutex<Session>>>>,
    next: AtomicU64,
    /// Tables read lately, by path, with the file's stamp: setting a match up
    /// reads them once.
    read: Mutex<Vec<(PathBuf, String, Arc<Table>)>>,
}

/// How a person set a match up. Everything is optional: left alone, the
/// engine decides.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Setup {
    /// The columns of names, A's and B's.
    pub names: Option<[String; 2]>,
    /// The columns that identify each record, A's and B's (for the pairs saved).
    pub keys: [Option<String>; 2],
    /// The pairs of columns to compare besides the names; None lets the
    /// engine find them.
    pub fields: Option<Vec<[String; 2]>>,
    /// Other tables of the project to use in this match only.
    pub helpers: Vec<PathBuf>,
    /// Packs left out.
    pub off: Vec<String>,
    pub cardinality: Cardinality,
    pub rules: Rules,
    /// A match of the same two files whose answers carry over.
    pub answers_from: Option<u64>,
}

/// What a match of two files would do, for the page that sets it up.
#[derive(Serialize)]
pub struct PlanOut {
    pub plan: auto::Plan,
    pub rows: [usize; 2],
    /// Each pack installed, and whether it would join this match.
    pub packs: Vec<PackFit>,
}

#[derive(Serialize)]
pub struct PackFit {
    pub id: String,
    /// The file it was kept from, or "" for answers kept.
    pub name: String,
    /// How its table joins these two, for a table of names.
    pub connects: Option<auto::Connects>,
    pub description: String,
    pub kind: &'static str,
    /// Why it would not join, if it would not.
    pub unused: Option<String>,
}

struct Session {
    paths: [PathBuf; 2],
    a: Table,
    b: Table,
    helpers: Vec<Table>,
    trusted: Vec<String>,
    attached: Vec<String>,
    off: Vec<String>,
    /// The tables of the project the person added to this match.
    extra: Vec<Table>,
    keys: [Option<usize>; 2],
    recipe: Recipe,
    outcome: Outcome,
    report: Vec<String>,
    names: [Option<usize>; 2],
    rounds: u64,
}

impl Matches {
    pub fn new(packs: PathBuf) -> Matches {
        Matches { packs, sessions: Mutex::default(), next: AtomicU64::new(1), read: Mutex::default() }
    }

    /// A table, read again only if its file changed since.
    fn table(&self, path: &Path) -> Result<Arc<Table>> {
        let stamp = stamp(path).to_string();
        if let Ok(read) = self.read.lock() {
            if let Some((_, _, t)) = read.iter().find(|(p, s, _)| p == path && *s == stamp) {
                return Ok(t.clone());
            }
        }
        let t = Arc::new(load(path)?);
        if let Ok(mut read) = self.read.lock() {
            read.retain(|(p, _, _)| p != path);
            read.insert(0, (path.to_path_buf(), stamp, t.clone()));
            read.truncate(4);
        }
        Ok(t)
    }

    fn session(&self, id: u64) -> Result<Arc<Mutex<Session>>> {
        self.sessions.lock().map_err(|_| Error::Other("match state poisoned".into()))?.get(&id).cloned().ok_or_else(|| Error::Other(crate::t!("match.error.gone")))
    }
}

/// What a match found, for the page's top.
#[derive(Serialize)]
pub struct Summary {
    pub id: u64,
    pub files: [String; 2],
    pub rows: [usize; 2],
    /// What was compared, in words ("name: company ↔ conm", "state").
    pub compared: Vec<String>,
    /// The comparisons a person may name as what decided a pick.
    pub reasons: Vec<String>,
    /// Records of A not yet answered, by how sure their link is; with
    /// `answered`, each record is counted once.
    pub sure: usize,
    pub likely: usize,
    pub unsure: usize,
    pub unmatched: usize,
    /// Records answered so far, and how many of those were matched.
    pub answered: usize,
    pub confirmed: usize,
    /// Word swaps learned from the answers ("intl = international").
    pub learned: Vec<String>,
    /// Packs that apply to this match: id, what it is, and whether it is on.
    pub packs: Vec<PackUse>,
    /// The tables of the project used in this match only.
    pub helpers: Vec<String>,
    /// The columns of names and of keys, A's and B's.
    pub names: [String; 2],
    pub keys: [Option<String>; 2],
    /// How the engine read the tables and what it did, line by line.
    pub report: Vec<String>,
    pub seconds: f64,
}

#[derive(Serialize)]
pub struct PackUse {
    pub id: String,
    /// The file it was kept from, or "" for answers kept.
    pub name: String,
    pub description: String,
    pub on: bool,
}

/// A page of links.
#[derive(Serialize)]
pub struct Page {
    pub total: usize,
    pub rows: Vec<Row>,
}

#[derive(Serialize)]
pub struct Row {
    pub a_row: usize,
    pub a_name: String,
    pub a_key: Option<String>,
    pub b_row: Option<usize>,
    pub b_name: Option<String>,
    pub b_key: Option<String>,
    pub probability: Option<f64>,
    /// "sure", "likely", "unsure", "unmatched", or "checked" for one a person answered.
    pub band: &'static str,
}

/// A record of A to check, with its best candidates.
#[derive(Serialize)]
pub struct Question {
    pub a_row: usize,
    /// Drawn at random (the engine learns from these) rather than in doubt.
    pub drawn: bool,
    pub record: Vec<(String, String)>,
    pub candidates: Vec<Candidate>,
}

#[derive(Serialize)]
pub struct Candidate {
    pub b_row: usize,
    pub record: Vec<(String, String)>,
    pub probability: f64,
    /// What counted for and against: comparison, how it came out, bits.
    pub why: Vec<(String, String, f64)>,
}

/// An installed pack, for the knowledge list.
#[derive(Serialize)]
pub struct PackInfo {
    pub id: String,
    pub description: String,
    pub licence: String,
    pub attach: Vec<String>,
    pub kind: &'static str,
}

/// Reads a dataset as text columns, through frds's own readers. Every
/// value is kept as written (identifiers keep their leading zeros).
pub fn load(path: &Path) -> Result<Table> {
    let conn = engine::offline_connection()?;
    let p = engine::file_literal(path);
    let format = Format::from_path(path).or_else(|| crate::rows::loadable(path)).ok_or_else(|| Error::Unsupported(path.display().to_string()))?;
    match format {
        Format::Csv | Format::Tsv => {
            let delim = if format == Format::Tsv { ", delim='\\t'" } else { "" };
            let tries = ["", ", encoding='latin-1'", ", null_padding=true, strict_mode=false, ignore_errors=true", ", null_padding=true, strict_mode=false, ignore_errors=true, encoding='latin-1'"];
            let mut last = None;
            for t in tries {
                match conn.execute_batch(&format!("CREATE OR REPLACE TABLE t AS SELECT * FROM read_csv({p}, all_varchar=true, sample_size=-1{delim}{t})")) {
                    Ok(()) => {
                        last = None;
                        break;
                    }
                    Err(e) => last = Some(e),
                }
            }
            if let Some(e) = last {
                return Err(e.into());
            }
        }
        Format::Parquet | Format::Json => conn.execute_batch(&format!("CREATE TABLE t AS SELECT * FROM {}", engine::source_sql(path, format)))?,
        Format::Query => return Err(Error::Unsupported(path.display().to_string())),
        _ => {
            crate::rows::load(&conn, "t", path)?;
        }
    }
    let columns = engine::describe(&conn, "t")?;
    let mut out = Vec::new();
    for c in columns {
        let mut stmt = conn.prepare(&format!("SELECT CAST({} AS VARCHAR) FROM t", engine::ident(&c.name)))?;
        let values: Vec<Option<String>> = stmt
            .query_map([], |r| r.get::<_, Option<String>>(0))?
            .map(|v| v.map(|v| v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())))
            .collect::<std::result::Result<_, _>>()?;
        out.push((c.name, Values::Text(values)));
    }
    let label = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    Ok(Table { label, columns: out })
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
}

fn band(p: f64) -> &'static str {
    if p >= SURE {
        "sure"
    } else if p >= 0.5 {
        "likely"
    } else {
        "unsure"
    }
}

/// Whether a comparison ever counts: one whose levels all weigh nothing
/// (legal forms, for names that are not firms') is left out of what is shown.
fn counts(c: &frds_match::Comparison) -> bool {
    c.levels.iter().any(|l| l.bits.abs() > 0.05)
}

/// Runs (or reruns) the engine on a session's tables and answers.
fn run(s: &mut Session) -> Result<()> {
    let mut recipe = s.recipe.clone();
    recipe.trusted = s.trusted.clone();
    let (o, _, _, report) = auto(&s.a, &s.b, &s.helpers, &recipe).map_err(Error::Other)?;
    s.outcome = o;
    s.report = report;
    Ok(())
}

fn attach(dir: &Path, s: &mut Session) {
    // The person's own tables come first: a pack's table of the same name gives way.
    s.helpers = s.extra.clone();
    let (_, trusted, attached) = packs::attach_except(dir, &s.off, &s.a, &s.b, &mut s.helpers, &|p| load(p).map_err(|e| e.to_string()));
    s.trusted = trusted;
    s.attached = attached;
}

fn summary(id: u64, s: &Session, dir: &Path, seconds: f64) -> Summary {
    let n = s.a.rows();
    let best = best_links(&s.outcome.links);
    let checked: HashSet<usize> = s.recipe.choices.iter().map(|c| c.a).collect();
    // An answered record counts as answered only, as in the list and the
    // saved links: an answer wins over the model.
    let (mut sure, mut likely, mut unsure) = (0, 0, 0);
    for l in best.values().filter(|l| !checked.contains(&l.a)) {
        match band(l.probability) {
            "sure" => sure += 1,
            "likely" => likely += 1,
            _ => unsure += 1,
        }
    }
    let col = |t: &Table, k: Option<usize>| k.map(|k| t.columns[k].0.clone()).unwrap_or_default();
    let compared: Vec<String> = s
        .outcome
        .comparisons
        .iter()
        .filter(|c| counts(c) && c.label != frds_match::LEGAL_FORM && c.label != frds_match::DESCRIPTORS)
        .map(|c| if c.label == "name" { format!("{} ↔ {}", col(&s.a, s.names[0]), col(&s.b, s.names[1])) } else { c.label.clone() })
        .collect();
    let reasons = s.outcome.comparisons.iter().filter(|c| counts(c)).map(|c| c.label.clone()).collect();
    let learned = s.report.iter().find_map(|l| l.strip_prefix("word swaps learned from your answers: ")).map(|l| l.split(", ").map(String::from).collect()).unwrap_or_default();
    let (all, _) = packs::find(dir);
    let packs = all
        .iter()
        .filter(|p| s.attached.contains(&p.id) || s.off.contains(&p.id))
        .map(|p| PackUse { id: p.id.clone(), name: pack_name(p), description: p.description.clone(), on: !s.off.contains(&p.id) })
        .collect();
    let confirmed = s.recipe.choices.iter().filter(|c| c.picked.is_some()).count();
    Summary {
        id,
        files: [file_name(&s.paths[0]), file_name(&s.paths[1])],
        rows: [n, s.b.rows()],
        compared,
        reasons,
        sure,
        likely,
        unsure,
        unmatched: (0..n).filter(|i| !best.contains_key(i) && !checked.contains(i)).count(),
        answered: checked.len(),
        confirmed,
        learned,
        packs,
        helpers: s.extra.iter().map(|t| t.label.clone()).collect(),
        names: [col(&s.a, s.names[0]), col(&s.b, s.names[1])],
        keys: [s.keys[0].map(|k| s.a.columns[k].0.clone()), s.keys[1].map(|k| s.b.columns[k].0.clone())],
        report: s.report.clone(),
        seconds,
    }
}

/// Each record of A's best link.
fn best_links(links: &[Link]) -> HashMap<usize, &Link> {
    let mut best: HashMap<usize, &Link> = HashMap::new();
    for l in links {
        let e = best.entry(l.a).or_insert(l);
        if l.bits > e.bits {
            *e = l;
        }
    }
    best
}

/// What a match of `a` to `b` would compare (with the columns of names the
/// person chose, if any), and which packs would join it.
pub fn plan(m: &Matches, a: &Path, b: &Path, names: Option<[String; 2]>) -> Result<PlanOut> {
    let (ta, tb) = std::thread::scope(|sc| {
        let x = sc.spawn(|| m.table(a));
        let y = m.table(b);
        (x.join().unwrap_or_else(|_| Err(Error::Other("the reader stopped".into()))), y)
    });
    let (ta, tb) = (ta?, tb?);
    let plan = auto::plan(&ta, &tb, names.as_ref()).map_err(Error::Other)?;
    let (all, _) = packs::find(&m.packs);
    let packs = all
        .iter()
        .map(|p| {
            let fit = packs::fit(p, &ta, &tb);
            let memory = p.a_columns.is_some();
            let connects = match &fit {
                Ok(keys) if !memory => p.tables.first().and_then(|t| m.table(t).ok()).map(|t| {
                    // A big pack: how its rows about these two tables join.
                    let cut = packs::cut_to(&ta, &tb, keys, &[&t]);
                    let mut c = auto::connects(&ta, &tb, cut.as_ref().map_or(&*t, |c| &c[0]));
                    c.rows = t.rows();
                    c
                }),
                _ => None,
            };
            let unused = fit.err();
            PackFit { id: p.id.clone(), name: pack_name(p), connects, description: p.description.clone(), kind: if memory { "memory" } else { "names" }, unused }
        })
        .collect();
    Ok(PlanOut { plan, rows: [ta.rows(), tb.rows()], packs })
}

/// The file a pack was kept from ("" for answers kept), as its table is named.
fn pack_name(p: &packs::Pack) -> String {
    if p.a_columns.is_some() {
        return String::new();
    }
    p.tables.first().and_then(|t| t.file_name()).map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| p.id.clone())
}

/// How a table that may help joins a match of `a` to `b`, and whether it
/// could be kept for every match (it has an ID the engine knows).
#[derive(Serialize)]
pub struct HelperOut {
    #[serde(flatten)]
    pub connects: auto::Connects,
    pub keepable: bool,
}

pub fn helper(m: &Matches, a: &Path, b: &Path, h: &Path) -> Result<HelperOut> {
    let (ta, tb, th) = (m.table(a)?, m.table(b)?, m.table(h)?);
    Ok(HelperOut { connects: auto::connects(&ta, &tb, &th), keepable: packs::keys_of(&th).is_ok() })
}

/// Starts a match of `a` against `b`, set up as `setup` says.
pub fn start(m: &Matches, a: &Path, b: &Path, setup: Setup) -> Result<Summary> {
    let t0 = std::time::Instant::now();
    let (ta, tb) = std::thread::scope(|sc| {
        let x = sc.spawn(|| m.table(a));
        let y = m.table(b);
        (x.join().unwrap_or_else(|_| Err(Error::Other("the reader stopped".into()))), y)
    });
    let (mut ta, mut tb) = ((*ta?).clone(), (*tb?).clone());
    ta.label = "A".into();
    tb.label = "B".into();
    if ta.rows() == 0 || tb.rows() == 0 {
        return Err(Error::Other(crate::t!("match.error.empty")));
    }
    let position = |t: &Table, c: &str| t.columns.iter().position(|x| x.0 == c);
    let names = match &setup.names {
        Some([x, y]) => [position(&ta, x), position(&tb, y)],
        None => [auto::name_column(&ta), auto::name_column(&tb)],
    };
    if names[0].is_none() || names[1].is_none() {
        let which = if names[0].is_none() { file_name(a) } else { file_name(b) };
        return Err(Error::Other(crate::t!("match.error.noNames", file = which)));
    }
    let keys = [setup.keys[0].as_deref().and_then(|k| position(&ta, k)), setup.keys[1].as_deref().and_then(|k| position(&tb, k))];
    let mut recipe = Recipe { cardinality: setup.cardinality, rules: setup.rules.clone(), names: setup.names.clone(), ..Recipe::default() };
    if let Some(pairs) = &setup.fields {
        recipe.rules.find_columns = false;
        for [x, y] in pairs {
            let compare = auto::way(&ta, x, &tb, y).map_err(Error::Other)?;
            recipe.fields.push(Field { a: x.clone(), b: y.clone(), compare, prior: None });
        }
    }
    let mut extra = Vec::new();
    for p in &setup.helpers {
        extra.push((*m.table(p)?).clone());
    }
    let mut s = Session {
        paths: [a.to_path_buf(), b.to_path_buf()],
        a: ta,
        b: tb,
        helpers: Vec::new(),
        trusted: Vec::new(),
        attached: Vec::new(),
        off: setup.off,
        extra,
        keys,
        recipe,
        outcome: Outcome::default(),
        report: Vec::new(),
        names,
        rounds: 0,
    };
    if let Some(prev) = setup.answers_from.and_then(|p| m.session(p).ok()) {
        if let Ok(p) = prev.lock() {
            if p.paths == s.paths && p.a.rows() == s.a.rows() && p.b.rows() == s.b.rows() {
                s.recipe.choices = p.recipe.choices.clone();
                s.recipe.confirmed = p.recipe.confirmed.clone();
                s.recipe.rejected = p.recipe.rejected.clone();
                s.recipe.sampled = p.recipe.sampled.clone();
            }
        }
    }
    attach(&m.packs, &mut s);
    run(&mut s)?;
    let id = m.next.fetch_add(1, Ordering::Relaxed);
    let out = summary(id, &s, &m.packs, t0.elapsed().as_secs_f64());
    m.sessions.lock().map_err(|_| Error::Other("match state poisoned".into()))?.insert(id, Arc::new(Mutex::new(s)));
    Ok(out)
}

/// Runs a match again with its answers so far, and packs switched as `off` says.
pub fn rerun(m: &Matches, id: u64, off: Option<Vec<String>>) -> Result<Summary> {
    let t0 = std::time::Instant::now();
    let s = m.session(id)?;
    let mut s = s.lock().map_err(|_| Error::Other("match state poisoned".into()))?;
    if let Some(off) = off {
        if off != s.off {
            s.off = off;
            attach(&m.packs, &mut s);
        }
    }
    run(&mut s)?;
    Ok(summary(id, &s, &m.packs, t0.elapsed().as_secs_f64()))
}

fn name_col(t: &Table, col: Option<usize>) -> Option<&str> {
    col.map(|c| t.columns[c].0.as_str())
}

fn name_of(t: &Table, col: Option<usize>, row: usize) -> String {
    col.and_then(|c| t.columns[c].1.text(row)).unwrap_or_default()
}

/// A page of A's records with their best link, filtered by `band` ("all",
/// "sure", "likely", "unsure", "unmatched", "checked") and by words in either name.
pub fn links(m: &Matches, id: u64, band_of: &str, find: &str, offset: usize, limit: usize) -> Result<Page> {
    let s = m.session(id)?;
    let s = s.lock().map_err(|_| Error::Other("match state poisoned".into()))?;
    let best = best_links(&s.outcome.links);
    let checked: HashMap<usize, Option<usize>> = s.recipe.choices.iter().map(|c| (c.a, c.picked)).collect();
    let find = find.trim().to_lowercase();
    let mut rows = Vec::new();
    for i in 0..s.a.rows() {
        let l = best.get(&i);
        // An answer wins over the model, as in the saved links: the record
        // picked, or none.
        let (b, b_row, probability) = match checked.get(&i) {
            Some(&picked) => ("checked", picked, picked.map(|_| 1.0)),
            None => (l.map_or("unmatched", |l| band(l.probability)), l.map(|l| l.b), l.map(|l| l.probability)),
        };
        if band_of != "all" && band_of != b {
            continue;
        }
        let a_name = name_of(&s.a, s.names[0], i);
        let b_name = b_row.map(|j| name_of(&s.b, s.names[1], j));
        let a_key = s.keys[0].and_then(|k| s.a.columns[k].1.text(i));
        let b_key = s.keys[1].and_then(|k| b_row.and_then(|j| s.b.columns[k].1.text(j)));
        if !find.is_empty() && !a_name.to_lowercase().contains(&find) && !b_name.as_deref().is_some_and(|n| n.to_lowercase().contains(&find)) && !a_key.as_deref().is_some_and(|k| k.to_lowercase().contains(&find)) && !b_key.as_deref().is_some_and(|k| k.to_lowercase().contains(&find)) {
            continue;
        }
        rows.push(Row { a_row: i, a_name, a_key, b_row, b_name, b_key, probability, band: b });
    }
    let total = rows.len();
    let rows = rows.into_iter().skip(offset).take(limit).collect();
    Ok(Page { total, rows })
}

fn record(t: &Table, row: usize, name: Option<usize>) -> Vec<(String, String)> {
    // The name first, then the other columns that have a value.
    let order = name.into_iter().chain((0..t.columns.len()).filter(|&k| Some(k) != name));
    order.filter_map(|k| t.columns[k].1.text(row).map(|v| (t.columns[k].0.clone(), v))).take(SHOWN_COLUMNS).collect()
}

fn question(s: &Session, a_row: usize, drawn: bool) -> Question {
    let o = &s.outcome;
    let candidates = o
        .shortlist
        .iter()
        .filter(|l| l.a == a_row)
        .map(|l| {
            let why = l
                .levels
                .iter()
                .enumerate()
                .filter_map(|(k, lv)| {
                    let c = &o.comparisons[k];
                    let lv = &c.levels[(*lv)? as usize];
                    (lv.bits.abs() > 0.05).then(|| (c.label.clone(), lv.label.clone(), lv.bits))
                })
                .collect();
            Candidate { b_row: l.b, record: record(&s.b, l.b, s.names[1]), probability: l.probability, why }
        })
        .collect();
    Question { a_row, drawn, record: record(&s.a, a_row, s.names[0]), candidates }
}

/// The next `k` records worth a person's look: half drawn at random (the
/// engine learns how much each comparison counts from these), half the
/// links most in doubt.
pub fn ask(m: &Matches, id: u64, k: usize) -> Result<Vec<Question>> {
    let s = m.session(id)?;
    let mut s = s.lock().map_err(|_| Error::Other("match state poisoned".into()))?;
    s.rounds += 1;
    let batch = feedback::batch(&s.outcome.links, &s.recipe, k, s.rounds);
    Ok(batch.into_iter().map(|(a, drawn)| question(&s, a, drawn)).collect())
}

/// One record to check, chosen by the person.
pub fn ask_about(m: &Matches, id: u64, a_row: usize) -> Result<Question> {
    let s = m.session(id)?;
    let s = s.lock().map_err(|_| Error::Other("match state poisoned".into()))?;
    if a_row >= s.a.rows() {
        return Err(Error::Other(crate::t!("match.error.gone")));
    }
    Ok(question(&s, a_row, false))
}

/// Keeps an answer: of the candidates `shown` for record `a_row`, `picked`
/// is the right one, or none is; `reason` is the comparison that decided.
pub fn answer(m: &Matches, id: u64, a_row: usize, shown: Vec<usize>, picked: Option<usize>, reason: Option<String>, drawn: bool) -> Result<()> {
    let s = m.session(id)?;
    let mut s = s.lock().map_err(|_| Error::Other("match state poisoned".into()))?;
    // A second answer about the same record replaces the first: its pick,
    // and what it said of the candidates shown again. A candidate turned
    // down before and not shown this time stays turned down.
    s.recipe.choices.retain(|c| c.a != a_row);
    s.recipe.confirmed.retain(|p| p.0 != a_row);
    s.recipe.rejected.retain(|p| p.0 != a_row || (!shown.contains(&p.1) && Some(p.1) != picked));
    s.recipe.sampled.retain(|p| p.0 != a_row);
    feedback::answer(&mut s.recipe, a_row, &shown, picked, reason, drawn);
    Ok(())
}

fn cell(v: &str) -> String {
    if v.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", v.replace('"', "\"\""))
    } else {
        v.to_string()
    }
}

fn line(v: impl IntoIterator<Item = String>) -> String {
    let mut s = v.into_iter().map(|x| cell(&x)).collect::<Vec<_>>().join(",");
    s.push('\n');
    s
}

/// A file's size and time of change, to tell later whether it is the same.
fn stamp(p: &Path) -> serde_json::Value {
    let m = std::fs::metadata(p).ok();
    let modified = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs());
    serde_json::json!({ "path": p, "bytes": m.map(|m| m.len()), "modified": modified })
}

/// Saves the match as new files in a folder the person picked:
/// `<stem>_links.csv` (every record of A with its best link's columns of B
/// beside it), `<stem>_decisions.csv` (the answers, by the names shown) and
/// `<stem>_match.json` (the inputs and the recipe). A file already there is
/// never replaced: the new one takes another name.
pub fn save(m: &Matches, id: u64, folder: &crate::own::Picked, stem: &str) -> Result<Vec<PathBuf>> {
    let s = m.session(id)?;
    let s = s.lock().map_err(|_| Error::Other("match state poisoned".into()))?;
    let stem: String = stem.chars().map(|c| if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') { '_' } else { c }).collect();
    let best = best_links(&s.outcome.links);
    let checked: HashMap<usize, Option<usize>> = s.recipe.choices.iter().map(|c| (c.a, c.picked)).collect();
    let a_cols: Vec<&String> = s.a.columns.iter().map(|c| &c.0).collect();
    let b_head: Vec<String> = s.b.columns.iter().map(|c| if a_cols.contains(&&c.0) { format!("{}_b", c.0) } else { c.0.clone() }).collect();
    let mut out = line(a_cols.iter().map(|c| c.to_string()).chain(b_head).chain(["match_probability".into(), "match_status".into()]));
    for i in 0..s.a.rows() {
        // An answer wins over the model.
        let (b, p, status) = match checked.get(&i) {
            Some(Some(b)) => (Some(*b), Some(1.0), "confirmed"),
            Some(None) => (None, None, "rejected"),
            None => match best.get(&i) {
                Some(l) => (Some(l.b), Some(l.probability), band(l.probability)),
                None => (None, None, "unmatched"),
            },
        };
        let a_vals = s.a.columns.iter().map(|c| c.1.text(i).unwrap_or_default());
        let b_vals = s.b.columns.iter().map(|c| b.and_then(|b| c.1.text(b)).unwrap_or_default());
        let tail = [p.map(|p| format!("{p:.4}")).unwrap_or_default(), status.to_string()];
        out.push_str(&line(a_vals.chain(b_vals).chain(tail)));
    }
    let links = crate::own::write_new(folder, &format!("{stem}_links.csv"), out)?;
    let mut d = line(["a_row", "a_name", "answer", "b_row", "b_name", "reason"].map(String::from));
    for c in &s.recipe.choices {
        let b = c.picked;
        d.push_str(&line([
            (c.a + 1).to_string(),
            name_of(&s.a, s.names[0], c.a),
            if b.is_some() { "match".into() } else { "none of the candidates".into() },
            b.map(|b| (b + 1).to_string()).unwrap_or_default(),
            b.map(|b| name_of(&s.b, s.names[1], b)).unwrap_or_default(),
            c.reason.clone().unwrap_or_default(),
        ]));
    }
    let decisions = crate::own::write_new(folder, &format!("{stem}_decisions.csv"), d)?;
    // With keys on both sides, the links as pairs of keys: a crosswalk.
    let mut files = vec![links, decisions];
    if let [Some(ka), Some(kb)] = s.keys {
        let (ha, hb) = (&s.a.columns[ka].0, &s.b.columns[kb].0);
        let hb = if ha == hb { format!("{hb}_b") } else { hb.clone() };
        let mut out = line([ha.clone(), hb, "match_probability".into(), "match_status".into()]);
        for i in 0..s.a.rows() {
            let (b, p, status) = match checked.get(&i) {
                Some(Some(b)) => (Some(*b), Some(1.0), "confirmed"),
                Some(None) => continue,
                None => match best.get(&i) {
                    Some(l) => (Some(l.b), Some(l.probability), band(l.probability)),
                    None => continue,
                },
            };
            out.push_str(&line([s.a.columns[ka].1.text(i).unwrap_or_default(), b.and_then(|b| s.b.columns[kb].1.text(b)).unwrap_or_default(), p.map(|p| format!("{p:.4}")).unwrap_or_default(), status.to_string()]));
        }
        files.push(crate::own::write_new(folder, &format!("{stem}_pairs.csv"), out)?);
    }
    let recipe = serde_json::json!({
        "frds": env!("CARGO_PKG_VERSION"),
        "a": stamp(&s.paths[0]),
        "b": stamp(&s.paths[1]),
        "packs": s.attached.iter().filter(|p| !s.off.contains(p)).collect::<Vec<_>>(),
        "compared": s.outcome.comparisons.iter().filter(|c| counts(c)).map(|c| &c.label).collect::<Vec<_>>(),
        "names": [name_col(&s.a, s.names[0]), name_col(&s.b, s.names[1])],
        "keys": [s.keys[0].map(|k| &s.a.columns[k].0), s.keys[1].map(|k| &s.b.columns[k].0)],
        "helpers": s.extra.iter().map(|t| &t.label).collect::<Vec<_>>(),
        "recipe": &s.recipe,
    });
    let json = crate::own::write_new(folder, &format!("{stem}_match.json"), serde_json::to_string_pretty(&recipe).map_err(|e| Error::Other(e.to_string()))?)?;
    files.push(json);
    Ok(files)
}

/// Keeps the matches a person confirmed as a memory pack, for later
/// matches against a table with the same kind of identifier. Says how many
/// were kept, or why none could be.
pub fn remember(m: &Matches, id: u64) -> Result<String> {
    let s = m.session(id)?;
    let s = s.lock().map_err(|_| Error::Other("match state poisoned".into()))?;
    let pairs: Vec<(usize, usize)> = s.recipe.choices.iter().filter_map(|c| c.picked.map(|b| (c.a, b))).collect();
    if pairs.is_empty() {
        return Err(Error::Other(crate::t!("match.error.nothingConfirmed")));
    }
    let stem = |p: &Path| p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let pack = format!("memory-{}-{}", slug(&stem(&s.paths[0])), slug(&stem(&s.paths[1])));
    let label = pack.replace('-', "_");
    let (t, key) = frds_match::knowledge::memory::remember(&s.a, &s.b, &pairs, &label).map_err(|e| Error::Other(crate::t!("match.error.cannotKeep", why = e)))?;
    let a_columns: Vec<String> = s.a.columns.iter().map(|c| c.0.clone()).collect();
    let description = format!("{} names you confirmed matching {} to {}, by {key}", t.rows(), file_name(&s.paths[0]), file_name(&s.paths[1]));
    crate::own::check(&m.packs)?;
    packs::save(&m.packs, &pack, "memory", &description, "yours: matches you confirmed", &[key.to_string()], Some(&a_columns), &t).map_err(Error::Other)?;
    Ok(description)
}

/// A file's name as the name of a pack's folder: plain letters and digits. Where that leaves letters out
/// (企业名称), a mark made from the whole name keeps two such names apart, and the same for the same name.
fn slug(s: &str) -> String {
    let plain: String = s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    let mut words: Vec<String> = plain.split('-').filter(|w| !w.is_empty()).map(str::to_string).collect();
    if words.is_empty() || s.chars().any(|c| !c.is_ascii() && c.is_alphanumeric()) {
        let mark = s.to_lowercase().bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
        words.push(format!("{mark:016x}"));
    }
    words.join("-")
}

/// The packs installed, with any that do not read.
pub fn installed(m: &Matches) -> (Vec<PackInfo>, Vec<String>) {
    let (all, problems) = packs::find(&m.packs);
    let list = all
        .into_iter()
        .map(|p| PackInfo { kind: if p.a_columns.is_some() { "memory" } else { "names" }, id: p.id, description: p.description, licence: p.licence, attach: p.attach })
        .collect();
    (list, problems)
}

/// Adds a dataset as a pack: names beside an identifier the engine knows,
/// joined to later matches that have that identifier.
pub fn add(m: &Matches, path: &Path) -> Result<PackInfo> {
    let t = load(path)?;
    let keys = packs::keys_of(&t).map_err(|why| Error::Other(crate::t!("match.error.cannotKeep", why = why)))?;
    let id = slug(&t.label);
    let description = format!("{} rows of names from {}, by {}", t.rows(), file_name(path), keys.join(", "));
    crate::own::check(&m.packs)?;
    packs::save(&m.packs, &id, "helpers", &description, "yours", &keys, None, &t).map_err(Error::Other)?;
    Ok(PackInfo { id, description, licence: "yours".into(), attach: keys, kind: "names" })
}

pub fn remove(m: &Matches, id: &str) -> Result<()> {
    crate::own::check(&m.packs)?;
    packs::remove(&m.packs, id).map_err(Error::Other)
}

pub fn close(m: &Matches, id: u64) {
    if let Ok(mut all) = m.sessions.lock() {
        all.remove(&id);
    }
}

/// The page loads again: every Match it had open let go, which its tabs will not get to ask for.
pub fn close_all(m: &Matches) {
    if let Ok(mut all) = m.sessions.lock() {
        all.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn a_pack_of_any_name_has_a_folder_of_its_own() {
        assert_eq!(slug("CRSP names_2020"), "crsp-names-2020");
        let (a, b) = (slug("企业名称"), slug("银行名称"));
        assert!(!a.is_empty() && a != b && a == slug("企业名称"), "{a} {b}");
        assert!(slug("Sociétés").is_ascii() && !slug("--").is_empty());
    }

    #[test]
    fn a_match_runs_is_answered_and_saved() {
        let dir = std::env::temp_dir().join(format!("frds_matching_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let firms = ["Acme Widgets", "Globex", "Initech Systems", "Umbrella Pharma", "Stark Industries", "Wayne Enterprises", "Hooli", "Vandelay Imports", "Soylent Foods", "Tyrell Robotics"];
        let mut a = String::from("company,state\n");
        let mut b = String::from("conm,gvkey,state\n");
        for (i, f) in firms.iter().enumerate() {
            a.push_str(&format!("{f},NY\n"));
            b.push_str(&format!("\"{} Inc\",{:06},NY\n", f.to_uppercase(), 1000 + i));
            b.push_str(&format!("{} Holdings Ltd,{:06},CA\n", f.split(' ').next().unwrap().to_uppercase(), 2000 + i));
        }
        let (pa, pb) = (write(&dir, "a.csv", &a), write(&dir, "b.csv", &b));
        let m = Matches::new(dir.join("packs"));
        let p = plan(&m, &pa, &pb, None).unwrap();
        assert_eq!(p.rows, [10, 20]);
        assert_eq!(p.plan.names, [Some(0), Some(0)]);
        let setup = Setup { keys: [None, Some("gvkey".into())], ..Setup::default() };
        let s = start(&m, &pa, &pb, setup).unwrap();
        assert_eq!(s.keys, [None, Some("gvkey".to_string())]);
        assert_eq!(s.rows, [10, 20]);
        assert_eq!(s.sure + s.likely + s.unsure + s.unmatched, 10);
        let page = links(&m, s.id, "all", "", 0, 100).unwrap();
        assert_eq!(page.total, 10);
        // Leading zeros are kept.
        let q = ask_about(&m, s.id, 0).unwrap();
        assert!(q.candidates.iter().any(|c| c.record.iter().any(|(k, v)| k == "gvkey" && v == "001000")), "{:?}", q.candidates.iter().map(|c| &c.record).collect::<Vec<_>>());
        let right = q.candidates.iter().find(|c| c.record.iter().any(|(_, v)| v == "001000")).unwrap().b_row;
        answer(&m, s.id, 0, q.candidates.iter().map(|c| c.b_row).collect(), Some(right), Some("name".into()), false).unwrap();
        let again = rerun(&m, s.id, None).unwrap();
        assert_eq!((again.answered, again.confirmed), (1, 1));
        // Set up again, the answers carry over.
        let other = start(&m, &pa, &pb, Setup { fields: Some(vec![["state".into(), "state".into()]]), answers_from: Some(s.id), ..Setup::default() }).unwrap();
        assert_eq!(other.answered, 1);
        assert!(other.compared.iter().any(|c| c == "state"), "{:?}", other.compared);
        close(&m, other.id);
        assert_eq!(links(&m, s.id, "checked", "", 0, 10).unwrap().total, 1);
        std::fs::create_dir_all(dir.join("out")).unwrap();
        let files = save(&m, s.id, &crate::own::tests::picked_for_test(&dir.join("out")), "a").unwrap();
        // Saved again, nothing is replaced.
        let again = save(&m, s.id, &crate::own::tests::picked_for_test(&dir.join("out")), "a").unwrap();
        assert!(again[0].ends_with("a_links (2).csv"), "{again:?}");
        let text = std::fs::read_to_string(&files[0]).unwrap();
        assert!(text.starts_with("company,state,conm,gvkey,state_b,match_probability,match_status\n"), "{text}");
        assert!(text.contains("Acme Widgets,NY,ACME WIDGETS Inc,001000,NY,1.0000,confirmed"), "{text}");
        // Kept as a memory, keyed by GVKEY, and listed.
        let kept = remember(&m, s.id).unwrap();
        assert!(kept.contains("gvkey"), "{kept}");
        assert_eq!(installed(&m).0.len(), 1);
        close(&m, s.id);
        assert!(links(&m, s.id, "all", "", 0, 1).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Ten firms in A; in B each as "X Inc" (row 2i) and "X Holdings Ltd" (row 2i + 1).
    fn firms(tag: &str) -> (PathBuf, Matches, u64) {
        let dir = std::env::temp_dir().join(format!("frds_matching_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let firms = ["Acme Widgets", "Globex", "Initech Systems", "Umbrella Pharma", "Stark Industries", "Wayne Enterprises", "Hooli", "Vandelay Imports", "Soylent Foods", "Tyrell Robotics"];
        let mut a = String::from("company,state\n");
        let mut b = String::from("conm,gvkey,state\n");
        for (i, f) in firms.iter().enumerate() {
            a.push_str(&format!("{f},NY\n"));
            b.push_str(&format!("\"{} Inc\",{:06},NY\n", f.to_uppercase(), 1000 + i));
            b.push_str(&format!("{} Holdings Ltd,{:06},CA\n", f.split(' ').next().unwrap().to_uppercase(), 2000 + i));
        }
        let (pa, pb) = (write(&dir, "a.csv", &a), write(&dir, "b.csv", &b));
        let m = Matches::new(dir.join("packs"));
        let id = start(&m, &pa, &pb, Setup::default()).unwrap().id;
        (dir, m, id)
    }

    fn rejected(m: &Matches, id: u64, a: usize) -> Vec<(usize, usize)> {
        let s = m.session(id).unwrap();
        let s = s.lock().unwrap();
        let mut r: Vec<(usize, usize)> = s.recipe.rejected.iter().filter(|p| p.0 == a).copied().collect();
        r.sort();
        r
    }

    #[test]
    fn a_second_answer_keeps_earlier_rejections() {
        let (dir, m, id) = firms("again");
        // None of two, then none of a third: the first two stay turned down.
        answer(&m, id, 0, vec![0, 1], None, None, false).unwrap();
        answer(&m, id, 0, vec![5], None, None, false).unwrap();
        assert_eq!(rejected(&m, id, 0), vec![(0, 0), (0, 1), (0, 5)]);
        assert_eq!(m.session(id).unwrap().lock().unwrap().recipe.choices.iter().filter(|c| c.a == 0).count(), 1);
        // Shown again and picked: no longer turned down.
        answer(&m, id, 0, vec![1], Some(1), None, false).unwrap();
        assert_eq!(rejected(&m, id, 0), vec![(0, 0), (0, 5)]);
        assert_eq!(m.session(id).unwrap().lock().unwrap().recipe.confirmed, vec![(0, 1)]);
        close(&m, id);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_answered_record_counts_once_and_shows_its_answer() {
        let (dir, m, id) = firms("answered");
        // Record 2 has a link from the model; answered "none", it shows none.
        let before = links(&m, id, "all", "", 0, 100).unwrap();
        assert!(before.rows.iter().find(|r| r.a_row == 2).unwrap().b_row.is_some());
        answer(&m, id, 2, vec![19], None, None, false).unwrap();
        answer(&m, id, 0, vec![0, 1], Some(1), None, false).unwrap();
        let sum = rerun(&m, id, None).unwrap();
        assert_eq!((sum.answered, sum.confirmed), (2, 1));
        // Each record counted once: in a band, unmatched, or answered.
        assert_eq!(sum.sure + sum.likely + sum.unsure + sum.unmatched + sum.answered, 10);
        let checked = links(&m, id, "checked", "", 0, 100).unwrap();
        assert_eq!(checked.total, 2);
        let none = checked.rows.iter().find(|r| r.a_row == 2).unwrap();
        assert_eq!((none.b_row, none.b_name.as_deref(), none.probability), (None, None, None));
        // The record picked, not the model's.
        let picked = checked.rows.iter().find(|r| r.a_row == 0).unwrap();
        assert_eq!((picked.b_row, picked.b_name.as_deref()), (Some(1), Some("ACME Holdings Ltd")));
        close(&m, id);
        std::fs::remove_dir_all(&dir).ok();
    }
}
