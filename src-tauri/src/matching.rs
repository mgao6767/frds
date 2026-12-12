//! Match: links the firms in two datasets, by name and any other columns
//! that help (the engine is `crates/match`). A match is a session kept in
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
use frds_match::{auto, feedback, Link, Outcome, Recipe, Table, Values};
use serde::Serialize;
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
}

struct Session {
    paths: [PathBuf; 2],
    a: Table,
    b: Table,
    helpers: Vec<Table>,
    trusted: Vec<String>,
    attached: Vec<String>,
    off: Vec<String>,
    recipe: Recipe,
    outcome: Outcome,
    report: Vec<String>,
    names: [Option<usize>; 2],
    rounds: u64,
}

impl Matches {
    pub fn new(packs: PathBuf) -> Matches {
        Matches { packs, sessions: Mutex::default(), next: AtomicU64::new(1) }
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
    /// Records of A by how sure their link is.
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
    pub seconds: f64,
}

#[derive(Serialize)]
pub struct PackUse {
    pub id: String,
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
    pub b_row: Option<usize>,
    pub b_name: Option<String>,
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
    let p = engine::literal(&path.to_string_lossy());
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
    s.helpers.clear();
    let (_, trusted, attached) = packs::attach_except(dir, &s.off, &s.a, &s.b, &mut s.helpers, &|p| load(p).map_err(|e| e.to_string()));
    s.trusted = trusted;
    s.attached = attached;
}

fn summary(id: u64, s: &Session, dir: &Path, seconds: f64) -> Summary {
    let n = s.a.rows();
    let best = best_links(&s.outcome.links);
    let checked: HashSet<usize> = s.recipe.choices.iter().map(|c| c.a).collect();
    let (mut sure, mut likely, mut unsure) = (0, 0, 0);
    for l in best.values() {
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
        .filter(|c| counts(c))
        .map(|c| if c.label == "name" { format!("name: {} ↔ {}", col(&s.a, s.names[0]), col(&s.b, s.names[1])) } else { c.label.clone() })
        .collect();
    let reasons = s.outcome.comparisons.iter().filter(|c| counts(c)).map(|c| c.label.clone()).collect();
    let learned = s.report.iter().find_map(|l| l.strip_prefix("word swaps learned from your answers: ")).map(|l| l.split(", ").map(String::from).collect()).unwrap_or_default();
    let (all, _) = packs::find(dir);
    let packs = all
        .iter()
        .filter(|p| s.attached.contains(&p.id) || s.off.contains(&p.id))
        .map(|p| PackUse { id: p.id.clone(), description: p.description.clone(), on: !s.off.contains(&p.id) })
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
        unmatched: n - best.len(),
        answered: checked.len(),
        confirmed,
        learned,
        packs,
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

/// Starts a match of `a` against `b`, leaving out the packs in `off`.
pub fn start(m: &Matches, a: &Path, b: &Path, off: Vec<String>) -> Result<Summary> {
    let t0 = std::time::Instant::now();
    let (mut ta, mut tb) = std::thread::scope(|sc| {
        let x = sc.spawn(|| load(a));
        let y = load(b);
        (x.join().unwrap_or_else(|_| Err(Error::Other("the reader stopped".into()))), y)
    });
    let (ta, tb) = (ta.as_mut().map_err(|e| Error::Other(e.to_string()))?, tb.as_mut().map_err(|e| Error::Other(e.to_string()))?);
    ta.label = "A".into();
    tb.label = "B".into();
    if ta.rows() == 0 || tb.rows() == 0 {
        return Err(Error::Other(crate::t!("match.error.empty")));
    }
    let names = [auto::name_column(ta), auto::name_column(tb)];
    if names[0].is_none() || names[1].is_none() {
        let which = if names[0].is_none() { file_name(a) } else { file_name(b) };
        return Err(Error::Other(crate::t!("match.error.noNames", file = which)));
    }
    let mut s = Session {
        paths: [a.to_path_buf(), b.to_path_buf()],
        a: std::mem::take(ta),
        b: std::mem::take(tb),
        helpers: Vec::new(),
        trusted: Vec::new(),
        attached: Vec::new(),
        off,
        recipe: Recipe::default(),
        outcome: Outcome::default(),
        report: Vec::new(),
        names,
        rounds: 0,
    };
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

fn name_of(t: &Table, col: Option<usize>, row: usize) -> String {
    col.and_then(|c| t.columns[c].1.text(row)).unwrap_or_default()
}

/// A page of A's records with their best link, filtered by `band` ("all",
/// "sure", "likely", "unsure", "unmatched", "checked") and by words in either name.
pub fn links(m: &Matches, id: u64, band_of: &str, find: &str, offset: usize, limit: usize) -> Result<Page> {
    let s = m.session(id)?;
    let s = s.lock().map_err(|_| Error::Other("match state poisoned".into()))?;
    let best = best_links(&s.outcome.links);
    let checked: HashSet<usize> = s.recipe.choices.iter().map(|c| c.a).collect();
    let find = find.trim().to_lowercase();
    let mut rows = Vec::new();
    for i in 0..s.a.rows() {
        let l = best.get(&i);
        let b = if checked.contains(&i) {
            "checked"
        } else {
            l.map_or("unmatched", |l| band(l.probability))
        };
        if band_of != "all" && band_of != b {
            continue;
        }
        let a_name = name_of(&s.a, s.names[0], i);
        let b_name = l.map(|l| name_of(&s.b, s.names[1], l.b));
        if !find.is_empty() && !a_name.to_lowercase().contains(&find) && !b_name.as_deref().is_some_and(|n| n.to_lowercase().contains(&find)) {
            continue;
        }
        rows.push(Row { a_row: i, a_name, b_row: l.map(|l| l.b), b_name, probability: l.map(|l| l.probability), band: b });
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
    // A second answer about the same record replaces the first.
    s.recipe.choices.retain(|c| c.a != a_row);
    s.recipe.confirmed.retain(|p| p.0 != a_row);
    s.recipe.rejected.retain(|p| p.0 != a_row);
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
    let recipe = serde_json::json!({
        "frds": env!("CARGO_PKG_VERSION"),
        "a": stamp(&s.paths[0]),
        "b": stamp(&s.paths[1]),
        "packs": s.attached.iter().filter(|p| !s.off.contains(p)).collect::<Vec<_>>(),
        "compared": s.outcome.comparisons.iter().filter(|c| counts(c)).map(|c| &c.label).collect::<Vec<_>>(),
        "recipe": &s.recipe,
    });
    let json = crate::own::write_new(folder, &format!("{stem}_match.json"), serde_json::to_string_pretty(&recipe).map_err(|e| Error::Other(e.to_string()))?)?;
    Ok(vec![links, decisions, json])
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
    packs::save(&m.packs, &pack, "memory", &description, "yours: matches you confirmed", &[key.to_string()], Some(&a_columns), &t).map_err(Error::Other)?;
    Ok(description)
}

fn slug(s: &str) -> String {
    let s: String = s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    s.split('-').filter(|w| !w.is_empty()).collect::<Vec<_>>().join("-")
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
    packs::save(&m.packs, &id, "helpers", &description, "yours", &keys, None, &t).map_err(Error::Other)?;
    Ok(PackInfo { id, description, licence: "yours".into(), attach: keys, kind: "names" })
}

pub fn remove(m: &Matches, id: &str) -> Result<()> {
    packs::remove(&m.packs, id).map_err(Error::Other)
}

pub fn close(m: &Matches, id: u64) {
    if let Ok(mut all) = m.sessions.lock() {
        all.remove(&id);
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
        let s = start(&m, &pa, &pb, Vec::new()).unwrap();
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
}
