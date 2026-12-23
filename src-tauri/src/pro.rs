//! frds Pro's Data check, run in the app on the engine in `pro/engine`
//! (source-available under its own licence, and run only with a licence key).
//!
//! A check reads a sample of the file (all of it when it fits; from across
//! it, in blocks, when it is large and can find rows at once), works out what
//! the dataset is, and checks it, on all processors. A check of every row
//! then reads the file through once, a chunk at a time, judging each by the
//! standard the sample settled; reading and checking overlap, and memory
//! stays near a few chunks however large the file. The window hears of each
//! step as a `pro-check` event: the plan, the sample's findings, progress, and
//! every row's findings.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use frds_pro_engine::analyse::Options;
use frds_pro_engine::examine::times_of;
use frds_pro_engine::stream::{calibrate_from, Stream};
use frds_pro_engine::{examine_all, plan_of, Examined, Level, Plan, Role, Settings};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tauri::Emitter;

use crate::columns::{numeric, Values};
use crate::engine::{DatasetInfo, Engine};
use crate::error::{Error, Result};

/// Values read at most for a check of the rows that fit, so a wide or long file stays within memory; a text value counts as four.
const BUDGET: u64 = 20_000_000;
const TEXT_COST: u64 = 4;
/// Text columns read at most.
const MOST_TEXT: usize = 60;
/// Rows read at most to settle a check of every row: memory grows with rows (keys, groups, repeats), so a narrow file of many rows is held to fewer.
const CALIBRATION_ROWS: u64 = 500_000;
/// Blocks of rows read from across a file too large to read whole.
const BLOCKS: u64 = 8;
/// Values in each chunk of a check of every row.
const CHUNK_VALUES: u64 = 1_000_000;
/// A limit, unless a development build's tests set a smaller one (`FRDS_PRO_<NAME>`).
fn limit(name: &str, usual: u64) -> u64 {
    #[cfg(debug_assertions)]
    if let Some(v) = std::env::var(format!("FRDS_PRO_{name}")).ok().and_then(|v| v.parse().ok()) {
        return v;
    }
    let _ = name;
    usual
}

/// About how long checking takes, in seconds per row (working out what the file is, included)
/// and per value, for estimates before anything is measured: as timed on files of 1 to 3
/// million rows read, CSV, Parquet and Stata, keyed, sorted by entity and not, with the checks
/// that take longest off.
const QUICK_SECONDS: (f64, f64) = (0.7e-6, 0.045e-6);
/// What those add for each value, where they are on and the file has columns to compare: rows
/// that do not fit, and values out of line with another column (the same files, each turned on).
const ROWS_SECONDS_PER_VALUE: f64 = 0.02e-6;
const PAIRS_SECONDS_PER_VALUE: f64 = 0.015e-6;
/// Each row's hashes kept, on one thread, to find repeats across a file: as timed on 20 million rows.
const SECONDS_PER_ROW_HASHED: f64 = 1e-7;
/// A check of every row runs at the disk's speed or at the processors', whichever is slower.
/// Reading: bytes a second from a hard disk and from a solid-state one (sequential, as measured).
const HARD_BYTES_PER_SECOND: f64 = 280e6;
const SOLID_BYTES_PER_SECOND: f64 = 1.5e9;
/// Judging: seconds a value takes one processor (a 44 GB SAS file of 33 million rows by 163 columns: 145 s on 20, at the disk's speed),
/// of which looking for one-period spikes is this much (15 million rows by 9 columns: 0.9 s of 5 on 20).
const SECONDS_PER_VALUE: f64 = 3e-7;
const SPIKES_SECONDS_PER_VALUE: f64 = 1.3e-7;

/// What the window asks for: the settings a person chose, or none to take the guesses.
#[derive(Deserialize, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct Request {
    pub within: Option<Vec<String>>,
    #[serde(default, deserialize_with = "some")]
    pub time: Option<Option<String>>,
    pub level: Option<Level>,
    #[serde(default)]
    pub exclude: Vec<String>,
    #[serde(default)]
    pub roles: HashMap<String, Role>,
    /// Rules turned off, by id.
    #[serde(default)]
    pub off: Vec<String>,
}

/// `time: null` asks for no time column; a missing `time` takes the guess.
fn some<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<Option<String>>, D::Error> {
    Ok(Some(Option::deserialize(d)?))
}

/// The columns a check reads, and what a row of them costs.
fn columns_of(info: &DatasetInfo) -> (Vec<String>, u64) {
    let numbers: Vec<&crate::engine::Column> = info.columns.iter().filter(|c| numeric(&c.dtype)).collect();
    let texts: Vec<&crate::engine::Column> = info.columns.iter().filter(|c| !numeric(&c.dtype)).take(MOST_TEXT).collect();
    let cost = numbers.len() as u64 + TEXT_COST * texts.len() as u64;
    (numbers.iter().chain(&texts).map(|c| c.name.clone()).collect(), cost.max(1))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Estimate {
    rows: u64,
    columns: usize,
    /// Values a check reads, to decide whether to ask first.
    values: u64,
    /// Rows a quick check reads, and whether they are the whole file.
    sample_rows: u64,
    fits: bool,
    /// About how many seconds each kind of check takes.
    quick: f64,
    whole: Option<f64>,
}

/// About how long each kind of check would take with the rules `off` left out, from a short read
/// timed once the file is open and cached.
pub fn estimate(engine: &Engine, path: &Path, off: &[String]) -> Result<Estimate> {
    let info = engine.open(path)?;
    let on = |id: &str| !off.iter().any(|x| x == id);
    // Rows are compared across columns, and columns with each other, where there are two of numbers.
    let comparable = info.columns.iter().filter(|c| numeric(&c.dtype)).count() >= 2;
    let checking = QUICK_SECONDS.1
        + if comparable && on("rows") { ROWS_SECONDS_PER_VALUE } else { 0.0 }
        + if comparable && on("pairs") { PAIRS_SECONDS_PER_VALUE } else { 0.0 };
    let judging = SECONDS_PER_VALUE - if on("spikes") { 0.0 } else { SPIKES_SECONDS_PER_VALUE };
    let (names, cost) = columns_of(&info);
    let rows = info.row_count;
    let budget = limit("BUDGET", BUDGET);
    let sample_rows = rows.min(budget / cost).max(1);
    // Reads cost by the block, not the row: two reads a few rows apart can differ by a whole block,
    // so the second is of more rows, as many as a few million values (and a tenth of that first).
    let probe = rows.min((4_000_000 / cost).clamp(20_000, 200_000)).max(1);
    let small = (probe / 10).max(1);
    engine.read_columns(path, &names, 0, small, false)?;
    // Two reads timed: what a row costs is their difference over the rows between them,
    // and what any read costs to start is counted once, not spread over the few rows read.
    let t = Instant::now();
    engine.read_columns(path, &names, 0, small, false)?;
    let start_and_small = t.elapsed().as_secs_f64();
    let t = Instant::now();
    engine.read_columns(path, &names, 0, probe, false)?;
    let big = t.elapsed().as_secs_f64();
    let (read, start) = if probe > small {
        let per_row = ((big - start_and_small) / (probe - small) as f64).max(0.0);
        (per_row, (start_and_small - per_row * small as f64).max(0.0))
    } else {
        (big / probe as f64, 0.0)
    };
    let per = read + QUICK_SECONDS.0 + cost as f64 * checking;
    let quick = start + sample_rows as f64 * per;
    let calibration = rows.min(budget / cost).min(limit("CALIBRATION_ROWS", CALIBRATION_ROWS));
    let fits = sample_rows >= rows;
    // Every row: the calibration sample, then one pass as fast as the slower of disk and processors.
    let bytes = std::fs::metadata(path).map(|m| m.len() as f64).unwrap_or(0.0);
    let speed = if crate::disk::kind(path) == crate::disk::Disk::Solid { SOLID_BYTES_PER_SECOND } else { HARD_BYTES_PER_SECOND };
    // Values checked on all processors, and each row's hashes kept on one (to find repeats across the file).
    let processors = (rows * cost) as f64 * judging / rayon::current_num_threads().max(1) as f64 + rows as f64 * SECONDS_PER_ROW_HASHED;
    let whole = (!fits).then(|| calibration as f64 * per + (bytes / speed).max(processors));
    Ok(Estimate { rows, columns: names.len(), values: rows * cost, sample_rows, fits, quick, whole })
}

/// The rows read: the engine's data, and each row's row in the file when read in blocks.
struct Sample {
    data: frds_pro_engine::Data,
    row_of: Option<Vec<usize>>,
    blocks: usize,
    total: u64,
    /// Whether every column of the file was read, so equal rows are copies.
    all: bool,
}

fn to_data(info: &DatasetInfo, parts: Vec<crate::columns::Columns>) -> frds_pro_engine::Data {
    let dtype: HashMap<&str, &str> = info.columns.iter().map(|c| (c.name.as_str(), c.dtype.as_str())).collect();
    let rows = parts.iter().map(|p| p.rows).sum();
    let mut columns: Vec<frds_pro_engine::Column> = Vec::new();
    for (k, part) in parts.into_iter().enumerate() {
        for (j, (name, values)) in part.columns.into_iter().enumerate() {
            let v = match values {
                Values::Numbers(v) => frds_pro_engine::Values::Numbers(v),
                Values::Texts(t) => frds_pro_engine::Values::Texts(t),
                Values::Coded(c, l) => frds_pro_engine::Values::Texts(c.iter().map(|&x| l.get(x as usize).cloned()).collect()),
            };
            if k == 0 {
                columns.push(frds_pro_engine::Column { dtype: dtype.get(name.as_str()).copied().unwrap_or("").to_string(), name, values: v });
            } else {
                match (&mut columns[j].values, v) {
                    (frds_pro_engine::Values::Numbers(a), frds_pro_engine::Values::Numbers(b)) => a.extend(b),
                    (frds_pro_engine::Values::Texts(a), frds_pro_engine::Values::Texts(b)) => a.extend(b),
                    _ => {}
                }
            }
        }
    }
    frds_pro_engine::Data { rows, columns }
}

/// Up to `rows` rows: from the start, or, from a file too large to read whole that finds rows at once, in blocks spread across it, so a file sorted by firm is not judged on its first few.
fn read_sample(engine: &Engine, path: &Path, names: &[String], rows: u64) -> Result<Sample> {
    let info = engine.open(path)?;
    let total = info.row_count;
    let all = names.len() == info.columns.len();
    let mut starts = vec![(0u64, rows)];
    if total as f64 > rows as f64 * 1.5 && !info.counting && engine.read_columns(path, &names[..1], total / 2, 1, true).is_ok() {
        let per = rows / BLOCKS;
        starts = (0..BLOCKS).map(|k| (k * (total - per) / (BLOCKS - 1), per)).collect();
    }
    let mut parts = Vec::new();
    for &(offset, limit) in &starts {
        parts.push(engine.read_columns(path, names, offset, limit, offset > 0 && info.large)?);
    }
    let row_of = (starts.len() > 1).then(|| parts.iter().zip(&starts).flat_map(|(p, &(o, _))| (0..p.rows).map(move |i| o as usize + i)).collect());
    Ok(Sample { data: to_data(&info, parts), row_of, blocks: starts.len(), total, all })
}

/// Findings with the file's row numbers.
fn in_file(mut e: Examined, row_of: &Option<Vec<usize>>) -> Examined {
    let Some(map) = row_of else { return e };
    let r = |i: usize| map.get(i).copied().unwrap_or(i);
    for f in e.analysis.values.iter_mut() {
        f.finding.row = r(f.finding.row);
    }
    for o in e.analysis.observations.iter_mut().flatten() {
        o.row = r(o.row);
    }
    for x in [&mut e.analysis.repeated_keys, &mut e.analysis.repeated_rows].into_iter().flatten() {
        for s in x.examples.iter_mut() {
            for i in s.iter_mut() {
                *i = r(*i);
            }
        }
    }
    for i in e.issues.iter_mut() {
        i.rows = i.rows.iter().map(|&x| r(x)).collect();
    }
    e
}

/// The settings to check with: what the person chose, else the guesses from what the dataset is.
fn settings_for(plan: &Plan, req: &Request, sampled: bool, all: bool) -> (Plan, Settings) {
    let mut plan = plan.clone();
    for p in plan.roles.iter_mut() {
        if let Some(&r) = req.roles.get(&p.name) {
            p.role = r;
        }
    }
    let within = req.within.clone().unwrap_or_else(|| plan.shape.within.clone());
    let time = req.time.clone().unwrap_or_else(|| plan.shape.time.clone());
    let options = Options { within, time, level: Some(req.level.unwrap_or(Level::Balanced)), pairs: true, ..Default::default() };
    (plan, Settings { options, exclude: req.exclude.clone(), sampled, whole_rows: all, off: req.off.clone() })
}

/// A finished check of every row, kept so another level needs no reading again.
struct Whole {
    stream: Stream,
    sample: Examined,
    times: HashSet<String>,
}

struct Check {
    path: PathBuf,
    stop: AtomicBool,
    sample: Mutex<Option<Arc<Sample>>>,
    plan: Mutex<Option<Plan>>,
    whole: Mutex<Option<Whole>>,
    /// Which asking is the latest: the first run is 0, and each time it is checked again adds one.
    /// What an earlier one still says is let go.
    turn: AtomicU64,
}

impl Check {
    fn new(path: PathBuf) -> Check {
        Check { path, stop: AtomicBool::new(false), sample: Mutex::new(None), plan: Mutex::new(None), whole: Mutex::new(None), turn: AtomicU64::new(0) }
    }

    /// Whether what was asked at `turn` is still what is wanted.
    fn wanted(&self, turn: u64) -> bool {
        self.turn.load(Ordering::SeqCst) == turn
    }
}

#[derive(Default)]
pub struct Checks {
    next: AtomicU64,
    open: Mutex<HashMap<u64, Arc<Check>>>,
}

/// Where a check's steps go: to the window as `pro-check` events, or, in tests, anywhere.
type Tell<'a> = &'a (dyn Fn(&str, serde_json::Value) + Sync);

/// A check's steps as `pro-check` events to the window, while what was asked at `turn` is still wanted.
fn events(app: tauri::AppHandle, id: u64, check: Arc<Check>, turn: u64) -> impl Fn(&str, serde_json::Value) + Sync {
    move |kind: &str, body: serde_json::Value| {
        if !check.wanted(turn) {
            return;
        }
        let mut v = json!({ "id": id, "kind": kind });
        if let (Some(m), serde_json::Value::Object(b)) = (v.as_object_mut(), body) {
            m.extend(b);
        }
        let _ = app.emit("pro-check", v);
    }
}

impl Checks {
    fn get(&self, id: u64) -> Result<Arc<Check>> {
        self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&id).cloned().ok_or_else(|| Error::Other("no such check".into()))
    }

    /// Start a check of `path`; `whole` to go on to every row. Returns its number; the rest comes as events.
    /// `memory`: bytes the check may use (the setting for memory), which sizes what it reads ahead and holds.
    pub fn start(self: &Arc<Self>, app: tauri::AppHandle, engine: Arc<Engine>, path: PathBuf, req: Request, whole: bool, memory: u64) -> u64 {
        let id = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        let check = Arc::new(Check::new(path));
        self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(id, check.clone());
        std::thread::spawn(move || {
            let tell = events(app, id, check.clone(), 0);
            if let Err(e) = run(&tell, &engine, &check, &req, whole, memory) {
                tell("error", json!({ "error": e.to_string() }));
            }
        });
        id
    }

    /// Check the rows read again with other settings, reading nothing again. With `level_only`, after every
    /// row was checked, nothing is checked again either: a new level, or rules turned off, are applied to
    /// what every row gave (a rule turned on needs its work done, so is not asked for this way).
    pub fn again(self: &Arc<Self>, app: tauri::AppHandle, id: u64, req: Request, level_only: bool) -> Result<()> {
        let check = self.get(id)?;
        let turn = check.turn.fetch_add(1, Ordering::SeqCst) + 1;
        std::thread::spawn(move || {
            let tell = events(app, id, check.clone(), turn);
            let r = (|| -> Result<()> {
                if level_only {
                    if let Some(w) = check.whole.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
                        w.stream.off = req.off.clone();
                        let sample = check.sample.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone().ok_or_else(|| Error::Other("nothing read".into()))?;
                        let map = sample.row_of.clone();
                        let e = w.stream.result(&w.sample, req.level.unwrap_or(Level::Balanced), &|r| map.as_ref().map_or(r, |m| m[r]), &w.times);
                        tell("whole", json!({ "analysis": e, "level": true }));
                        return Ok(());
                    }
                }
                *check.whole.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                let sample = check.sample.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone().ok_or_else(|| Error::Other("nothing read".into()))?;
                let base = check.plan.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone().ok_or_else(|| Error::Other("nothing read".into()))?;
                examine_sample(&tell, &sample, &base, &req).map(|_| ())
            })();
            if let Err(e) = r {
                tell("error", json!({ "error": e.to_string() }));
            }
        });
        Ok(())
    }

    pub fn stop(&self, id: u64) {
        if let Ok(c) = self.get(id) {
            c.stop.store(true, Ordering::Relaxed);
        }
    }

    pub fn close(&self, id: u64) {
        if let Some(c) = self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&id) {
            c.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Stop every check, as the page that asked for them loads again.
    pub fn close_all(&self) {
        for (_, c) in self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drain() {
            c.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Stop the checks of a file being closed.
    pub fn close_path(&self, path: &Path) {
        self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|_, c| {
            let keep = c.path != path;
            if !keep {
                c.stop.store(true, Ordering::Relaxed);
            }
            keep
        });
    }
}

/// A check of the rows a sample holds, done at once rather than as events (for an agent): what the
/// dataset is, the rows read and in the file, what was found, with the file's row numbers, and for a
/// workbook the sheet read (the one shown of it, which may not be its first).
pub fn check_now(engine: &Engine, path: &Path, memory: u64) -> Result<(Plan, usize, u64, Examined, Option<String>)> {
    let info = engine.open(path)?;
    let (names, cost) = columns_of(&info);
    if names.is_empty() {
        return Err(Error::Other("no-numbers".into()));
    }
    let size = sizes(memory, rayon::current_num_threads());
    let sample = read_sample(engine, path, &names, (size.sample_values / cost).max(1))?;
    let base = plan_of(&sample.data);
    let (plan, settings) = settings_for(&base, &Request::default(), sample.blocks > 1, sample.all);
    let e = examine_all(&sample.data, &plan, &settings);
    Ok((base, sample.data.rows, sample.total, in_file(e, &sample.row_of), info.sheet))
}

fn examine_sample(tell: Tell, sample: &Sample, base: &Plan, req: &Request) -> Result<(Plan, Settings, Examined)> {
    let t = Instant::now();
    let (plan, settings) = settings_for(base, req, sample.blocks > 1, sample.all);
    let e = examine_all(&sample.data, &plan, &settings);
    let shown = in_file(e.clone(), &sample.row_of);
    tell(
        "sample",
        json!({ "analysis": shown, "seconds": t.elapsed().as_secs_f64(), "settings": { "within": settings.options.within, "time": settings.options.time } }),
    );
    Ok((plan, settings, e))
}

/// What a check may hold at once, from the memory it may use.
struct Sizes {
    /// Values read for the sample: a check of them takes about 80 bytes a value at its height.
    sample_values: u64,
    /// Batches judged at once, and the values a batch holds before an entity longer is judged in parts.
    in_flight: usize,
    batch_values: u64,
    /// Chunks read ahead of the checks, so the disk never waits for them.
    ahead: usize,
}

fn sizes(memory: u64, threads: usize) -> Sizes {
    let in_flight = threads + 2;
    // Half for the batches being judged (about 8 bytes a value held; the checks' working copies are per column, and brief), an eighth read ahead.
    let batch_values = (memory / 2 / in_flight as u64 / 8).clamp(1_000_000, 100_000_000);
    let ahead = ((memory / 8) / (CHUNK_VALUES * 8)).min(512).max(threads as u64 * 2) as usize;
    Sizes { sample_values: (memory / 80).max(1_000_000).min(limit("BUDGET", BUDGET)), in_flight, batch_values, ahead }
}

fn run(tell: Tell, engine: &Arc<Engine>, check: &Check, req: &Request, whole: bool, memory: u64) -> Result<()> {
    let path = check.path.clone();
    let info = engine.open(&path)?;
    let (names, cost) = columns_of(&info);
    if names.is_empty() {
        return Err(Error::Other("no-numbers".into()));
    }
    let threads = rayon::current_num_threads();
    let size = sizes(memory, threads);
    let mut rows = size.sample_values / cost;
    if whole {
        rows = rows.min(limit("CALIBRATION_ROWS", CALIBRATION_ROWS));
    }
    let t = Instant::now();
    let sample = Arc::new(read_sample(engine, &path, &names, rows.max(1))?);
    let read_seconds = t.elapsed().as_secs_f64();
    let base = plan_of(&sample.data);
    tell("plan", json!({ "plan": base, "rows": sample.data.rows, "total": sample.total, "blocks": sample.blocks, "readSeconds": read_seconds }));
    *check.sample.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(sample.clone());
    *check.plan.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(base.clone());
    let (plan, settings, examined) = examine_sample(tell, &sample, &base, req)?;
    if !whole || sample.total as usize <= sample.data.rows {
        return Ok(());
    }

    // Every row, a chunk at a time, by the standard the sample settled.
    let started = Instant::now();
    // The sample's check settled each column's calibration already: start from it.
    let calibration = || calibrate_from(&sample.data, &plan, &settings, Some(examined.calib.clone())).with_orders(&examined);
    let every = Every { tell, engine, check, info: &info, names: &names, cost, size: &size, memory, total: sample.total, started };
    let mut stream = every.row(&plan, &settings, calibration())?;
    if stream.scattered() {
        // The rows read first showed each entity's rows together, and the file has them in more places
        // than one: read again, looking for repeats across the whole of it.
        drop(stream);
        let mut cal = calibration();
        cal.contiguous = false;
        stream = every.row(&plan, &settings, cal)?;
    }
    // The maps that found repeats are let go: hand their memory back now, not when the allocator gets round to it.
    // SAFETY: mi_collect only returns free pages to the system; it is safe to call at any time.
    unsafe { libmimalloc_sys::mi_collect(true) };
    let together = stream.contiguous();
    let times = times_of(&plan);
    let map = sample.row_of.clone();
    let e = stream.result(&examined, settings.options.level(), &|r| map.as_ref().map_or(r, |m| m[r]), &times);
    // What the file is, counted over every row: entities, periods, how balanced.
    let shape = stream.shape(&plan.shape);
    let mut kept = check.whole.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Kept only while it is what was last asked for: checked again meanwhile, that one's is wanted.
    if check.wanted(0) {
        tell("whole", json!({ "analysis": e, "seconds": started.elapsed().as_secs_f64(), "together": together, "split": stream.split, "shape": shape }));
        *kept = Some(Whole { stream, sample: examined, times });
    }
    Ok(())
}

/// What a pass over every row needs, whatever it is calibrated by.
struct Every<'a> {
    tell: Tell<'a>,
    engine: &'a Arc<Engine>,
    check: &'a Check,
    info: &'a DatasetInfo,
    names: &'a [String],
    cost: u64,
    size: &'a Sizes,
    memory: u64,
    total: u64,
    started: Instant,
}

impl Every<'_> {
    /// The file read through once and judged: done early where its entities turn out not to lie together
    /// (`Stream::scattered`), which the caller sees to; an error if stopped.
    fn row(&self, plan: &Plan, settings: &Settings, cal: frds_pro_engine::stream::Calibration) -> Result<Stream> {
        let Every { tell, engine, check, info, names, cost, size, memory, total, started } = *self;
        let path = &check.path;
        let mut stream = Stream::new(plan.clone(), settings.clone(), cal, (size.batch_values / cost).max(1) as usize, size.in_flight, None);
        // Rows hashed to find repeats across the whole file: about 50 bytes each as measured on 20 million rows,
        // in a quarter of the memory a check may use.
        stream.most_hashed = (memory / 4 / 50) as usize;
        let chunk = (CHUNK_VALUES / cost).max(1000);
        // Text as codes, not a string per cell.
        let scan = engine.scan_columns(path, names, chunk, true)?;
        let dtype: HashMap<&str, &str> = info.columns.iter().map(|c| (c.name.as_str(), c.dtype.as_str())).collect();
        // Chunks read ahead on a thread of their own, so reading and checking overlap; a few at most.
        type Chunk = (Vec<frds_pro_engine::Column>, Vec<Option<Vec<String>>>);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Chunk>>(size.ahead);
        let stop = &check.stop;
        let mut shown = Instant::now();
        std::thread::scope(|s| -> Result<()> {
            s.spawn(move || loop {
                match scan.next() {
                    Ok(Some(c)) => {
                        let mut labels = Vec::with_capacity(c.columns.len());
                        let cols = c
                            .columns
                            .into_iter()
                            .map(|(name, v)| frds_pro_engine::Column {
                                dtype: dtype.get(name.as_str()).copied().unwrap_or("").to_string(),
                                name,
                                values: match v {
                                    Values::Numbers(v) => {
                                        labels.push(None);
                                        frds_pro_engine::Values::Numbers(v)
                                    }
                                    Values::Texts(t) => {
                                        labels.push(None);
                                        frds_pro_engine::Values::Texts(t)
                                    }
                                    Values::Coded(c, l) => {
                                        labels.push(Some(l));
                                        frds_pro_engine::Values::Codes(c)
                                    }
                                },
                            })
                            .collect();
                        if tx.send(Ok((cols, labels))).is_err() {
                            return;
                        }
                    }
                    Ok(None) => return,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
            });
            // Taking the receiver along: dropped on the way out, even on a stop, it stops the reader.
            let rx = rx;
            for cols in rx.iter() {
                if stop.load(Ordering::Relaxed) {
                    return Err(Error::Other("stopped".into()));
                }
                let (cols, labels) = cols?;
                stream.add(cols, labels);
                if stream.scattered() {
                    return Ok(());
                }
                if shown.elapsed().as_millis() > 400 {
                    shown = Instant::now();
                    tell("progress", json!({ "done": stream.done(), "total": total, "seconds": started.elapsed().as_secs_f64() }));
                }
            }
            Ok(())
        })?;
        stream.flush();
        // Stopped as the last rows were judged: what is wanted now is the rows read first.
        if stop.load(Ordering::Relaxed) {
            return Err(Error::Other("stopped".into()));
        }
        Ok(stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A check of every row of FRDS_PRO_FILE, with each step's time and the app's memory.
    #[test]
    #[ignore]
    fn bench_whole_file() {
        let Ok(f) = std::env::var("FRDS_PRO_FILE") else { return };
        let engine = Arc::new(Engine::new(&std::env::temp_dir().join("frds-test-spill")).unwrap());
        let check = Check::new(PathBuf::from(f));
        // FRDS_PRO_OFF: rules to turn off, by id, to time what each costs.
        let off: Vec<String> = std::env::var("FRDS_PRO_OFF").map(|v| v.split(',').map(str::to_string).collect()).unwrap_or_default();
        if let Ok(e) = estimate(&engine, &check.path, &off) {
            println!("estimate: quick {:.1} s, every row {:?} s", e.quick, e.whole.map(|w| (w * 10.0).round() / 10.0));
        }
        let t = Instant::now();
        let monitor = Mutex::new(crate::jobs::UsageMonitor::default());
        let peak = std::sync::atomic::AtomicU64::new(0);
        let shown = std::sync::atomic::AtomicU64::new(0);
        let memory = || {
            let m = monitor.lock().unwrap_or_else(std::sync::PoisonError::into_inner).sample().memory / (1 << 20);
            peak.fetch_max(m, Ordering::Relaxed);
            m
        };
        let tell = |kind: &str, v: serde_json::Value| {
            match kind {
                "plan" => {
                    println!("{:>6.1}s plan: {} rows read of {}, in {} blocks ({:.1}s)", t.elapsed().as_secs_f64(), v["rows"], v["total"], v["blocks"], v["readSeconds"].as_f64().unwrap_or(0.0));
                    if std::env::var("FRDS_PRO_SHOW").is_ok() {
                        println!("   shape {}", v["plan"]["shape"]);
                        let roles: Vec<String> = v["plan"]["roles"].as_array().into_iter().flatten().map(|r| format!("{}={}", r["name"].as_str().unwrap_or(""), r["role"].as_str().unwrap_or(""))).collect();
                        println!("   roles {}", roles.join(" "));
                    }
                }
                "sample" => {
                    println!("{:>6.1}s sample checked ({:.1}s): {} issues", t.elapsed().as_secs_f64(), v["seconds"].as_f64().unwrap_or(0.0), v["analysis"]["issues"].as_array().map_or(0, |a| a.len()));
                    if std::env::var("FRDS_PRO_SHOW").is_ok() {
                        println!("   within {} time {}", v["settings"]["within"], v["settings"]["time"]);
                        for i in v["analysis"]["issues"].as_array().into_iter().flatten() {
                            println!("   s{} {} {} {}", i["weight"], i["kind"], i["column"].as_str().unwrap_or(""), i["count"]);
                        }
                        let a = &v["analysis"];
                        println!("   values {} observations {} repeated keys {} rows {}", a["values"].as_array().map_or(0, |x| x.len()), a["observations"].as_array().map_or(0, |x| x.len()), a["repeats"]["keys"].as_array().map_or(0, |x| x.len()), a["repeats"]["rows"].as_array().map_or(0, |x| x.len()));
                        for f in a["values"].as_array().into_iter().flatten().take(6) {
                            println!("     value {} row {} {}", f["column"], f["row"], f["reason"]["kind"]);
                        }
                    }
                }
                "progress" => {
                    let done = v["done"].as_u64().unwrap_or(0);
                    if std::env::var("FRDS_PRO_STOP_AT").ok().and_then(|v| v.parse::<u64>().ok()).is_some_and(|at| done > at) {
                        check.stop.store(true, Ordering::Relaxed);
                    }
                    if done / 2_000_000 != shown.swap(done, Ordering::Relaxed) / 2_000_000 {
                        println!("{:>6.1}s {} rows, {} MB", t.elapsed().as_secs_f64(), done, memory());
                    }
                }
                "whole" => {
                    println!("{:>6.1}s every row checked ({:.1}s), {} rows, together {}, split {}", t.elapsed().as_secs_f64(), v["seconds"].as_f64().unwrap_or(0.0), v["shape"]["rows"], v["together"], v["split"]);
                    println!("   series with findings: {}", v["analysis"]["byGroup"].as_array().map_or(0, |a| a.len()));
                    println!("   whole file: {} entities, {} periods, balanced {}, grouping {}", v["shape"]["entities"], v["shape"]["periods"], v["shape"]["balanced"], v["analysis"]["grouping"]);
                    for i in v["analysis"]["issues"].as_array().unwrap() {
                        println!("   w{} {} {} {} {}", i["weight"], i["kind"], i["column"].as_str().unwrap_or(""), i["p"]["reason"].as_str().unwrap_or(""), i["count"]);
                        if std::env::var("FRDS_PRO_SHOW").is_ok() && i["weight"] == 3 {
                            println!("     rows {}", i["rows"]);
                            println!("     top {}", i["p"]["top"]);
                        }
                    }
                }
                _ => println!("{kind}: {v}"),
            }
        };
        let budget = std::env::var("FRDS_PRO_MEMORY_MB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(8 << 30, |mb| mb << 20);
        let r = run(&tell, &engine, &check, &Request { off, ..Default::default() }, std::env::var("FRDS_PRO_QUICK").is_err(), budget);
        println!("{:.1}s: {:?}", t.elapsed().as_secs_f64(), r.err());
        let now = memory();
        if std::env::var("FRDS_PRO_SETTLE").is_ok() {
            std::thread::sleep(std::time::Duration::from_secs(5));
            println!("memory 5 s later: {} MB", memory());
        }
        println!("done in {:.1}s; memory now {now} MB, at most {} MB seen", t.elapsed().as_secs_f64(), peak.load(Ordering::Relaxed));
    }
}
