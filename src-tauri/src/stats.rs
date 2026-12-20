//! Column statistics, worked out in the background and kept for the session.
//!
//! Every file that is opened gets a job. Jobs run one at a time, the most
//! recently asked for first, on a DuckDB of their own limited to one thread
//! and a little memory, on a thread that Windows runs at background priority
//! for both processor and disk. They keep out of the way of the grid,
//! searching and whatever else the computer is doing.
//!
//! The file being looked at is not left to wait: its job goes first, puts
//! aside any other that is running, and runs at full speed.
//!
//! Results are kept in memory with the file's size and modification time,
//! so going back to a file that has not changed shows its statistics at
//! once; so are the most common values of a column. Nothing is written to
//! disk: worked out again, they take seconds even for large files.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::UNIX_EPOCH;

use duckdb::{Connection, InterruptHandle};

use crate::engine::{literal, offline_connection, ColumnStats};
use crate::error::{Error, Result};

/// How a job reads the file's rows.
#[derive(Clone)]
pub enum Source {
    /// A relation DuckDB reads the file through, and one to use instead if
    /// a value does not fit the types guessed from the first rows.
    Sql { relation: String, exact: Option<String> },
    /// Rows from frds's own readers (Stata, SPSS, SAS, Feather, Excel, R).
    Rows,
}

/// A file as it was when its statistics were worked out, and for a workbook, the sheet
/// chosen then: another sheet's rows are another dataset in the same file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Stamp {
    size: u64,
    modified: u128,
    sheet: u64,
}

impl Stamp {
    pub fn of(path: &Path) -> Option<Stamp> {
        let m = std::fs::metadata(path).ok()?;
        let modified = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
        Some(Stamp { size: m.len(), modified, sheet: crate::meta::excel::mark(path) })
    }
}

pub type Counts = Vec<(Option<String>, u64)>;

#[derive(Clone, Default)]
struct Entry {
    stamp: Option<Stamp>,
    stats: Option<Vec<ColumnStats>>,
    counts: HashMap<String, Counts>,
}

#[derive(Clone)]
struct Job {
    path: PathBuf,
    stamp: Stamp,
    source: Source,
    /// Someone is waiting for it: run at full speed.
    urgent: bool,
}

#[derive(Default)]
struct State {
    queue: VecDeque<Job>,
    /// The file being worked on and how to stop it.
    current: Option<(PathBuf, Arc<InterruptHandle>)>,
    /// The running job, to start again.
    running: Option<Job>,
    /// Why a file's statistics could not be worked out, until it changes.
    failed: HashMap<PathBuf, (Stamp, String)>,
    /// The running job's file was closed: an interrupt stops a query, but
    /// not rows being loaded, so the job checks this between the two.
    stop: bool,
    /// The running job was put aside for an urgent one, to run again later.
    put_aside: bool,
    /// Whether the running job is urgent.
    urgent: bool,
    /// The running job's work is done; it is being kept and told, too late to put aside.
    finishing: bool,
}

pub type OnReady = Arc<dyn Fn(&Path) + Send + Sync>;

pub struct Stats {
    state: Mutex<State>,
    wake: Condvar,
    /// Kept results, by file.
    cache: Mutex<HashMap<PathBuf, Entry>>,
    on_ready: Mutex<Option<OnReady>>,
    /// Where jobs load rows from frds's own readers, removed after each.
    work: PathBuf,
}

/// What `Stats::get` knows of a file's statistics.
pub enum Known {
    Ready(Vec<ColumnStats>),
    Failed(String),
    /// Being worked out; `on_ready` is called when they are.
    Pending,
}

impl Stats {
    pub fn start(work: PathBuf) -> Arc<Stats> {
        let s = Arc::new(Stats {
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
            cache: Mutex::new(HashMap::new()),
            on_ready: Mutex::new(None),
            work,
        });
        let me = s.clone();
        std::thread::Builder::new().name("frds-stats".into()).spawn(move || me.run()).expect("failed to start statistics");
        s
    }

    pub fn on_ready(&self, f: OnReady) {
        *self.on_ready.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(f);
    }

    /// The kept entry for a file, if it is for the file as it is now.
    fn entry(&self, path: &Path, stamp: Stamp) -> Option<Entry> {
        let cache = self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.get(path).filter(|e| e.stamp == Some(stamp)).cloned()
    }

    fn update(&self, path: &Path, stamp: Stamp, f: impl FnOnce(&mut Entry)) {
        let mut e = self.entry(path, stamp).unwrap_or_else(|| Entry { stamp: Some(stamp), ..Entry::default() });
        f(&mut e);
        self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(path.to_path_buf(), e);
    }

    /// Work out a file's statistics in the background unless they are kept.
    pub fn queue(&self, path: &Path, source: Source) {
        let Some(stamp) = Stamp::of(path) else { return };
        if self.entry(path, stamp).is_some_and(|e| e.stats.is_some()) {
            return;
        }
        let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Being worked out now, as the file is now: a job started before the file changed answers for what the
        // file was, and the file as it is still needs its own.
        if s.failed.get(path).is_some_and(|(st, _)| *st == stamp) || (s.current.is_some() && s.running.as_ref().is_some_and(|j| j.path == path && j.stamp == stamp)) {
            return;
        }
        s.queue.retain(|j| j.path != path);
        s.queue.push_front(Job { path: path.to_path_buf(), stamp, source, urgent: false });
        drop(s);
        self.wake.notify_one();
    }

    /// The statistics of a file, if they are ready; asking moves its job to
    /// the front of the queue.
    pub fn get(&self, path: &Path) -> Known {
        let Some(stamp) = Stamp::of(path) else { return Known::Failed("the file is gone".into()) };
        if let Some(stats) = self.entry(path, stamp).and_then(|e| e.stats) {
            return Known::Ready(stats);
        }
        let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((st, e)) = s.failed.get(path) {
            if *st == stamp {
                return Known::Failed(e.clone());
            }
        }
        if let Some(i) = s.queue.iter().position(|j| j.path == path) {
            let job = s.queue.remove(i).unwrap();
            s.queue.push_front(job);
        }
        Known::Pending
    }

    /// Run the job for `path` next, at full speed, putting aside a quiet job
    /// that is running for another file.
    /// Returns whether a job for another file, still at work, was put aside for it.
    pub fn hurry(&self, path: &Path) -> bool {
        let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.urgent {
            return false;
        }
        let mine = s.current.as_ref().is_some_and(|(p, _)| p == path);
        let job = if mine {
            // Its own job is running quietly: start it again at full speed.
            s.running.clone()
        } else {
            s.queue.iter().position(|j| j.path == path).and_then(|i| s.queue.remove(i))
        };
        let Some(job) = job else { return false };
        s.queue.push_front(Job { urgent: true, ..job });
        if s.current.is_some() && !s.finishing {
            s.stop = true;
            s.put_aside = !mine;
            if let Some((_, h)) = &s.current {
                h.interrupt();
            }
            return !mine;
        }
        false
    }

    /// Keep statistics worked out elsewhere, dropping the file's job.
    pub fn keep(&self, path: &Path, stats: &[ColumnStats]) {
        let Some(stamp) = Stamp::of(path) else { return };
        self.cancel(path);
        self.update(path, stamp, |e| e.stats = Some(stats.to_vec()));
    }

    /// Kept most common values of a column.
    pub fn counts(&self, path: &Path, column: &str) -> Option<Counts> {
        self.entry(path, Stamp::of(path)?)?.counts.get(column).cloned()
    }

    pub fn keep_counts(&self, path: &Path, column: &str, counts: &Counts) {
        if let Some(stamp) = Stamp::of(path) {
            self.update(path, stamp, |e| {
                e.counts.insert(column.to_string(), counts.clone());
            });
        }
    }

    /// Drop a closed file's job, stopping it if it is running. Returns whether it stopped
    /// one still at work (one already done is kept).
    pub fn cancel(&self, path: &Path) -> bool {
        let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        s.queue.retain(|j| j.path != path);
        if s.current.as_ref().is_some_and(|(p, _)| p == path) && !s.finishing {
            s.stop = true;
            if let Some((_, h)) = &s.current {
                h.interrupt();
            }
            return true;
        }
        false
    }

    fn run(self: Arc<Stats>) {
        background_priority();
        let conn = match quiet_connection(&self.work) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("statistics are not available: {e}");
                return;
            }
        };
        loop {
            // A job is taken and marked running in one step: `idle` never sees it in neither.
            let job = {
                let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let job = loop {
                    if let Some(j) = s.queue.pop_front() {
                        break j;
                    }
                    s = self.wake.wait(s).unwrap_or_else(std::sync::PoisonError::into_inner);
                };
                s.current = Some((job.path.clone(), conn.interrupt_handle()));
                s.running = Some(job.clone());
                s.stop = false;
                s.put_aside = false;
                s.finishing = false;
                s.urgent = job.urgent;
                job
            };
            if Stamp::of(&job.path) != Some(job.stamp) || self.entry(&job.path, job.stamp).is_some_and(|e| e.stats.is_some()) {
                let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                s.current = None;
                s.running = None;
                continue;
            }
            pace(&conn, job.urgent);
            // A panic while working one file out fails that file, not the statistics thread.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.work_out(&conn, &job)))
                .unwrap_or_else(|_| Err(Error::Other("statistics stopped on an error".into())));
            let stopped = {
                let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                // A job stopped because its file closed is simply dropped.
                let stopped = s.stop || result.as_ref().is_err_and(|e| e.to_string().contains("nterrupt"));
                if stopped {
                    s.current = None;
                    s.running = None;
                } else {
                    s.finishing = true;
                }
                if stopped && s.put_aside && !s.queue.iter().any(|j| j.path == job.path) {
                    s.queue.push_back(Job { urgent: false, ..job.clone() });
                }
                if let (Err(e), false) = (&result, stopped) {
                    s.failed.insert(job.path.clone(), (job.stamp, e.to_string()));
                }
                stopped
            };
            if stopped {
                continue;
            }
            if let Ok(stats) = result {
                self.update(&job.path, job.stamp, |e| e.stats = Some(stats));
            }
            let notify = self.on_ready.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
            if let Some(f) = notify {
                f(&job.path);
            }
            // Only now idle: the statistics are kept and told, so `idle` means done.
            let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            s.current = None;
            s.running = None;
            s.finishing = false;
        }
    }

    /// Wait until the job for `path` is running (for tests).
    #[cfg(test)]
    pub fn wait_running(&self, path: &Path) {
        while !self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).current.as_ref().is_some_and(|(p, _)| p == path) {
            std::thread::yield_now();
        }
    }

    /// Wait until no job is queued or running (for tests).
    #[cfg(test)]
    pub fn idle(&self) {
        loop {
            {
                let s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if s.queue.is_empty() && s.current.is_none() {
                    return;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

/// Full speed for a job someone waits for; otherwise one thread at
/// background priority.
fn pace(conn: &Connection, urgent: bool) {
    let threads = if urgent { std::thread::available_parallelism().map_or(4, |n| n.get()) } else { 1 };
    let memory = if urgent { "2GB" } else { "512MB" };
    let _ = conn.execute_batch(&format!("SET threads = {threads}; SET memory_limit = '{memory}';"));
    if urgent {
        normal_priority();
    } else {
        background_priority();
    }
}

/// A DuckDB of its own: one thread, a little memory, spilling to `work`.
pub(crate) fn quiet_connection(work: &Path) -> Result<Connection> {
    let conn = offline_connection()?;
    conn.execute_batch(&format!(
        "SET threads = 1; SET memory_limit = '512MB'; SET preserve_insertion_order = false; SET temp_directory = {};",
        literal(&work.join("stats").to_string_lossy())
    ))?;
    Ok(conn)
}

impl Stats {
    fn work_out(&self, conn: &Connection, job: &Job) -> Result<Vec<ColumnStats>> {
        match &job.source {
            Source::Sql { relation, exact } => match summarize(conn, relation) {
                Err(e) if exact.as_ref().is_some_and(|x| x != relation) && e.to_string().contains("onver") => {
                    summarize(conn, exact.as_ref().unwrap())
                }
                r => r,
            },
            // Read in one pass on as many threads as the job may use.
            Source::Rows => {
                let threads = if job.urgent { std::thread::available_parallelism().map_or(4, |n| n.get()) } else { 1 };
                let stop = || self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).stop;
                crate::profile::profile(&job.path, threads, &stop)
            }
        }
    }
}

/// DuckDB's summary of every column of `relation`.
///
/// NaN counts as missing, as in pandas and in frds's own summaries: DuckDB
/// would otherwise fail the standard deviation of a column holding one
/// ("STDDEV_SAMP is out of range"), and with it every column's statistics.
/// If an infinity makes it fail all the same, or leaves a mean or a standard
/// deviation that is not a number (as DuckDB 2 does, where earlier versions
/// failed), values that are not finite are left out of the floating-point
/// columns.
pub fn summarize(conn: &Connection, relation: &str) -> Result<Vec<ColumnStats>> {
    let not_a_number = |v: &Option<String>| v.as_deref().is_some_and(|s| matches!(s.trim_start_matches('-'), "nan" | "inf"));
    match summarize_with(conn, relation, "isnan") {
        Err(e) if e.to_string().contains("out of range") => summarize_with(conn, relation, "NOT isfinite"),
        Ok(s) if s.iter().any(|c| not_a_number(&c.mean) || not_a_number(&c.std)) => summarize_with(conn, relation, "NOT isfinite"),
        r => r,
    }
}

/// `summarize`, with the values of floating-point columns for which `drop`
/// holds (`isnan`, `NOT isfinite`) counted as missing.
fn summarize_with(conn: &Connection, relation: &str, drop: &str) -> Result<Vec<ColumnStats>> {
    let columns = crate::engine::describe(conn, relation)?;
    let select: Vec<String> = columns
        .iter()
        .map(|c| {
            let name = crate::engine::ident(&c.name);
            if matches!(c.dtype.as_str(), "DOUBLE" | "FLOAT" | "REAL") {
                format!("CASE WHEN {drop}({name}) THEN NULL ELSE {name} END AS {name}")
            } else {
                name
            }
        })
        .collect();
    let select = if select.is_empty() { "*".to_string() } else { select.join(", ") };
    // The distinct count is an estimate (HyperLogLog), so it is held to the values there are. How many there are
    // comes from a percentage of two decimals: of a column nearly all missing, that says only that they are few
    // (40 values in a million rows are "100.00%" missing), so there it is held to the most the percentage allows.
    let sql = format!(
        "SELECT column_name, column_type, \
         CAST(min AS VARCHAR), CAST(max AS VARCHAR), \
         CAST(least(approx_unique, CASE WHEN null_percentage > 99 THEN ceil(count * (100.005 - null_percentage) / 100) ELSE round(count * (100 - coalesce(null_percentage, 0)) / 100) END::BIGINT) AS VARCHAR), \
         CAST(avg AS VARCHAR), CAST(std AS VARCHAR), CAST(q25 AS VARCHAR), \
         CAST(q50 AS VARCHAR), CAST(q75 AS VARCHAR), CAST(null_percentage AS VARCHAR) \
         FROM (SUMMARIZE SELECT {select} FROM {relation})"
    );
    let mut stmt = conn.prepare(&sql)?;
    let stats = stmt
        .query_map([], |r| {
            Ok(ColumnStats {
                name: r.get(0)?,
                dtype: r.get(1)?,
                min: r.get(2)?,
                max: r.get(3)?,
                approx_unique: r.get(4)?,
                mean: r.get(5)?,
                std: r.get(6)?,
                q25: r.get(7)?,
                q50: r.get(8)?,
                q75: r.get(9)?,
                null_percentage: r.get(10)?,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(Error::from)?;
    Ok(stats)
}

thread_local! {
    static BACKGROUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread runs at background priority.
pub fn in_background() -> bool {
    BACKGROUND.with(|b| b.get())
}

/// Undo `background_priority`.
pub fn normal_priority() {
    let was_background = BACKGROUND.with(|b| b.replace(false));
    #[cfg(not(windows))]
    let _ = was_background;
    #[cfg(windows)]
    if was_background {
        // SAFETY: changes only this thread's priority.
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_END};
            SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END);
        }
    }
}

/// Run this thread at background priority: on Windows the processor, disk
/// and memory all give way to other work.
pub fn background_priority() {
    let already = BACKGROUND.with(|b| b.replace(true));
    #[cfg(not(windows))]
    let _ = already;
    #[cfg(windows)]
    if !already {
        // SAFETY: changes only this thread's priority.
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN};
            SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::engine::Engine;
    use std::path::Path;
    use std::sync::Arc;

    fn wait_ready(e: &Engine, path: &Path) -> Vec<crate::engine::ColumnStats> {
        for _ in 0..2000 {
            if let Some(s) = e.background_stats(path).unwrap() {
                return s;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("no statistics for {path:?}");
    }

    #[test]
    fn a_file_changed_while_its_job_runs_is_queued_as_it_is_now() {
        use super::{Job, Source, Stamp, State, Stats};
        use std::collections::HashMap;
        use std::sync::{Condvar, Mutex};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.csv");
        std::fs::write(&path, "a\n1\n").unwrap();
        let s = Stats { state: Mutex::new(State::default()), wake: Condvar::new(), cache: Mutex::new(HashMap::new()), on_ready: Mutex::new(None), work: dir.path().join("work") };
        let job = Job { path: path.clone(), stamp: Stamp::of(&path).unwrap(), source: Source::Rows, urgent: false };
        let conn = duckdb::Connection::open_in_memory().unwrap();
        {
            let mut st = s.state.lock().unwrap();
            st.current = Some((path.clone(), conn.interrupt_handle()));
            st.running = Some(job.clone());
        }
        s.queue(&path, Source::Rows);
        assert!(s.state.lock().unwrap().queue.is_empty(), "being worked out as it is: not asked for twice");
        std::fs::write(&path, "a\n1\n2\n3\n").unwrap();
        s.queue(&path, Source::Rows);
        let st = s.state.lock().unwrap();
        assert_eq!(st.queue.len(), 1);
        assert!(st.queue[0].stamp != job.stamp && Some(st.queue[0].stamp) == Stamp::of(&path));
    }

    #[test]
    fn a_distinct_count_is_never_more_than_the_values_there_are() {
        let conn = duckdb::Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE t AS SELECT range::DOUBLE AS id, CASE WHEN range % 2 = 0 THEN range END AS half FROM range(5000)").unwrap();
        let stats = super::summarize(&conn, "t").unwrap();
        let unique = |name: &str| stats.iter().find(|c| c.name == name).unwrap().approx_unique.as_deref().unwrap().parse::<u64>().unwrap();
        assert!(unique("id") <= 5000, "{}", unique("id"));
        assert!(unique("half") <= 2500, "{}", unique("half"));
        // Few values among very many rows: counted, though the share missing rounds to all of them.
        conn.execute_batch("CREATE TABLE few AS SELECT CASE WHEN range < 40 THEN range END AS x, CASE WHEN range < 140 THEN range END AS y FROM range(1000000)").unwrap();
        let stats = super::summarize(&conn, "few").unwrap();
        let unique = |name: &str| stats.iter().find(|c| c.name == name).unwrap().approx_unique.as_deref().unwrap().parse::<u64>().unwrap();
        assert!((35..=50).contains(&unique("x")), "{}", unique("x"));
        assert!((125..=150).contains(&unique("y")), "{}", unique("y"));
    }

    #[test]
    fn works_out_statistics_in_the_background_and_keeps_them() {
        let dir = tempfile::tempdir().unwrap();
        let csv = dir.path().join("a.csv");
        std::fs::write(&csv, "permno,ret,name
1,0.5,x
2,,y
3,0.25,
").unwrap();
        let mut paths = vec![csv.clone()];
        for f in ["funda_v118.dta", "funda.sas7bdat", "prices.feather", "kinds.rds"] {
            paths.push(crate::meta::tests::fixture(f));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let e = Engine::new(&dir.path().join("spill")).unwrap();
        e.stats_jobs.on_ready(Arc::new(move |p: &Path| tx.send(p.to_path_buf()).unwrap()));
        for p in &paths {
            e.open(p).unwrap();
        }
        e.stats_jobs.idle();
        let mut want = Vec::new();
        for p in &paths {
            let s = wait_ready(&e, p);
            // As DuckDB works them out, but for quartiles: both estimate
            // them, DuckDB between values and the job at one.
            let duck = e.stats(p).unwrap();
            let strip = |v: &[crate::engine::ColumnStats]| {
                v.iter().map(|c| crate::engine::ColumnStats { q25: None, q50: None, q75: None, ..c.clone() }).collect::<Vec<_>>()
            };
            assert_eq!(strip(&s), strip(&duck), "{p:?}");
            for (a, b) in s.iter().zip(&duck) {
                assert_eq!(a.q50.is_some(), b.q50.is_some(), "{p:?} {}", a.name);
            }
            want.push(s);
        }
        let mut told: Vec<_> = rx.try_iter().collect();
        told.sort();
        let mut sorted = paths.clone();
        sorted.sort();
        assert_eq!(told, sorted, "each is announced once");
        let ret = want[0].iter().find(|c| c.name == "ret").unwrap();
        assert_eq!(ret.max.as_deref(), Some("0.5"));

        // Value counts are kept too.
        let counts = e.value_counts(&csv, "name", 5).unwrap();

        // Going back to a file finds them kept, with no job to run.
        for (p, s) in paths.iter().zip(&want) {
            e.close(p).unwrap();
            e.open(p).unwrap();
            assert_eq!(e.background_stats(p).unwrap().as_ref(), Some(s), "{p:?}");
        }
        assert_eq!(e.stats_jobs.counts(&csv, "name"), Some(counts));
        // Until the file changes (dated a minute on, so the change shows on any file system).
        std::fs::write(&csv, "permno,ret,name
1,9.5,x
").unwrap();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
        std::fs::File::options().write(true).open(&csv).unwrap().set_modified(later).unwrap();
        e.open(&csv).unwrap();
        let s = wait_ready(&e, &csv);
        assert_eq!(s.iter().find(|c| c.name == "ret").unwrap().max.as_deref(), Some("9.5"));
        assert_eq!(e.stats_jobs.counts(&csv, "name"), None);
    }

    /// How much the background job slows paging, and how long it takes, on
    /// FRDS_STATS_FILE.
    #[test]
    #[ignore]
    fn bench_background_job() {
        let Ok(f) = std::env::var("FRDS_STATS_FILE") else { return };
        let path = std::path::PathBuf::from(f);
        let dir = tempfile::tempdir().unwrap();
        let e = Engine::new(&dir.path().join("spill")).unwrap();
        let t = std::time::Instant::now();
        e.open(&path).unwrap();
        println!("open {} ms", t.elapsed().as_millis());
        let mut during = Vec::new();
        let mut at = 0u64;
        while e.background_stats(&path).unwrap().is_none() {
            let t = std::time::Instant::now();
            e.rows(&path, at * 997 % 1_900_000, 200).unwrap();
            during.push(t.elapsed().as_micros());
            at += 1;
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let job = t.elapsed();
        let mut after = Vec::new();
        for i in 0..50 {
            let t = std::time::Instant::now();
            e.rows(&path, i * 997 % 1_900_000, 200).unwrap();
            after.push(t.elapsed().as_micros());
        }
        let median = |v: &mut Vec<u128>| { v.sort(); v[v.len() / 2] };
        println!("job done {} ms after open; page median {} us during ({} pages), {} us after", job.as_millis(), median(&mut during), during.len(), median(&mut after));
    }

    fn big_csv(dir: &Path, name: &str, rows: usize) -> std::path::PathBuf {
        let p = dir.join(name);
        let mut text = String::from("a,b,c
");
        for i in 0..rows {
            text.push_str(&format!("{i},{},{}
", i * 7 % 1000, i % 13));
        }
        std::fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn nan_counts_as_missing_and_infinity_does_not_stop_statistics() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("nan.csv");
        std::fs::write(&p, "a,b,c\n1,0.5,1\n2,nan,2\n3,0.25,inf\n4,nan,-inf\n").unwrap();
        let e = Engine::new(&dir.path().join("spill")).unwrap();
        e.open(&p).unwrap();
        let s = e.stats(&p).unwrap();
        let b = s.iter().find(|c| c.name == "b").unwrap();
        assert_eq!(b.null_percentage.as_deref(), Some("50.00"), "{b:?}");
        assert_eq!(b.max.as_deref(), Some("0.5"));
        assert!(b.std.is_some());
        // Infinities overflow the standard deviation: left out after all.
        let c = s.iter().find(|c| c.name == "c").unwrap();
        assert_eq!(c.max.as_deref(), Some("2.0"), "{c:?}");
        assert_eq!(e.background_stats(&p).unwrap().map(|v| v.len()), Some(3));
    }

    #[test]
    fn the_file_being_looked_at_goes_first() {
        let dir = tempfile::tempdir().unwrap();
        let first = big_csv(dir.path(), "first.csv", 3_000_000);
        let second = big_csv(dir.path(), "second.csv", 200_000);
        let e = Engine::new(&dir.path().join("spill")).unwrap();
        e.set_large_bytes(1);
        let (tx, rx) = std::sync::mpsc::channel();
        e.stats_jobs.on_ready(Arc::new(move |p: &Path| tx.send(p.to_path_buf()).unwrap()));
        e.open(&first).unwrap();
        e.stats_jobs.wait_running(&first);
        e.open(&second).unwrap();
        // Looking at the second puts the first, running quietly, aside, unless it is
        // already done; either way both are worked out, and one put aside comes second.
        let aside = e.stats_jobs.hurry(&second);
        let told = [rx.recv().unwrap(), rx.recv().unwrap()];
        if aside {
            assert_eq!(told, [second.clone(), first.clone()]);
        } else {
            assert!(told.contains(&first) && told.contains(&second), "{told:?}");
        }
        assert!(e.background_stats(&second).unwrap().is_some());
        assert!(e.background_stats(&first).unwrap().is_some());
    }

    #[test]
    fn a_loaded_file_being_looked_at_is_summarized_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let p = big_csv(dir.path(), "small.csv", 100_000);
        let e = Engine::new(&dir.path().join("spill")).unwrap();
        e.open(&p).unwrap();
        let s = e.background_stats(&p).unwrap().expect("at once");
        assert_eq!(s.len(), 3);
        e.stats_jobs.idle();
        assert_eq!(e.background_stats(&p).unwrap(), Some(s), "kept");
    }

    #[test]
    fn a_new_sort_stops_the_one_running() {
        let dir = tempfile::tempdir().unwrap();
        let p = big_csv(dir.path(), "sort.csv", 3_000_000);
        let e = Arc::new(Engine::new(&dir.path().join("spill")).unwrap());
        e.set_large_bytes(1);
        e.open(&p).unwrap();
        let (e2, p2) = (e.clone(), p.clone());
        let slow = std::thread::spawn(move || e2.view(&p2, None, Some(("b", true))));
        while e.busy_with(&p).is_empty() {
            std::thread::yield_now();
        }
        let quick = e.view(&p, Some("a = 5"), None).unwrap();
        assert_eq!(quick.row_count, 1);
        let r = slow.join().unwrap();
        assert!(r.as_ref().is_err_and(|e| e.to_string().contains("nterrupt")), "{:?}", r.map(|i| i.row_count));
    }

    #[test]
    fn closing_a_file_stops_its_job() {
        let dir = tempfile::tempdir().unwrap();
        let csv = dir.path().join("big.csv");
        let mut text = String::from("a,b,c
");
        for i in 0..2_000_000 {
            text.push_str(&format!("{i},{},{}
", i * 7 % 1000, i % 13));
        }
        std::fs::write(&csv, text).unwrap();
        let e = Engine::new(&dir.path().join("spill")).unwrap();
        e.set_large_bytes(1);
        e.open(&csv).unwrap();
        e.stats_jobs.wait_running(&csv);
        // Stopped at work, nothing is kept; done just before, it is, rightly.
        let stopped = e.stats_jobs.cancel(&csv);
        e.close(&csv).unwrap();
        e.stats_jobs.idle();
        if stopped {
            assert!(e.stats_jobs.counts(&csv, "a").is_none());
            e.open(&csv).unwrap();
            assert!(e.background_stats(&csv).unwrap().is_none(), "nothing was kept from the stopped job");
        }
    }
}
