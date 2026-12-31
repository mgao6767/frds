//! Read-only access to tabular files through DuckDB.
//!
//! Each opened file gets a relation that later queries select from. CSV and
//! TSV files are loaded once into an in-memory table so that scrolling to any
//! row is cheap. Parquet files are queried in place, since DuckDB can read
//! them selectively. Files larger than a set size are not loaded: their
//! pages are read from the file as they are shown (see `window`), and
//! filters, sorts and statistics read the file as they go.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use duckdb::{Connection, InterruptHandle};
use serde::Serialize;

use crate::error::{Error, Result};
use crate::t;

mod query;

use query::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    #[default]
    Csv,
    Tsv,
    Parquet,
    Json,
    /// The result of a query rather than a file.
    Query,
    /// Formats frds reads itself and loads into DuckDB.
    Stata,
    Spss,
    Excel,
    Feather,
    Sas,
    /// R's .rds and .RData.
    R,
}

impl Format {
    pub fn from_path(path: &Path) -> Option<Format> {
        let mut ext = path.extension()?.to_str()?.to_ascii_lowercase();
        // A compressed text file, such as x.csv.gz: DuckDB reads it as it is.
        if matches!(ext.as_str(), "gz" | "zst") {
            ext = Path::new(path.file_stem()?).extension()?.to_str()?.to_ascii_lowercase();
            if !matches!(ext.as_str(), "csv" | "tsv" | "tab" | "json" | "jsonl" | "ndjson") {
                return None;
            }
        }
        match ext.as_str() {
            "csv" => Some(Format::Csv),
            "tsv" | "tab" => Some(Format::Tsv),
            "parquet" | "pq" => Some(Format::Parquet),
            "json" | "jsonl" | "ndjson" => Some(Format::Json),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Column {
    pub name: String,
    pub dtype: String,
    /// The variable label, for formats that have them (Stata, SPSS).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct DatasetInfo {
    pub path: String,
    pub format: Format,
    pub row_count: u64,
    pub columns: Vec<Column>,
    pub file_size: u64,
    /// Set when the file could only be read with relaxed settings.
    pub note: Option<String>,
    /// The file is too large to load: its rows are read as they are shown.
    pub large: bool,
    /// `row_count` is a guess while the rows are being counted.
    pub counting: bool,
    /// While counting, `row_count` is the rows read so far rather than an
    /// estimate: there are at least that many.
    pub at_least: bool,
    /// For a sorted view whose rest are still being sorted, the rows sorted so far: the
    /// first ones. Pages past them wait, and an event says when every row is sorted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_sorted: Option<u64>,
    /// For a workbook, the sheet its rows are read from: another sheet may be chosen to show,
    /// and what reads the open file (a check, a comparison) reads that one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ColumnStats {
    pub name: String,
    pub dtype: String,
    pub min: Option<String>,
    pub max: Option<String>,
    pub approx_unique: Option<String>,
    pub mean: Option<String>,
    pub std: Option<String>,
    pub q25: Option<String>,
    pub q50: Option<String>,
    pub q75: Option<String>,
    pub null_percentage: Option<String>,
}

struct Opened {
    relation: String,
    info: DatasetInfo,
    modified: Option<SystemTime>,
    large: Option<Arc<Large>>,
    /// A file holding the rows, removed when they are closed.
    file: Option<PathBuf>,
    /// How background statistics read the file; none for query results.
    stats: Option<crate::stats::Source>,
    /// A sorted view whose first rows are ready while the rest are sorted.
    head: Option<Arc<Head>>,
}

/// Sorts every row of a view, on a thread of its own, ending early when told it is stopped:
/// the relation to read them by, and the file holding them.
type SortJob = Box<dyn FnOnce(&Connection, &dyn Fn() -> bool) -> Result<(String, Option<PathBuf>)> + Send>;

/// Called with a sorted view once every row of it is sorted, its pages from then on read
/// from them: pages read before, from its first rows, may have put rows that tie in another order.
pub type OnSorted = Arc<dyn Fn(&Path) + Send + Sync>;

/// Values read at a time when a sort's first rows are kept as a file is read through.
const HEAD_CELLS: u64 = 8 << 20;

/// Rows a sort shows first, found in one pass without sorting the rest.
const HEAD_ROWS: u64 = 10_000;

/// The first rows of a sorted view, which pages past them wait for every row to be sorted.
struct Head {
    rows: u64,
    /// The table holding them, freed with the view: a page being read may still use it.
    table: String,
    /// Set once every row is sorted: done, or why not.
    done: Mutex<Option<std::result::Result<(), String>>>,
    ready: std::sync::Condvar,
}

impl Head {
    fn finish(&self, r: std::result::Result<(), String>) {
        *self.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(r);
        self.ready.notify_all();
    }

    fn wait(&self) -> Result<()> {
        let mut done = self.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        while done.is_none() {
            done = self.ready.wait(done).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        done.clone().unwrap_or(Ok(())).map_err(Error::Other)
    }
}

impl Opened {
    fn info(&self) -> DatasetInfo {
        let mut info = self.info.clone();
        if let Some(n) = self.large.as_ref().and_then(|l| l.window.count()) {
            info.row_count = n;
            info.counting = false;
            info.at_least = false;
        }
        info
    }
}

/// A file read a page at a time.
struct Large {
    window: Box<dyn crate::window::Window>,
    /// What filters, sorts and statistics read: DuckDB reading the file, or
    /// for formats DuckDB cannot read, a table loaded when first needed
    /// (empty until then).
    relation: Mutex<String>,
    /// For a CSV file, the relation to use instead when a value late in the
    /// file does not fit the type guessed from its first rows.
    exact: Option<String>,
    /// Held while the rows are loaded, so they are loaded once.
    loading: Mutex<()>,
    /// The database file the rows were loaded into, detached and removed
    /// with the file.
    attached: Mutex<Option<(Connection, String, PathBuf)>>,
}

impl Large {
    fn new(window: Box<dyn crate::window::Window>, relation: String, exact: Option<String>) -> Large {
        Large { window, relation: Mutex::new(relation), exact, loading: Mutex::new(()), attached: Mutex::new(None) }
    }
}

impl Drop for Large {
    fn drop(&mut self) {
        if let Some((conn, name, file)) = self.attached.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
            let _ = conn.execute_batch(&format!("DETACH {name}"));
            remove_db_file(&file);
        }
    }
}

/// Called with a file and its number of rows when they have been counted.
pub type OnCounted = Arc<dyn Fn(&Path, u64) + Send + Sync>;

/// Files of this size and larger are read a page at a time by default.
const DEFAULT_LARGE_BYTES: u64 = 1 << 30;

/// Rows read from a large file that cannot be entered in the middle when it
/// is opened, to show while it is counted.
const FIRST_ROWS: u64 = 10_000;

/// Ways to read a large delimited file, tried in order until one works.
/// Types are guessed from the first rows only: guessing from all of them
/// would mean reading the whole file before showing any.
const LARGE_CSV_ATTEMPTS: &[(&str, Option<&str>)] = &[
    ("sample_size=20480", None),
    ("sample_size=20480, encoding='latin-1'", Some("csv.note.latin1")),
    ("sample_size=20480, all_varchar=true, null_padding=true, strict_mode=false, ignore_errors=true", Some("csv.note.text")),
    (
        "sample_size=20480, all_varchar=true, null_padding=true, strict_mode=false, ignore_errors=true, encoding='latin-1'",
        Some("csv.note.latin1Text"),
    ),
];

/// How DuckDB would split a delimited file read with `options`, or `None`
/// for a delimiter of more than one character.
fn sniff(conn: &Connection, path: &Path, format: Format, options: &str) -> Result<Option<crate::window::csv::Dialect>> {
    let delim = if format == Format::Tsv { "delim='\\t', " } else { "" };
    let sql = format!(
        "SELECT Delimiter, Quote, Escape, SkipRows, HasHeader FROM sniff_csv({}, {delim}{options})",
        file_literal(path)
    );
    let (delim, quote, escape, skip, header): (String, String, String, i64, bool) =
        conn.query_row(&sql, [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?;
    let one = |s: &str| (s.len() == 1).then(|| s.as_bytes()[0]);
    let Some(delim) = one(&delim) else { return Ok(None) };
    let quote = one(&quote);
    Ok(Some(crate::window::csv::Dialect {
        delim,
        quote,
        escape: one(&escape).filter(|e| Some(*e) != quote),
        skip: skip.max(0) as u64,
        header,
        latin1: options.contains("latin-1"),
    }))
}

/// How a delimited file too large to load is read.
struct LargeCsv {
    source: String,
    /// The same with types guessed from every row (`Large::exact`).
    exact: String,
    columns: Vec<Column>,
    dialect: Option<crate::window::csv::Dialect>,
    note: Option<String>,
}

/// The first way of reading a large delimited file that works, from its first rows.
fn large_csv(conn: &Connection, path: &Path, format: Format) -> Result<LargeCsv> {
    let compressed = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gz") || e.eq_ignore_ascii_case("zst"));
    let mut last_err = None;
    let mut found = None;
    for (options, attempt_note) in LARGE_CSV_ATTEMPTS {
        let source = source_with(path, format, options);
        let dialect = if compressed { Ok(None) } else { sniff(conn, path, format, options) };
        match describe(conn, &source).and_then(|cols| Ok((cols, dialect?))) {
            Ok((cols, _)) if cols.len() == 1 && cols[0].name.contains(if format == Format::Tsv { '\t' } else { ',' }) => {
                last_err = Some(Error::Other(t!("error.csv.noColumns")));
            }
            Ok((cols, dialect)) => {
                let note = attempt_note.map(|key| crate::i18n::t(key, &[]));
                let exact = source_with(path, format, &options.replace("sample_size=20480", "sample_size=-1"));
                found = Some(LargeCsv { source, exact, columns: cols, dialect, note });
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    found.ok_or_else(|| last_err.unwrap_or_else(|| Error::Other(t!("error.csv.noColumns"))))
}

/// Where SQL reads a file's rows from for a moment (`Engine::lend`): what a tab already has, or something of its own,
/// freed with this.
pub(crate) struct Lent {
    pub relation: String,
    /// See `Large::exact`.
    pub exact: Option<String>,
    /// A table loaded for this alone.
    ours: Option<Connection>,
    /// A large file open in a tab: what it loaded stays while it is read here.
    _large: Option<Arc<Large>>,
}

impl Drop for Lent {
    fn drop(&mut self) {
        if let Some(conn) = &self.ours {
            drop_relation(conn, &self.relation);
        }
    }
}

/// Work running on an open file: its kind, how to interrupt its query, and
/// a flag that it was stopped.
type Running = (Task, Arc<InterruptHandle>, Arc<std::sync::atomic::AtomicBool>);

/// A file being read through once for a plugin; see `Engine::scan_columns`.
pub struct Scan {
    rx: std::sync::mpsc::Receiver<Result<Option<crate::columns::Columns>>>,
    ended: std::sync::atomic::AtomicBool,
}

impl Scan {
    /// The next chunk, or None once the file is read through. A reader that
    /// stops without saying the file is through has failed: that is an
    /// error, never a short file.
    pub fn next(&self) -> Result<Option<crate::columns::Columns>> {
        if self.ended.load(Ordering::Relaxed) {
            return Ok(None);
        }
        match self.rx.recv() {
            Ok(Ok(Some(c))) => Ok(Some(c)),
            Ok(Ok(None)) => {
                self.ended.store(true, Ordering::Relaxed);
                Ok(None)
            }
            Ok(Err(e)) => Err(e),
            Err(_) => Err(Error::Other(t!("error.scanStopped"))),
        }
    }
}

/// Kinds of work on an open file, which can be stopped on their own.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    /// A filter or sort.
    View,
    /// Counting a column's values.
    Counts,
    Stats,
    /// Columns read for a plugin.
    Read,
    /// The file being opened: read, or loaded into memory.
    Load,
}

/// A connection doing work on an open file; see `Engine::work`.
struct Work<'a> {
    engine: &'a Engine,
    path: PathBuf,
    handle: Arc<InterruptHandle>,
    /// Set when the work is stopped, which an interrupt alone misses if
    /// its query has not started yet.
    stopped: Arc<std::sync::atomic::AtomicBool>,
    conn: Connection,
}

impl Work<'_> {
    fn check(&self) -> Result<()> {
        if self.stopped.load(Ordering::Relaxed) {
            return Err(Error::Other("Interrupted".into()));
        }
        Ok(())
    }
}

impl Drop for Work<'_> {
    fn drop(&mut self) {
        let mut busy = self.engine.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(v) = busy.get_mut(&self.path) {
            v.retain(|(_, h, _)| !Arc::ptr_eq(h, &self.handle));
            if v.is_empty() {
                busy.remove(&self.path);
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = crate::own::remove_dir_all(&self.spill);
    }
}

fn remove_db_file(file: &Path) {
    let _ = crate::own::remove_file(file);
    let _ = crate::own::remove_file(file.with_extension("duckdb.wal"));
}

/// A folder for one engine's temporary files, inside `spill`, named for
/// the process. Folders that frds processes no longer running left behind,
/// say after a crash, are removed.
fn work_dir(spill: &Path) -> PathBuf {
    static ENGINES: AtomicU64 = AtomicU64::new(0);
    let me = std::process::id();
    if let Ok(entries) = std::fs::read_dir(spill) {
        let mut system = sysinfo::System::new();
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(pid) = name.strip_prefix("work-").and_then(|p| p.split('-').next()?.parse::<u32>().ok()) else { continue };
            if pid == me {
                continue;
            }
            let pid = sysinfo::Pid::from_u32(pid);
            system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
            if system.process(pid).is_none() {
                let _ = crate::own::remove_dir_all(e.path());
            }
        }
    }
    spill.join(format!("work-{me}-{}", ENGINES.fetch_add(1, Ordering::Relaxed)))
}

/// Load a large file of a format DuckDB cannot read into a database file named `name` among
/// `spill`'s temporary files, kept open by `attach`, once: the relation to read it by.
fn load_large_into(conn: &Connection, attach: Connection, spill: &Path, name: &str, path: &Path, l: &Large, stopped: &dyn Fn() -> bool) -> Result<String> {
    let _one = l.loading.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let current = l.relation.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    if !current.is_empty() {
        return Ok(current);
    }
    crate::own::create_dir_all(spill)?;
    let file = spill.join(format!("{name}.duckdb"));
    remove_db_file(&file);
    // The one database file DuckDB is given to write: among frds's temporary files, or not at all.
    crate::own::check(&file)?;
    conn.execute_batch(&format!("ATTACH {} AS {name}", literal(&file.to_string_lossy())))?;
    let loaded = conn
        .execute_batch(&format!("USE {name}"))
        .map_err(Error::from)
        .and_then(|()| crate::rows::load_until(conn, "t", path, stopped).map(|_| ()));
    let _ = conn.execute_batch("USE memory");
    if let Err(e) = loaded {
        let _ = conn.execute_batch(&format!("DETACH {name}"));
        remove_db_file(&file);
        return Err(e);
    }
    *l.attached.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((attach, name.to_string(), file));
    let relation = format!("{name}.t");
    l.relation.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone_from(&relation);
    Ok(relation)
}

/// A query's rows as table `table`, or in a Parquet file of that name among `spill`'s
/// temporary files when `on_disk` is set: the relation to read them by, and the file.
fn materialise(conn: &Connection, sql: &str, table: &str, on_disk: bool, spill: &Path) -> Result<(String, Option<PathBuf>)> {
    // Wrapping the query in CREATE TABLE AS or COPY means only a query is
    // accepted, never a statement that writes files or changes settings.
    if on_disk {
        crate::own::create_dir_all(spill)?;
        let file = spill.join(format!("{table}.parquet"));
        let _ = crate::own::remove_file(&file);
        // The one file a query's rows are written to: among frds's temporary files, or not at all.
        crate::own::check(&file)?;
        let name = literal(&file.to_string_lossy());
        let written = conn.execute(&format!("COPY ({sql}) TO {name} (FORMAT parquet)"), []);
        if let Err(e) = written {
            let _ = crate::own::remove_file(&file);
            return Err(e.into());
        }
        Ok((format!("read_parquet({name})"), Some(file)))
    } else {
        conn.execute(&format!("CREATE TABLE {table} AS {sql}"), [])?;
        Ok((table.to_string(), None))
    }
}

/// Free what an opened file holds.
fn forget(conn: &Connection, o: Opened) {
    drop_relation(conn, &o.relation);
    if let Some(h) = &o.head {
        drop_relation(conn, &h.table);
    }
    if let Some(f) = o.file {
        let _ = crate::own::remove_file(f);
    }
}

/// How far a glance at a file's statistics goes (`Engine::glance_stats`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Glance {
    /// Only statistics kept from before.
    Kept,
    /// Worked out now if the file is under the large-file size.
    Small,
    /// Worked out now, whatever its size.
    Any,
}

/// The error when rows asked for directly cannot be found that way.
pub const NOT_DIRECT: &str = "frds: not directly";

pub struct Engine {
    conn: Mutex<Connection>,
    /// Shared with a sort still running for a view (`Engine::view_of`).
    opened: Arc<Mutex<HashMap<PathBuf, Opened>>>,
    /// How many times each path has been closed, so that an open that finishes
    /// after its file was closed can tell, and free what it loaded.
    closes: Mutex<HashMap<PathBuf, u64>>,
    /// How often each open file has been read again in place of what was read before.
    replaced: Mutex<HashMap<PathBuf, u64>>,
    /// Files a tab has open: what is opened for a moment (a glance, a query) is let go
    /// after only if no tab has opened it meanwhile.
    held: Mutex<std::collections::HashSet<PathBuf>>,
    next_id: Mutex<u64>,
    spill: PathBuf,
    /// Queries running on each open file, to stop when it is closed.
    busy: Arc<Mutex<HashMap<PathBuf, Vec<Running>>>>,
    /// Files of at least this many bytes are read a page at a time.
    large_bytes: AtomicU64,
    on_counted: Mutex<Option<OnCounted>>,
    on_sorted: Mutex<Option<OnSorted>>,
    /// Rows a sort shows first (`HEAD_ROWS`; fewer in tests).
    head_rows: AtomicU64,
    /// Column statistics, worked out in the background and kept.
    pub stats_jobs: Arc<crate::stats::Stats>,
}

/// The SQL that reads a file of the given format.
///
/// For delimited files the column types are guessed from the first rows,
/// which is enough to describe the columns but not to load every row.
pub fn source_sql(path: &Path, format: Format) -> String {
    source_with(path, format, "sample_size=20480")
}

/// `options` are extra `read_csv` settings; other formats ignore them.
pub(crate) fn source_with(path: &Path, format: Format, options: &str) -> String {
    let p = file_literal(path);
    match format {
        Format::Csv => format!("read_csv({p}, {options})"),
        Format::Tsv => format!("read_csv({p}, delim='\\t', {options})"),
        Format::Json => format!("read_json_auto({p})"),
        Format::Parquet => format!("read_parquet({p})"),
        Format::Query | Format::Stata | Format::Spss | Format::Excel | Format::Feather | Format::Sas | Format::R => String::new(),
    }
}

const FAST_CSV: &str =
    "sample_size=20480, ignore_errors=true, store_rejects=true, rejects_table='frds_rejects', rejects_scan='frds_reject_scans'";

/// Ways to read a delimited file, tried in order until one works, with the
/// message key of a note
/// for the user when the result differs from what they might expect.
///
/// The first, fast attempt guesses types from a sample and records rows that
/// do not fit instead of failing on them; if any were recorded, types are
/// guessed again from the whole file, so a column that changes type late
/// (CRSP return codes, say) becomes text instead of stopping the load.
///
/// Short rows are padded with missing values and long ones given new columns: guessed from the whole file
/// without that, rows that disagree on their number of fields could be read in another layout, without the
/// header and without most rows, and nothing said.
const CSV_ATTEMPTS: &[(&str, Option<&str>)] = &[
    (FAST_CSV, None),
    ("sample_size=-1, null_padding=true", None),
    ("sample_size=-1, null_padding=true, encoding='latin-1'", Some("csv.note.latin1")),
    (
        "all_varchar=true, null_padding=true, strict_mode=false, ignore_errors=true",
        Some("csv.note.text"),
    ),
    (
        "all_varchar=true, null_padding=true, strict_mode=false, ignore_errors=true, encoding='latin-1'",
        Some("csv.note.latin1Text"),
    ),
];

/// A DuckDB connection that never downloads extensions. Parquet and JSON
/// support is compiled in, and data and code stay on this machine.
pub fn offline_connection() -> Result<Connection> {
    let conn = Connection::open_in_memory()?;
    conn.execute_batch("SET autoinstall_known_extensions = false; SET autoload_known_extensions = false;")?;
    Ok(conn)
}

/// A file's name as the engine keeps it open: its full path, without Windows' `\\?\` prefix.
pub(crate) fn named(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).map(crate::files::strip_verbatim).unwrap_or_else(|_| p.to_path_buf())
}

/// Quote a string as a SQL literal.
pub(crate) fn literal(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

/// One file's path as DuckDB reads it and no other: `[`, `*` and `?` in a name would be a pattern, and
/// `data[1].csv` would be read as `data1.csv` when that is there, or not found at all.
pub(crate) fn file_literal(path: &Path) -> String {
    let mut s = String::new();
    for c in path.to_string_lossy().chars() {
        match c {
            '[' | '*' | '?' => {
                s.push('[');
                s.push(c);
                s.push(']');
            }
            _ => s.push(c),
        }
    }
    literal(&s)
}

/// Quote a column name as a SQL identifier.
pub(crate) fn ident(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

impl Engine {
    /// `spill_dir` is where DuckDB may write temporary files when data does not
    /// fit in memory. It must not be inside a user's project.
    pub fn new(spill_dir: &Path) -> Result<Engine> {
        let conn = offline_connection()?;
        conn.execute_batch(&format!("SET temp_directory = {};", literal(&spill_dir.to_string_lossy())))?;
        // DuckDB would take up to 80% of memory for a large sort; a quarter
        // leaves room for everything else, and the rest goes to disk. The
        // setting for memory changes it (`set_memory`).
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        let limit_mb = ((system.total_memory() / 4) >> 20).max(2048);
        conn.execute_batch(&format!("SET memory_limit = '{limit_mb}MB';"))?;
        let spill = work_dir(spill_dir);
        Ok(Engine {
            conn: Mutex::new(conn),
            opened: Default::default(),
            closes: Mutex::new(HashMap::new()),
            replaced: Mutex::new(HashMap::new()),
            held: Mutex::new(std::collections::HashSet::new()),
            next_id: Mutex::new(0),
            stats_jobs: crate::stats::Stats::start(spill.join("stats")),
            spill,
            busy: Default::default(),
            large_bytes: AtomicU64::new(DEFAULT_LARGE_BYTES),
            on_counted: Mutex::new(None),
            on_sorted: Mutex::new(None),
            head_rows: AtomicU64::new(HEAD_ROWS),
        })
    }

    /// Files of at least `bytes` are read a page at a time instead of loaded.
    pub fn set_large_bytes(&self, bytes: u64) {
        self.large_bytes.store(bytes.max(1), Ordering::Relaxed);
    }

    /// Call `f` when the rows of a large file have been counted.
    pub fn on_counted(&self, f: OnCounted) {
        *self.on_counted.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(f);
    }

    #[cfg(test)]
    fn set_head_rows(&self, n: u64) {
        self.head_rows.store(n, Ordering::Relaxed);
    }

    /// Call `f` when every row of a sorted view is sorted (see `OnSorted`).
    pub fn on_sorted(&self, f: OnSorted) {
        *self.on_sorted.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(f);
    }

    /// Whether a file is read a page at a time. Excel and R files are
    /// always loaded: neither can be read in pieces.
    fn is_large(&self, format: Format, size: u64) -> bool {
        size >= self.large_bytes.load(Ordering::Relaxed)
            && matches!(format, Format::Csv | Format::Tsv | Format::Json | Format::Stata | Format::Spss | Format::Sas | Format::Feather)
    }

    /// A connection for work on an open file, stopped if the file is closed
    /// before it ends.
    fn work(&self, path: &Path, task: Task) -> Result<Work<'_>> {
        let conn = self.connection()?;
        let handle = conn.interrupt_handle();
        let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entry(path.to_path_buf()).or_default().push((task, handle.clone(), stopped.clone()));
        Ok(Work { engine: self, path: path.to_path_buf(), handle, stopped, conn })
    }

    /// A connection to the shared database for use on the current thread.
    pub(crate) fn connection(&self) -> Result<Connection> {
        Ok(self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner).try_clone()?)
    }

    pub(crate) fn fresh_table_name(&self) -> String {
        let mut id = self.next_id.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *id += 1;
        format!("ds_{}", *id)
    }

    /// Whether working on a file reads the file itself rather than rows already in memory: it is not open (and
    /// would be opened anew), it is Parquet, or it is large enough to be read a page at a time.
    pub fn reads_in_place(&self, path: &Path) -> bool {
        let format = Format::from_path(path);
        !self.is_open(path)
            || matches!(format, Some(Format::Parquet))
            || format.is_some_and(|f| std::fs::metadata(path).is_ok_and(|m| self.is_large(f, m.len())))
    }

    /// Whether a file is open as it now is on disk. One that changed stays open as it was until its tab reads it again.
    fn is_current(&self, path: &Path) -> bool {
        let Ok(modified) = std::fs::metadata(path).map(|m| m.modified().ok()) else { return false };
        self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path).is_some_and(|o| o.modified == modified)
    }

    /// Whether a file's rows, as they now are, are in memory already, so that reading them needs no file.
    pub(crate) fn holds_rows(&self, path: &Path) -> bool {
        if !self.is_current(path) {
            return false;
        }
        let opened = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        opened.get(path).is_some_and(|o| match &o.large {
            Some(l) => l.relation.lock().unwrap_or_else(std::sync::PoisonError::into_inner).starts_with("ds_"),
            None => o.relation.starts_with("ds_"),
        })
    }

    /// What reads a file's rows with SQL as its tab would, for a look at them that leaves no trace: a file open in a
    /// tab is read as the tab reads it unless it has changed on disk since, another is not put among the open files, so nothing that opens or closes it
    /// meanwhile is disturbed. A delimited file under the large-file size is loaded for this alone, which `conn` may be
    /// interrupted in; nothing larger is. `None` for a file only frds's own readers can read (`rows::read_some`).
    pub(crate) fn lend(&self, conn: &Connection, path: &Path, stopped: &dyn Fn() -> bool) -> Result<Option<Lent>> {
        if self.is_current(path) {
            let (relation, _, large) = self.relation_of(path)?;
            let exact = large.as_ref().and_then(|l| l.exact.clone()).filter(|x| *x != relation);
            return Ok((!relation.is_empty()).then_some(Lent { relation, exact, ours: None, _large: large }));
        }
        let Some(format) = Format::from_path(path) else { return Ok(None) };
        Ok(Some(match format {
            Format::Csv | Format::Tsv if self.is_large(format, std::fs::metadata(path)?.len()) => {
                let l = large_csv(conn, path, format)?;
                Lent { relation: l.source, exact: Some(l.exact), ours: None, _large: None }
            }
            Format::Csv | Format::Tsv => {
                // Freed with `lent` however loading ends.
                let lent = Lent { relation: self.fresh_table_name(), exact: None, ours: Some(self.connection()?), _large: None };
                Self::load_csv(conn, path, format, &lent.relation, stopped)?;
                lent
            }
            _ => Lent { relation: source_sql(path, format), exact: None, ours: None, _large: None },
        }))
    }

    /// Whether a file is open (in a tab, or for a query that is running).
    pub fn is_open(&self, path: &Path) -> bool {
        self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains_key(path)
    }

    /// Statistics of a file's columns for a glance (the margin of a script): those kept from
    /// before, else, as `work_out` says, worked out now and kept, the file let go again if it was
    /// not open, so a glance leaves nothing in memory.
    pub fn glance_stats(&self, path: &Path, work_out: Glance) -> Result<Option<Vec<ColumnStats>>> {
        if let crate::stats::Known::Ready(s) = self.stats_jobs.get(path) {
            return Ok(Some(s));
        }
        match work_out {
            Glance::Kept => return Ok(None),
            // A large file is read in full only when asked.
            Glance::Small => {
                let size = std::fs::metadata(path)?.len();
                let format = Format::from_path(path).or_else(|| crate::rows::loadable(path));
                if format.is_none_or(|f| self.is_large(f, size) || size >= self.large_bytes.load(Ordering::Relaxed)) {
                    return Ok(None);
                }
            }
            Glance::Any => {}
        }
        let was_open = self.is_open(path);
        self.open(path)?;
        let stats = self.stats(path);
        if let Ok(s) = &stats {
            self.stats_jobs.keep(path, s);
        }
        if !was_open {
            self.let_go(path);
        }
        stats.map(Some)
    }

    /// Open a file, or return the cached result if it has not changed on disk.
    pub fn open(&self, path: &Path) -> Result<DatasetInfo> {
        let meta = std::fs::metadata(path)?;
        let modified = meta.modified().ok();
        if let Some(o) = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path) {
            if o.modified == modified {
                if let Some(source) = &o.stats {
                    self.stats_jobs.queue(path, source.clone());
                }
                return Ok(o.info());
            }
        }

        let format = Format::from_path(path)
            .or_else(|| crate::rows::loadable(path))
            .ok_or_else(|| Error::Unsupported(path.display().to_string()))?;
        let path_str = path.to_string_lossy();
        let closes_before = self.close_count(path);
        // Closing the file while it is read stops the reading.
        let work = self.work(path, Task::Load)?;
        let conn = &work.conn;
        let stopped = || work.stopped.load(Ordering::Relaxed);

        if self.is_large(format, meta.len()) {
            if let Some((info, large)) = self.open_large(conn, path, format, meta.len())? {
                let relation = large.relation.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
                let stats = Some(if relation.is_empty() {
                    crate::stats::Source::Rows
                } else {
                    crate::stats::Source::Sql { relation, exact: large.exact.clone() }
                });
                let opened = Opened { relation: String::new(), info, modified, large: Some(Arc::new(large)), file: None, stats, head: None };
                return Ok(self.keep(conn, path, closes_before, opened));
            }
        }

        let mut note = None;
        let mut labels: Option<Vec<Option<String>>> = None;
        let mut sheet = None;
        // How background statistics read the file: through DuckDB where it
        // can, as the file was read here, or else through frds's readers.
        let mut stats = crate::stats::Source::Rows;
        let relation = match format {
            // Text formats are loaded once so that any row can be reached quickly.
            Format::Csv | Format::Tsv => {
                let table = self.fresh_table_name();
                let relation;
                (note, relation) = Self::load_csv(conn, path, format, &table, &stopped)?;
                stats = crate::stats::Source::Sql { relation, exact: None };
                table
            }
            Format::Json => {
                let table = self.fresh_table_name();
                let source = source_sql(path, format);
                conn.execute_batch(&format!("CREATE OR REPLACE TABLE {table} AS SELECT * FROM {source}"))?;
                table
            }
            Format::Parquet => source_sql(path, format),
            Format::Stata | Format::Spss | Format::Excel | Format::Feather | Format::Sas | Format::R => {
                let table = self.fresh_table_name();
                match crate::rows::load_until(conn, &table, path, &stopped) {
                    Ok(l) => {
                        note = l.note;
                        labels = l.labels;
                        sheet = l.sheet;
                    }
                    Err(e) => {
                        drop_relation(conn, &table);
                        return Err(e);
                    }
                }
                table
            }
            Format::Query => return Err(Error::Unsupported(path.display().to_string())),
        };

        let summary = describe(conn, &relation).and_then(|columns| {
            let n: i64 = conn.query_row(&format!("SELECT count(*) FROM {relation}"), [], |r| r.get(0))?;
            Ok((columns, n))
        });
        let (mut columns, row_count) = match summary {
            Ok(x) => x,
            Err(e) => {
                drop_relation(conn, &relation);
                return Err(e);
            }
        };
        if let Some(labels) = labels {
            for (c, l) in columns.iter_mut().zip(labels) {
                c.label = l;
            }
        } else if matches!(format, Format::Stata | Format::Spss | Format::Sas) {
            // Their headers are small; the labels are read from there.
            if let Ok(m) = crate::meta::read(path, conn) {
                for (c, v) in columns.iter_mut().zip(m.variables) {
                    c.label = v.label;
                }
            }
        }

        let info = DatasetInfo {
            path: path_str.into_owned(),
            format,
            row_count: row_count as u64,
            columns,
            file_size: meta.len(),
            note,
            large: false,
            counting: false,
            at_least: false,
            first_sorted: None,
            sheet,
        };
        if matches!(format, Format::Json | Format::Parquet) {
            stats = crate::stats::Source::Sql { relation: source_sql(path, format), exact: None };
        }
        Ok(self.keep(conn, path, closes_before, Opened { relation, info, modified, large: None, file: None, stats: Some(stats), head: None }))
    }

    /// Load a delimited file's rows into `table`, by the first way of reading it that works: a note on how it
    /// was read, and the relation that reads the file again the same way.
    fn load_csv(conn: &Connection, path: &Path, format: Format, table: &str, stopped: &dyn Fn() -> bool) -> Result<(Option<String>, String)> {
        let mut note = None;
        let delim = if format == Format::Tsv { '\t' } else { ',' };
        let mut last_err: Option<Error> = None;
        // Rows with fewer or more fields than the header, found by the fast way.
        let mut ragged = false;
        let mut read_with = "";
        for (options, attempt_note) in CSV_ATTEMPTS {
            // Stopped: no other way of reading it is tried.
            if stopped() {
                drop_relation(conn, table);
                return Err(Error::Other("Interrupted".into()));
            }
            let source = source_with(path, format, options);
            let loaded = conn
                .execute_batch(&format!("CREATE OR REPLACE TABLE {table} AS SELECT * FROM {source}"))
                .map_err(Error::from)
                .and_then(|()| {
                    if *options == FAST_CSV {
                        let rejected: i64 =
                            conn.query_row("SELECT count(*) FROM frds_rejects", [], |r| r.get(0))?;
                        if rejected > 0 {
                            ragged = conn.query_row(
                                "SELECT count(*) > 0 FROM frds_rejects WHERE error_type IN ('MISSING COLUMNS', 'TOO MANY COLUMNS')",
                                [],
                                |r| r.get(0),
                            )?;
                            return Err(Error::Other(t!("error.csv.rejected", rows = rejected)));
                        }
                    }
                    describe(conn, table)
                });
            match loaded {
                // When rows disagree on their number of fields, the
                // sniffer may give up on the delimiter and return each
                // line as one column. Try the next way instead.
                Ok(cols) if cols.len() == 1 && cols[0].name.contains(delim) => {
                    last_err = Some(Error::Other(t!("error.csv.noColumns")));
                }
                Ok(_) => {
                    note = attempt_note.or(ragged.then_some("csv.note.ragged")).map(|key| crate::i18n::t(key, &[]));
                    last_err = None;
                    // The fast way found nothing amiss, so its types hold
                    // for every row without keeping rejected rows.
                    let options = if *options == FAST_CSV { "sample_size=20480" } else { options };
                    read_with = options;
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        if let Some(e) = last_err {
            drop_relation(conn, table);
            return Err(e);
        }
        let mut relation = source_with(path, format, read_with);
        // Read as text throughout, the note says so: no column is turned into numbers.
        if !read_with.contains("all_varchar") {
            let found = text_numbers(conn, table, path, format, read_with).unwrap_or_default();
            let replace = found.iter().map(|f| format!("{} AS {}", f.sql, ident(&f.column))).collect::<Vec<_>>().join(", ");
            // Every column is rewritten in one pass over the table, rows in the same order, and
            // should it fail the table is left as it was loaded. A column changed at a time
            // would rewrite the table once for each.
            if !found.is_empty()
                && conn.execute_batch(&format!("CREATE OR REPLACE TABLE {table} AS SELECT * REPLACE ({replace}) FROM {table}")).is_ok()
            {
                // Statistics read the file again, on a connection of their own: the same columns become numbers there.
                relation = format!("(SELECT * REPLACE ({replace}) FROM {relation})");
                note = [note, text_numbers_note(&found)].into_iter().flatten().reduce(|a, b| format!("{a} {b}"));
            }
        }
        Ok((note, relation))
    }

    /// Remember an opened file, unless it was closed while it was opening,
    /// and work out its statistics in the background.
    fn keep(&self, conn: &Connection, path: &Path, closes_before: u64, o: Opened) -> DatasetInfo {
        let info = o.info();
        if let Some(source) = &o.stats {
            self.stats_jobs.queue(path, source.clone());
        }
        let previous = {
            let mut opened = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if self.close_count(path) != closes_before {
                drop(opened);
                forget(conn, o);
                return info;
            }
            let previous = opened.insert(path.to_path_buf(), o);
            if previous.is_some() {
                *self.replaced.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entry(path.to_path_buf()).or_insert(0) += 1;
            }
            previous
        };
        if let Some(prev) = previous {
            forget(conn, prev);
        }
        info
    }

    /// Open a file too large to load: describe it from its first rows and
    /// read pages from it as they are shown.
    /// `None` when the file cannot be read in pieces after all.
    fn open_large(&self, conn: &Connection, path: &Path, format: Format, size: u64) -> Result<Option<(DatasetInfo, Large)>> {
        let notify = self.on_counted.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        let key = path.to_path_buf();
        let on_counted: crate::window::OnCounted = Box::new(move |n| {
            if let Some(f) = notify {
                f(&key, n)
            }
        });
        if matches!(format, Format::Stata | Format::Spss | Format::Sas | Format::Feather) {
            let opened = match format {
                Format::Stata => crate::meta::stata::window(path).map(Some),
                Format::Sas => crate::meta::sas::window(path).map(Some),
                Format::Feather => crate::meta::feather::window(path).map(Some),
                _ => crate::meta::spss::window(path, on_counted),
            };
            let Some(crate::window::Paged { columns: cols, rows, window }) = opened? else { return Ok(None) };
            let labels: Vec<Option<String>> = match crate::meta::read(path, conn) {
                Ok(m) if format != Format::Feather => m.variables.into_iter().map(|v| v.label).collect(),
                _ => Vec::new(),
            };
            // Named as when the file is loaded, so SQL on the loaded rows finds them.
            let columns = crate::rows::named(&cols)
                .into_iter()
                .enumerate()
                .map(|(i, (name, ty))| Column { name, dtype: ty.sql().to_string(), label: labels.get(i).cloned().flatten() })
                .collect();
            let info = DatasetInfo {
                path: path.to_string_lossy().into_owned(),
                format,
                row_count: rows.unwrap_or(0),
                columns,
                file_size: size,
                note: None,
                large: true,
                counting: rows.is_none(),
                at_least: false,
                first_sorted: None,
                sheet: None,
            };
            return Ok(Some((info, Large::new(window, String::new(), None))));
        }
        let mut note = None;
        let (source, exact, columns, dialect) = match format {
            Format::Csv | Format::Tsv => {
                let l = large_csv(conn, path, format)?;
                note = l.note;
                (l.source, Some(l.exact), l.columns, l.dialect)
            }
            _ => {
                let source = source_sql(path, format);
                let cols = describe(conn, &source)?;
                (source, None, cols, None)
            }
        };
        let at_least = dialect.is_none();
        let (window, guess): (Box<dyn crate::window::Window>, u64) = match dialect {
            Some(d) => {
                let guess = crate::window::csv::CsvWindow::estimate(path, &d)?;
                (Box::new(crate::window::csv::CsvWindow::new(path, d, columns.len(), on_counted)?), guess)
            }
            // Compressed, or a delimiter of several characters: DuckDB pages it.
            None => {
                let names: Vec<String> = columns.iter().map(|c| c.name.clone()).collect();
                let w = crate::window::sql::SqlWindow::new(self.connection()?, &source, &names, on_counted)?;
                let guess = crate::window::Window::rows(&w, 0, FIRST_ROWS)?.len() as u64;
                (Box::new(w), guess)
            }
        };
        let info = DatasetInfo {
            path: path.to_string_lossy().into_owned(),
            format,
            row_count: guess,
            columns,
            file_size: size,
            note,
            large: true,
            counting: true,
            at_least,
            first_sorted: None,
            sheet: None,
        };
        Ok(Some((info, Large::new(window, source, exact))))
    }

    /// Load a large file's rows into a database file among DuckDB's
    /// temporary files, for work that needs every row of a format DuckDB
    /// cannot read itself. Only the first caller loads; others wait.
    fn load_large(&self, path: &Path, l: &Large) -> Result<String> {
        // Closing the file while it loads stops the loading.
        let work = self.work(path, Task::Load)?;
        load_large_into(&work.conn, self.connection()?, &self.spill, &self.fresh_table_name(), path, l, &|| work.stopped.load(Ordering::Relaxed))
    }

    /// Run a SQL query over files. File names in it resolve against `root`,
    /// so `SELECT * FROM 'raw/crsp_*.parquet'` works. The result can be paged
    /// with `rows` under the key in the returned `path`.
    #[cfg(test)]
    pub fn query(&self, root: &Path, folders: &[String], sql: &str) -> Result<DatasetInfo> {
        self.query_with(root, folders, sql, &|_| Ok(()))
    }

    /// `query`, calling `allow` first on every file the query would read, so
    /// a file that is only in the cloud is not downloaded without asking.
    pub fn query_with(&self, root: &Path, folders: &[String], sql: &str, allow: &dyn Fn(&Path) -> Result<()>) -> Result<DatasetInfo> {
        let sql = single_query(sql)?;
        let conn = self.connection()?;
        // Relative file names are looked up in each project folder in turn.
        let mut search: Vec<String> = vec![root.to_string_lossy().into_owned()];
        search.extend(folders.iter().filter(|f| Path::new(f) != root).cloned());
        let sources = query_sources(&conn, &sql)?;
        // Files of formats DuckDB cannot read (Stata, SAS, SPSS, Excel, R,
        // Feather) are loaded as the viewer loads them, then read from there.
        let mut loads: Vec<(String, PathBuf)> = Vec::new();
        for name in &sources {
            let files = source_files(&conn, name, &search)?;
            for f in &files {
                allow(f)?;
            }
            if files.iter().any(|f| Format::from_path(f).is_none() && crate::rows::loadable(f).is_some()) {
                if files.len() != 1 || name.contains(['*', '?', '[']) {
                    return Err(Error::Other(t!("error.query.globLoadable", name = name)));
                }
                loads.push((name.clone(), files[0].clone()));
            }
        }
        // Files loaded for this query alone are let go once it has run, so a
        // query leaves nothing in memory; one already open in a tab stays.
        let mut ours: Vec<PathBuf> = Vec::new();
        let result = self.query_loaded(&conn, &sql, &sources, &search, &loads, &mut ours);
        for f in &ours {
            self.let_go(f);
        }
        result
    }

    fn query_loaded(
        &self,
        conn: &Connection,
        sql: &str,
        sources: &[String],
        search: &[String],
        loads: &[(String, PathBuf)],
        ours: &mut Vec<PathBuf>,
    ) -> Result<DatasetInfo> {
        let mut map = std::collections::HashMap::new();
        for (name, file) in loads {
            // The name a tab opens it by, so a file open in one is found.
            let file = std::fs::canonicalize(file).map(crate::files::strip_verbatim).unwrap_or_else(|_| file.clone());
            if !self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains_key(&file) {
                ours.push(file.clone());
            }
            self.open(&file)?;
            map.insert(name.clone(), self.whole(&file, |relation, _| Ok(relation.to_string()))?);
        }
        // DuckDB takes the folders to look in as one list with commas between, so a folder with a comma in its
        // name (`Risk, Return`) cannot be on it: a file named from such a folder is given its whole path instead.
        let (plain, comma): (Vec<&String>, Vec<&String>) = search.iter().partition(|f| !f.contains(','));
        if !comma.is_empty() {
            for name in sources.iter().filter(|n| !Path::new(n).is_absolute() && !is_remote(n)) {
                if map.contains_key(name) {
                    continue;
                }
                let found = search.iter().find(|f| source_files(conn, name, std::slice::from_ref(*f)).is_ok_and(|files| !files.is_empty()));
                if let Some(f) = found.filter(|f| f.contains(',')) {
                    map.insert(name.clone(), Path::new(f).join(name).to_string_lossy().into_owned());
                }
            }
        }
        let swap = |sql: &str| if map.is_empty() { Ok(sql.to_string()) } else { replace_sources(conn, sql, &map) };
        conn.execute_batch(&format!("SET file_search_path = {}", literal(&plain.iter().map(|f| f.as_str()).collect::<Vec<_>>().join(","))))?;
        match self.store_result(conn, &swap(sql)?, Format::Query) {
            // A CSV column changed type after the rows DuckDB sampled: read
            // the CSV files again, guessing types from all their rows. The
            // rewritten query must read exactly the files already allowed;
            // it is rewritten as written, before other formats' files are
            // swapped for their tables, which quotes names DuckDB's way.
            Err(e) if is_csv_conversion_error(&e) => {
                let again = protect_csv_scans(sql);
                if query_sources(conn, &again).ok().as_deref() != Some(sources) {
                    return Err(e);
                }
                self.store_result(conn, &swap(&again)?, Format::Query)
            }
            other => other,
        }
    }

    /// The rows of an open file that match `filter` (a SQL condition), sorted
    /// by a column. The result can be paged under the key in `path`.
    #[cfg(test)]
    pub fn view(&self, path: &Path, filter: Option<&str>, sort: Option<(&str, bool)>) -> Result<DatasetInfo> {
        self.view_with(path, filter, sort, &|_| Ok(()))
    }

    /// `view`, calling `allow` first on every file it would read: the open
    /// file when it is read in place, and any the filter names.
    pub fn view_with(
        &self,
        path: &Path,
        filter: Option<&str>,
        sort: Option<(&str, bool)>,
        allow: &dyn Fn(&Path) -> Result<()>,
    ) -> Result<DatasetInfo> {
        // A new filter or sort replaces one still running.
        self.stop(path, Task::View);
        if let Some((col, desc)) = sort {
            let (relation, info, large) = self.relation_of(path)?;
            if let (true, Some(l)) = (relation.is_empty(), large) {
                return self.sorted_from_file(path, l, &info, filter, col, desc);
            }
        }
        self.whole(path, |relation, info| self.view_of(path, relation, info, filter, sort, allow))
    }

    fn view_of(
        &self,
        path: &Path,
        relation: &str,
        info: &DatasetInfo,
        filter: Option<&str>,
        sort: Option<(&str, bool)>,
        allow: &dyn Fn(&Path) -> Result<()>,
    ) -> Result<DatasetInfo> {
        let mut sql = format!("SELECT * FROM {relation}");
        if let Some(f) = filter.map(str::trim).filter(|f| !f.is_empty()) {
            sql.push_str(&format!(" WHERE ({f})"));
        }
        if let Some((col, desc)) = sort {
            sql.push_str(&format!(" ORDER BY {} {} NULLS LAST", ident(col), if desc { "DESC" } else { "ASC" }));
        }
        let work = self.work(path, Task::View)?;
        let conn = &work.conn;
        // A filter is about this file's rows: it may not read other files,
        // which it would look for in a folder of DuckDB's choosing.
        let own = query_sources(conn, &format!("SELECT * FROM {relation}"))?;
        let all = query_sources(conn, &sql).map_err(|e| match e {
            Error::ManyStatements => Error::Other(t!("error.filter.single")),
            e => e,
        })?;
        if all.iter().any(|n| !own.contains(n)) {
            return Err(Error::Other(t!("error.filter.otherFiles")));
        }
        // A Parquet file is read in place, so reading it again needs leave.
        for name in own.iter().filter(|n| Path::new(n).is_absolute()) {
            allow(Path::new(name))?;
        }
        work.check()?;
        if sort.is_some() {
            return self.sorted_view(&work, relation, info, filter, &sql);
        }
        // The rows of a large file may not fit in memory: they go to a file.
        let mut out = self.store_result_in(conn, &sql, info.format, info.large)?;
        // Stopped just as its query began, which DuckDB lets finish: the
        // result was not wanted.
        if work.check().is_err() {
            let _ = self.close(Path::new(&out.path));
            return Err(Error::Other("Interrupted".into()));
        }
        out.file_size = info.file_size;
        Ok(out)
    }

    /// A sorted view (`sql`, of `relation` as filtered by `filter`): its first rows, found in
    /// one pass, which take a moment where sorting every row of a large file takes many
    /// seconds; the rest are sorted in the background, and a page past the first rows
    /// waits for them. A new filter or sort, or closing the view, stops that sort.
    fn sorted_view(&self, work: &Work<'_>, relation: &str, info: &DatasetInfo, filter: Option<&str>, sql: &str) -> Result<DatasetInfo> {
        let conn = &work.conn;
        let head_rows = self.head_rows.load(Ordering::Relaxed);
        let mut out = self.store_result(conn, &format!("{sql} LIMIT {head_rows}"), info.format)?;
        let stopped = |out: &DatasetInfo| {
            let _ = self.close(Path::new(&out.path));
            Err(Error::Other("Interrupted".into()))
        };
        if work.check().is_err() {
            return stopped(&out);
        }
        out.file_size = info.file_size;
        if out.row_count < head_rows {
            return Ok(out);
        }
        // How many rows the view has: those of the file, unless a filter leaves fewer or
        // the file is still being counted.
        let filter = filter.map(str::trim).filter(|f| !f.is_empty());
        if filter.is_some() || info.counting {
            let where_ = filter.map(|f| format!(" WHERE ({f})")).unwrap_or_default();
            let n = conn.query_row(&format!("SELECT count(*) FROM {relation}{where_}"), [], |r| r.get::<_, i64>(0));
            match n {
                Ok(n) => out.row_count = n as u64,
                Err(_) if work.check().is_err() => return stopped(&out),
                Err(e) => {
                    let _ = self.close(Path::new(&out.path));
                    return Err(e.into());
                }
            }
        } else {
            out.row_count = info.row_count;
        }
        let (sql, table, on_disk, spill) = (sql.to_string(), self.fresh_table_name(), info.large, self.spill.clone());
        self.sort_rest(&work.path, &out, Box::new(move |all: &Connection, _: &dyn Fn() -> bool| materialise(all, &sql, &table, on_disk, &spill)))?;
        out.first_sorted = Some(head_rows);
        Ok(out)
    }

    /// Sort every row of a sorted view whose first rows are `out`, with `job`, on a thread
    /// of its own; from then on its pages are read from every row sorted. A new filter or
    /// sort on `source`, or closing the view, stops it.
    fn sort_rest(&self, source: &Path, out: &DatasetInfo, job: SortJob) -> Result<()> {
        let key = PathBuf::from(&out.path);
        let gone = || {
            let _ = self.close(&key);
            Err(Error::Other("Interrupted".into()))
        };
        let all = self.connection()?;
        let handle = all.interrupt_handle();
        let halt = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let head = {
            let mut opened = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(o) = opened.get_mut(&key) else { return gone() };
            let head = Arc::new(Head { rows: self.head_rows.load(Ordering::Relaxed), table: o.relation.clone(), done: Mutex::new(None), ready: std::sync::Condvar::new() });
            o.head = Some(head.clone());
            o.info.row_count = out.row_count;
            head
        };
        {
            let mut busy = self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for p in [source, &key] {
                busy.entry(p.to_path_buf()).or_default().push((Task::View, handle.clone(), halt.clone()));
            }
        }
        let (opened, busy, source) = (self.opened.clone(), self.busy.clone(), source.to_path_buf());
        let sorted = self.on_sorted.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        std::thread::spawn(move || {
            // A panic is an error like any other: those waiting for the rest of the rows are told, not left waiting.
            let r = if halt.load(Ordering::Relaxed) {
                Err(Error::Other("Interrupted".into()))
            } else {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(&all, &|| halt.load(Ordering::Relaxed)))).unwrap_or_else(|_| Err(Error::Other(t!("error.unreadable"))))
            };
            {
                let mut busy = busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                for p in [&source, &key] {
                    if let Some(v) = busy.get_mut(p) {
                        v.retain(|(_, h, _)| !Arc::ptr_eq(h, &handle));
                        if v.is_empty() {
                            busy.remove(p);
                        }
                    }
                }
            }
            let free = |relation: &str, file: Option<PathBuf>| {
                drop_relation(&all, relation);
                if let Some(f) = file {
                    let _ = crate::own::remove_file(f);
                }
            };
            match r {
                Ok((relation, file)) if !halt.load(Ordering::Relaxed) => {
                    let mut opened = opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    match opened.get_mut(&key) {
                        // The first rows' table is freed with the view: a page may be reading it.
                        Some(o) => {
                            o.relation = relation;
                            o.file = file;
                            drop(opened);
                            head.finish(Ok(()));
                            if let Some(f) = sorted {
                                f(&key);
                            }
                        }
                        None => {
                            drop(opened);
                            free(&relation, file);
                            head.finish(Err("Interrupted".into()));
                        }
                    }
                }
                Ok((relation, file)) => {
                    free(&relation, file);
                    head.finish(Err("Interrupted".into()));
                }
                Err(e) => head.finish(Err(e.to_string())),
            }
        });
        Ok(())
    }

    /// A sort of a large file of a format DuckDB cannot read (Stata, SAS, SPSS, Feather) that
    /// has not been loaded yet: its first rows are kept as the file is read through once,
    /// which takes a fraction of loading it; the file is then loaded and sorted in the background.
    fn sorted_from_file(&self, path: &Path, large: Arc<Large>, info: &DatasetInfo, filter: Option<&str>, column: &str, desc: bool) -> Result<DatasetInfo> {
        let work = self.work(path, Task::View)?;
        let head_rows = self.head_rows.load(Ordering::Relaxed);
        let filter = filter.map(str::trim).filter(|f| !f.is_empty());
        let where_ = filter.map(|f| format!(" WHERE ({f})")).unwrap_or_default();
        let order = &format!(" ORDER BY {} {} NULLS LAST", ident(column), if desc { "DESC" } else { "ASC" });
        let (first, matched) = match filter {
            // Each batch's first rows are picked as it is read, without passing through DuckDB.
            None => self.first_rows(&work, path, info, column, desc, head_rows)?,
            // A filter is SQL, which DuckDB works out a block at a time.
            Some(_) => self.first_rows_filtered(&work, path, info, &where_, order, head_rows)?,
        };
        let mut out = first;
        out.file_size = info.file_size;
        out.row_count = matched;
        if matched <= head_rows {
            return Ok(out);
        }
        let (spill, name, table, file) = (self.spill.clone(), self.fresh_table_name(), self.fresh_table_name(), path.to_path_buf());
        let (attach, sql_tail) = (self.connection()?, format!("{where_}{order}"));
        self.sort_rest(
            path,
            &out,
            Box::new(move |all: &Connection, stopped: &dyn Fn() -> bool| {
                let relation = load_large_into(all, attach, &spill, &name, &file, &large, stopped)?;
                materialise(all, &format!("SELECT * FROM {relation}{sql_tail}"), &table, true, &spill)
            }),
        )?;
        out.first_sorted = Some(head_rows);
        Ok(out)
    }

    /// The first rows of a large file sorted by `column`, read straight from it, and how many rows it has.
    fn first_rows(&self, work: &Work<'_>, path: &Path, info: &DatasetInfo, column: &str, desc: bool, n: u64) -> Result<(DatasetInfo, u64)> {
        let conn = &work.conn;
        let (columns, batch, total) = crate::rows::top_rows(path, column, desc, n as usize, &|| work.check().is_err())?;
        let table = self.fresh_table_name();
        let out = crate::rows::table_of(conn, &table, &columns, batch).and_then(|()| self.store_result(conn, &format!("SELECT * FROM {table}"), info.format));
        drop_relation(conn, &table);
        Ok((out?, total))
    }

    /// `first_rows` of the rows `where_` keeps, and how many it keeps.
    fn first_rows_filtered(&self, work: &Work<'_>, path: &Path, info: &DatasetInfo, where_: &str, order: &str, head_rows: u64) -> Result<(DatasetInfo, u64)> {
        let conn = &work.conn;
        let (stage, top) = (self.fresh_table_name(), self.fresh_table_name());
        let (mut kept, mut matched, mut made) = (0u64, 0u64, false);
        let read = crate::rows::load_in_blocks(conn, &stage, path, HEAD_CELLS, &mut || {
            work.check()?;
            if !made {
                // A filter is about this file's rows: it may not read other files.
                let own = query_sources(conn, &format!("SELECT * FROM {stage}"))?;
                let all = query_sources(conn, &format!("SELECT * FROM {stage}{where_}")).map_err(|e| match e {
                    Error::ManyStatements => Error::Other(t!("error.filter.single")),
                    e => e,
                })?;
                if all.iter().any(|n| !own.contains(n)) {
                    return Err(Error::Other(t!("error.filter.otherFiles")));
                }
                conn.execute_batch(&format!("CREATE TABLE {top} AS SELECT * FROM {stage} LIMIT 0"))?;
                made = true;
            }
            matched += conn.query_row(&format!("SELECT count(*) FROM {stage}{where_}"), [], |r| r.get::<_, i64>(0))? as u64;
            kept += conn.execute(&format!("INSERT INTO {top} SELECT * FROM {stage}{where_}{order} LIMIT {head_rows}"), [])? as u64;
            if kept > 4 * head_rows {
                conn.execute_batch(&format!("CREATE OR REPLACE TABLE {top} AS SELECT * FROM {top}{order} LIMIT {head_rows}"))?;
                kept = head_rows;
            }
            // Made again rather than emptied, which would keep the rows in memory.
            conn.execute_batch(&format!("CREATE OR REPLACE TABLE {stage} AS SELECT * FROM {top} LIMIT 0"))?;
            Ok(())
        });
        let _ = conn.execute_batch(&format!("DROP TABLE IF EXISTS {stage}"));
        let first = read.and_then(|_| {
            work.check()?;
            self.store_result(conn, &format!("SELECT * FROM {top}{order} LIMIT {head_rows}"), info.format)
        });
        let _ = conn.execute_batch(&format!("DROP TABLE IF EXISTS {top}"));
        let out = first.map_err(|e| if work.check().is_err() { Error::Other("Interrupted".into()) } else { e })?;
        Ok((out, matched))
    }

    /// Materialise a query as a table and register it like an opened file.
    fn store_result(&self, conn: &Connection, sql: &str, format: Format) -> Result<DatasetInfo> {
        self.store_result_in(conn, sql, format, false)
    }

    /// `store_result`, in a Parquet file among DuckDB's temporary files
    /// rather than in memory when `on_disk` is set.
    fn store_result_in(&self, conn: &Connection, sql: &str, format: Format, on_disk: bool) -> Result<DatasetInfo> {
        // DuckDB's prepare runs every statement but the last, so make sure
        // there is only one, a query, whoever called this.
        query_sources(conn, sql)?;
        let table = self.fresh_table_name();
        let (relation, file) = materialise(conn, sql, &table, on_disk, &self.spill)?;
        let summary = describe(conn, &relation).and_then(|columns| {
            let n: i64 = conn.query_row(&format!("SELECT count(*) FROM {relation}"), [], |r| r.get(0))?;
            Ok((columns, n))
        });
        let key = format!("result:{table}");
        let o = Opened { relation, info: DatasetInfo::default(), modified: None, large: None, file, stats: None, head: None };
        let (columns, row_count) = match summary {
            Ok(x) => x,
            Err(e) => {
                forget(conn, o);
                return Err(e);
            }
        };
        let info = DatasetInfo { path: key.clone(), format, row_count: row_count as u64, columns, ..DatasetInfo::default() };
        self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(PathBuf::from(&key), Opened { info: info.clone(), ..o });
        Ok(info)
    }

    /// What reads an open file's rows, a sorted view's once all of them are sorted.
    fn relation_of(&self, path: &Path) -> Result<(String, DatasetInfo, Option<Arc<Large>>)> {
        if let Some(h) = self.head_of(path) {
            h.wait()?;
        }
        let opened = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let o = opened.get(path).ok_or_else(|| Error::NotOpen(path.display().to_string()))?;
        let relation = match &o.large {
            Some(l) => l.relation.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
            None => o.relation.clone(),
        };
        Ok((relation, o.info(), o.large.clone()))
    }

    /// A sorted view's first rows, while the rest are being sorted or could not be.
    fn head_of(&self, path: &Path) -> Option<Arc<Head>> {
        let opened = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        opened.get(path).and_then(|o| o.head.clone()).filter(|h| !matches!(*h.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner), Some(Ok(()))))
    }

    /// Run `f` on every row of an open file. A large CSV file is read again
    /// with types guessed from all its rows if a value late in it does not
    /// fit the type guessed from its first rows, or a filter compares a
    /// column with a value of another type, as `code = 'B'` would when the
    /// first rows of `code` were all numbers.
    fn whole<T>(&self, path: &Path, f: impl Fn(&str, &DatasetInfo) -> Result<T>) -> Result<T> {
        let (mut relation, info, large) = self.relation_of(path)?;
        if let (true, Some(l)) = (relation.is_empty(), &large) {
            relation = self.load_large(path, l)?;
        }
        match f(&relation, &info) {
            Err(e) if is_csv_conversion_error(&e) || e.to_string().contains("Conversion Error") => match large.as_ref().and_then(|l| l.exact.as_ref().map(|x| (l, x))) {
                Some((l, exact)) if *exact != relation => {
                    *l.relation.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = exact.clone();
                    f(exact, &info)
                }
                _ => Err(e),
            },
            r => r,
        }
    }

    /// Run `f` on two files' rows at once, each opened as the viewer opens it
    /// (one already open in a tab is used as it is), then let go unless a tab
    /// has it. `f` is given each file's relation and what the file is. Once
    /// `stopped`, no more is opened; a file being opened is stopped by
    /// letting it go (`release`), under the name `named` gives it.
    pub(crate) fn with_two<T>(&self, a: &Path, b: &Path, stopped: &dyn Fn() -> bool, f: impl Fn([(&str, &DatasetInfo); 2]) -> Result<T>) -> Result<T> {
        let (a, b) = (named(a), named(b));
        let mut ours: Vec<PathBuf> = Vec::new();
        let result = (|| {
            for p in [&a, &b] {
                if stopped() {
                    return Err(Error::Other("Interrupted".into()));
                }
                if !self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains_key(p) && !ours.contains(p) {
                    ours.push(p.clone());
                }
                self.open(p)?;
            }
            self.whole(&a, |ra, ia| self.whole(&b, |rb, ib| f([(ra, ia), (rb, ib)])))
        })();
        for p in &ours {
            self.let_go(p);
        }
        result
    }

    fn close_count(&self, path: &Path) -> u64 {
        self.closes.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path).copied().unwrap_or(0)
    }

    /// How often what was read of a file has been let go, by closing it or by reading it again: who sees it change
    /// while using what `lend` gave may have lost the rows under it.
    pub(crate) fn let_go_count(&self, path: &Path) -> u64 {
        self.close_count(path) + self.replaced.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path).copied().unwrap_or(0)
    }

    /// Rows `offset..offset+limit`, with every value rendered as text.
    pub fn rows(&self, path: &Path, offset: u64, limit: u64) -> Result<Vec<Vec<Option<String>>>> {
        // A page among a sorted view's first rows need not wait for the rest.
        let (relation, info, large) = match self.head_of(path) {
            Some(h) if offset.saturating_add(limit) <= h.rows => {
                let info = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path).map(Opened::info).ok_or_else(|| Error::NotOpen(path.display().to_string()))?;
                (h.table.clone(), info, None)
            }
            _ => self.relation_of(path)?,
        };
        if let Some(l) = large {
            return l.window.rows(offset, limit);
        }
        let ncol = info.columns.len();
        if ncol == 0 {
            return Ok(Vec::new());
        }
        let select = info
            .columns
            .iter()
            .map(|c| format!("CAST({} AS VARCHAR)", ident(&c.name)))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!("SELECT {select} FROM {relation} LIMIT {limit} OFFSET {offset}");
        let conn = self.connection()?;
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::with_capacity(limit as usize);
        while let Some(row) = rows.next()? {
            let mut values = Vec::with_capacity(ncol);
            for i in 0..ncol {
                values.push(row.get::<_, Option<String>>(i)?);
            }
            out.push(values);
        }
        Ok(out)
    }

    /// Summary statistics for every column.
    /// The most common values of a column with their counts, missing values
    /// included, most common first.
    pub fn value_counts(&self, path: &Path, column: &str, limit: u64) -> Result<Vec<(Option<String>, u64)>> {
        let file = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path).is_some_and(|o| o.stats.is_some());
        if file {
            if let Some(c) = self.stats_jobs.counts(path, column) {
                return Ok(c);
            }
        }
        let counts = self.value_counts_of(path, column, limit)?;
        if file {
            self.stats_jobs.keep_counts(path, column, &counts);
        }
        Ok(counts)
    }

    /// A column's most common values, if they have been counted before.
    pub fn kept_value_counts(&self, path: &Path, column: &str) -> Option<Vec<(Option<String>, u64)>> {
        self.stats_jobs.counts(path, column)
    }

    fn value_counts_of(&self, path: &Path, column: &str, limit: u64) -> Result<Vec<(Option<String>, u64)>> {
        self.whole(path, |relation, _| {
            let work = self.work(path, Task::Counts)?;
            let conn = &work.conn;
            let c = ident(column);
            let mut stmt = conn.prepare(&format!(
                "SELECT CAST({c} AS VARCHAR), count(*) AS n FROM {relation} GROUP BY 1 ORDER BY n DESC, 1 LIMIT {limit}"
            ))?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, Option<String>>(0)?, r.get::<_, i64>(1)? as u64)))?;
            Ok(rows.collect::<std::result::Result<_, _>>()?)
        })
    }

    /// Statistics worked out now, at full speed, on the app's own DuckDB.
    pub fn stats(&self, path: &Path) -> Result<Vec<ColumnStats>> {
        self.whole(path, |relation, _| {
            let work = self.work(path, Task::Stats)?;
            let stats = crate::stats::summarize(&work.conn, relation);
            // Stopped while it ran (the file closed): not wanted, however far DuckDB got.
            work.check()?;
            stats
        })
    }

    /// The statistics of a file being looked at. Kept ones come at once. A
    /// file small enough to be loaded is summarized now, at full speed, on
    /// the rows already in memory (a fraction of a second for millions of
    /// rows), and kept. A large file's background job goes ahead of the
    /// others and runs at full speed; `None` until it is done (it says so
    /// through `Stats::on_ready`). Statistics of a query result are worked
    /// out now.
    pub fn background_stats(&self, path: &Path) -> Result<Option<Vec<ColumnStats>>> {
        let (file, large) = self
            .opened
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(path)
            .map(|o| (o.stats.is_some(), o.large.is_some()))
            .ok_or_else(|| Error::NotOpen(path.display().to_string()))?;
        if !file {
            return self.stats(path).map(Some);
        }
        match self.stats_jobs.get(path) {
            crate::stats::Known::Ready(s) => Ok(Some(s)),
            crate::stats::Known::Failed(e) => Err(Error::Other(e)),
            crate::stats::Known::Pending if !large => {
                let s = self.stats(path)?;
                self.stats_jobs.keep(path, &s);
                Ok(Some(s))
            }
            crate::stats::Known::Pending => {
                self.stats_jobs.hurry(path);
                Ok(None)
            }
        }
    }

    #[cfg(test)]
    pub fn busy_with(&self, path: &Path) -> Vec<Task> {
        self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path).map(|v| v.iter().map(|(t, _, _)| *t).collect()).unwrap_or_default()
    }

    /// Columns `names` of rows `offset..offset+limit` of an open file, as
    /// numbers or text (see `columns`), for plugins that compute with the
    /// data. At most 50 million values come at a time. A file DuckDB reads
    /// is read through it; a large Stata, SPSS, SAS or Feather file not
    /// loaded is read by frds's readers from the start.
    /// `direct`: only if the rows can be found without reading what comes
    /// before them; an error otherwise, rather than a long read.
    pub fn read_columns(&self, path: &Path, names: &[String], offset: u64, limit: u64, direct: bool) -> Result<crate::columns::Columns> {
        use crate::columns::{numeric, select, Collector, Columns, Values};
        use duckdb::arrow::array::{Array, AsArray};
        let (relation, info, large) = self.relation_of(path)?;
        let picked: Vec<Column> = names
            .iter()
            .map(|n| info.columns.iter().find(|c| &c.name == n).cloned().ok_or_else(|| Error::Other(format!("no column {n}"))))
            .collect::<Result<_>>()?;
        if picked.is_empty() {
            return Ok(Columns { rows: 0, columns: Vec::new() });
        }
        let limit = limit.min(50_000_000 / picked.len() as u64);
        if let (true, Some(l)) = (relation.is_empty(), large.as_ref()) {
            // From where the rows lie, when the file can find them directly.
            if offset > 0 {
                let mut c = Collector::new(names, 0, limit);
                let sent = match l.window.values(offset, limit, &mut c) {
                    Err(e) if !Collector::is_enough(&e) => return Err(e),
                    Err(_) => true,
                    Ok(sent) => sent,
                };
                if sent {
                    return Ok(c.into_columns());
                }
                if direct {
                    return Err(Error::Other(NOT_DIRECT.into()));
                }
            }
            let mut c = Collector::new(names, offset, limit);
            match crate::rows::read_rows(path, &mut c) {
                Err(e) if !Collector::is_enough(&e) => return Err(e),
                _ => {}
            }
            return Ok(c.into_columns());
        }
        self.whole(path, |relation, _| {
            let work = self.work(path, Task::Read)?;
            let list = picked.iter().map(|c| select(&c.name, &c.dtype)).collect::<Vec<_>>().join(", ");
            let mut stmt = work.conn.prepare(&format!("SELECT {list} FROM {relation} LIMIT {limit} OFFSET {offset}"))?;
            let mut out: Vec<Values> =
                picked.iter().map(|c| if numeric(&c.dtype) { Values::Numbers(Vec::new()) } else { Values::Texts(Vec::new()) }).collect();
            for batch in stmt.query_arrow([])? {
                for (i, o) in out.iter_mut().enumerate() {
                    let col = batch.column(i);
                    match o {
                        Values::Numbers(v) => {
                            let a = col.as_primitive::<duckdb::arrow::datatypes::Float64Type>();
                            v.extend((0..a.len()).map(|j| if a.is_null(j) { f64::NAN } else { a.value(j) }));
                        }
                        Values::Texts(t) => {
                            let a = duckdb::arrow::compute::cast(col, &duckdb::arrow::datatypes::DataType::Utf8)
                                .map_err(|e| Error::Other(e.to_string()))?;
                            let a = a.as_string::<i32>();
                            t.extend((0..a.len()).map(|j| (!a.is_null(j)).then(|| a.value(j).to_string())));
                        }
                        // Not asked for here: text is read as text.
                        Values::Coded(..) => {}
                    }
                }
            }
            let rows = out.first().map_or(0, Values::len);
            Ok(Columns { rows, columns: names.iter().cloned().zip(out).collect() })
        })
    }

    /// Columns of an open file read through once, a chunk of `chunk` rows at
    /// a time, for a plugin checking the whole file. The reading runs on a
    /// thread of its own and waits while a chunk is not yet taken, so no
    /// more than two chunks are in memory however large the file. Dropping
    /// the scan stops it, as closing the file does.
    pub fn scan_columns(
        self: &Arc<Self>,
        path: &Path,
        names: &[String],
        chunk: u64,
        coded: bool,
    ) -> Result<Scan> {
        use crate::columns::{numeric, select, Chunks, Columns, Values};
        use duckdb::arrow::array::{Array, AsArray};
        let (relation, info, large) = self.relation_of(path)?;
        let picked: Vec<Column> = names
            .iter()
            .map(|n| {
                info.columns
                    .iter()
                    .find(|c| &c.name == n)
                    .cloned()
                    .ok_or_else(|| Error::Other(format!("no column {n}")))
            })
            .collect::<Result<_>>()?;
        // Rendezvous: the reader hands a chunk on only when it is asked for.
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Option<Columns>>>(0);
        let chunk = chunk.clamp(1, 50_000_000 / picked.len().max(1) as u64) as usize;
        let engine = self.clone();
        let path = path.to_path_buf();
        let names = names.to_vec();
        std::thread::spawn(move || {
            if picked.is_empty() {
                return;
            }
            if relation.is_empty() && large.is_some() {
                // Formats read in blocks of whole pages decode on all processors, in file order.
                match crate::profile::blocks_of(&path) {
                    Ok(Some(b)) => return crate::profile::scan_blocks(b, &names, &tx, coded, crate::disk::kind(&path)),
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                    Ok(None) => {}
                }
                // frds's own readers, row by row from the start.
                let mut sink = Chunks::new(&names, chunk, tx.clone(), coded);
                match crate::rows::read_rows(&path, &mut sink) {
                    Err(e) if !Chunks::is_stopped(&e) => {
                        let _ = tx.send(Err(e));
                    }
                    Err(_) => {}
                    Ok(()) => sink.finish(),
                }
                return;
            }
            // Fetching panics on a failure once rows are coming: caught, it is an error like any other.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                engine.whole(&path, |relation, _| {
                    let work = engine.work(&path, Task::Read)?;
                    let list = picked
                        .iter()
                        .map(|c| select(&c.name, &c.dtype))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let mut stmt = work
                        .conn
                        .prepare(&format!("SELECT {list} FROM {relation}"))?;
                    let empty = || -> Vec<Values> {
                        picked
                            .iter()
                            .map(|c| {
                                if numeric(&c.dtype) {
                                    Values::Numbers(Vec::new())
                                } else if coded {
                                    Values::Coded(Vec::new(), Vec::new())
                                } else {
                                    Values::Texts(Vec::new())
                                }
                            })
                            .collect()
                    };
                    let mut out = empty();
                    // Each chunk's codes for its text, when coded.
                    let mut index: Vec<std::collections::HashMap<String, u32>> = vec![Default::default(); picked.len()];
                    let mut rows = 0usize;
                    // Fetched as it is taken, not gathered whole first.
                    for batch in stmt.stream_arrow([])? {
                        let batch = batch?;
                        for (i, o) in out.iter_mut().enumerate() {
                            let col = batch.column(i);
                            match o {
                                Values::Numbers(v) => {
                                    let a =
                                        col.as_primitive::<duckdb::arrow::datatypes::Float64Type>();
                                    v.extend((0..a.len()).map(|j| {
                                        if a.is_null(j) {
                                            f64::NAN
                                        } else {
                                            a.value(j)
                                        }
                                    }));
                                }
                                Values::Texts(t) => {
                                    let a = duckdb::arrow::compute::cast(
                                        col,
                                        &duckdb::arrow::datatypes::DataType::Utf8,
                                    )
                                    .map_err(|e| Error::Other(e.to_string()))?;
                                    let a = a.as_string::<i32>();
                                    t.extend(
                                        (0..a.len()).map(|j| {
                                            (!a.is_null(j)).then(|| a.value(j).to_string())
                                        }),
                                    );
                                }
                                Values::Coded(codes, labels) => {
                                    let a = duckdb::arrow::compute::cast(col, &duckdb::arrow::datatypes::DataType::Utf8).map_err(|e| Error::Other(e.to_string()))?;
                                    let a = a.as_string::<i32>();
                                    let index = &mut index[i];
                                    for j in 0..a.len() {
                                        if a.is_null(j) {
                                            codes.push(u32::MAX);
                                            continue;
                                        }
                                        let s = a.value(j);
                                        codes.push(match index.get(s) {
                                            Some(&c) => c,
                                            None => {
                                                let c = labels.len() as u32;
                                                index.insert(s.to_string(), c);
                                                labels.push(s.to_string());
                                                c
                                            }
                                        });
                                    }
                                }
                            }
                        }
                        rows += batch.num_rows();
                        if rows >= chunk {
                            let full = Columns {
                                rows,
                                columns: names
                                    .iter()
                                    .cloned()
                                    .zip(std::mem::replace(&mut out, empty()))
                                    .collect(),
                            };
                            rows = 0;
                            for i in index.iter_mut() {
                                i.clear();
                            }
                            if tx.send(Ok(Some(full))).is_err() {
                                // Nobody wants more.
                                return Ok(());
                            }
                        }
                    }
                    if rows > 0
                        && tx
                            .send(Ok(Some(Columns {
                                rows,
                                columns: names.iter().cloned().zip(out).collect(),
                            })))
                            .is_err()
                    {
                        return Ok(());
                    }
                    let _ = tx.send(Ok(None));
                    Ok(())
                })
            }))
            .unwrap_or_else(|_| Err(Error::Other(t!("error.scanStopped"))));
            if let Err(e) = result {
                let _ = tx.send(Err(e));
            }
        });
        Ok(Scan {
            rx,
            ended: Default::default(),
        })
    }

    /// Stop work of one kind running on an open file.
    pub fn stop(&self, path: &Path, task: Task) {
        if let Some(running) = self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path) {
            for (_, h, stopped) in running.iter().filter(|(t, _, _)| *t == task) {
                stopped.store(true, Ordering::Relaxed);
                h.interrupt();
            }
        }
    }

    /// How much memory DuckDB may use, from the setting for memory.
    pub fn set_memory(&self, bytes: u64) -> Result<()> {
        let mb = (bytes >> 20).max(1024);
        self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute_batch(&format!("SET memory_limit = '{mb}MB';"))?;
        Ok(())
    }

    /// Forget every file opened, as when a project is closed.
    pub fn close_all(&self) {
        let paths: Vec<PathBuf> = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).keys().cloned().collect();
        for p in paths {
            let _ = self.close(&p);
        }
    }

    /// Close what the window has open: its tabs' files, and the results of its queries, filters
    /// and sorts. For a page about to load again, whose tabs will not get to close them: nothing
    /// else would, and they would be held until frds quit.
    pub fn close_window(&self) {
        let mut paths: Vec<PathBuf> = self.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().cloned().collect();
        paths.extend(self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).keys().filter(|p| p.to_str().is_some_and(|s| s.starts_with("result:"))).cloned());
        for p in paths {
            let _ = self.close(&p);
        }
    }

    /// Open a file for a tab: it stays open until the tab closes it, whatever else opens
    /// and lets go of it meanwhile. It is held before it opens, so what lets go of it while it
    /// opens leaves it; a file that cannot be opened is not held.
    pub fn open_held(&self, path: &Path) -> Result<DatasetInfo> {
        let fresh = self.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(path.to_path_buf());
        let info = self.open(path);
        if info.is_err() && fresh {
            self.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(path);
        }
        info
    }

    /// Let go of a file opened for a moment, stopping its opening, unless a tab has it open.
    pub(crate) fn release(&self, path: &Path) {
        self.let_go(path);
    }

    /// Close a file opened for a moment, unless a tab has it open. Whether a tab holds it and
    /// taking it out of the open files go together; its memory is freed after.
    fn let_go(&self, path: &Path) {
        let removed = {
            let held = self.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if held.contains(path) {
                return;
            }
            self.detach(path)
        };
        self.free(removed);
    }

    /// Forget a file and free any memory it used.
    pub fn close(&self, path: &Path) -> Result<()> {
        self.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(path);
        let removed = self.detach(path);
        self.free(removed);
        Ok(())
    }

    /// Let go of what was read of a file so that its next opening reads it again, as when
    /// another sheet of a workbook is chosen. A tab that has it open still holds it.
    pub fn read_again(&self, path: &Path) {
        let removed = self.detach(path);
        self.free(removed);
    }

    /// Stop what reads a file and take it out of the open files.
    fn detach(&self, path: &Path) -> Option<Opened> {
        self.stats_jobs.cancel(path);
        if let Some(running) = self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(path) {
            for (_, h, stopped) in running {
                stopped.store(true, Ordering::Relaxed);
                h.interrupt();
            }
        }
        let mut opened = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *self.closes.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entry(path.to_path_buf()).or_insert(0) += 1;
        opened.remove(path)
    }

    /// Free what a file taken out of the open files held.
    fn free(&self, removed: Option<Opened>) {
        if let (Some(o), Ok(conn)) = (removed, self.connection()) {
            forget(&conn, o);
        }
    }
}

/// A file DuckDB could not read, said plainly: its first line, without the query it was read with, the kind
/// of error or where the file is (the tab shows it). Other errors are as they were.
pub fn plain_read_error(e: Error, path: &Path) -> Error {
    let Error::DuckDb(d) = &e else { return e };
    let format = match Format::from_path(path) {
        Some(Format::Parquet) => "Parquet",
        Some(Format::Json) => "JSON",
        Some(Format::Csv | Format::Tsv) => "CSV",
        _ => return e,
    };
    let text = d.to_string();
    let mut line = text.lines().next().unwrap_or_default().to_string();
    if let Some(at) = line.find(" Error: ") {
        line = line[at + " Error: ".len()..].to_string();
    }
    let full = path.to_string_lossy();
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    for p in [full.to_string(), full.replace('\\', "/"), full.replace('/', "\\")] {
        line = line.replace(&p, &name);
    }
    let mut chars = line.chars();
    let line = chars.next().map(|c| c.to_lowercase().chain(chars).collect::<String>()).unwrap_or_default();
    Error::Other(t!("error.unreadableFormat", format = format, error = line.trim_end_matches('.')))
}

pub(crate) fn describe(conn: &Connection, relation: &str) -> Result<Vec<Column>> {
    let mut stmt = conn.prepare(&format!("DESCRIBE SELECT * FROM {relation}"))?;
    let cols = stmt
        .query_map([], |r| Ok(Column { name: r.get(0)?, dtype: r.get(1)?, label: None }))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(cols)
}

pub(crate) fn drop_relation(conn: &Connection, relation: &str) {
    if relation.starts_with("ds_") {
        let _ = conn.execute_batch(&format!("DROP TABLE IF EXISTS {relation}"));
    }
}

/// A number as DuckDB reads one with a decimal point, exponent included, or with a decimal comma
/// as European files write them. A leading zero before other digits makes it no number: such
/// values are identifiers ("00123"), whose zeros a number would lose.
const NUMBER: &str = "[+-]?(0|[1-9][0-9]*)(([.][0-9]*)?([eE][+-]?[0-9]+)?|,[0-9]+)|[+-]?[.][0-9]+([eE][+-]?[0-9]+)?";

/// What a text value is, as a bit, so that one `bit_or` over a column says every kind it holds.
const DOT_CODE: i64 = 1;
const NA_CODE: i64 = 2;
const COMMA: i64 = 4;
const DECIMAL: i64 = 8;
const WHOLE: i64 = 16;
/// A whole number of more than 18 digits, which may not fit a BIGINT.
const LONG: i64 = 32;
const OTHER: i64 = 64;
/// A comma followed by exactly three digits, as in "12,500": a decimal comma, or a thousands
/// separator in a file of whole numbers. Alone in a column it is not clear which.
const COMMA3: i64 = 128;

fn kind_of(v: &str) -> String {
    format!(
        "CASE WHEN {v} IS NULL THEN 0 WHEN {v} = '.' THEN {DOT_CODE} WHEN {v} = 'NA' THEN {NA_CODE} \
         WHEN NOT regexp_full_match({v}, '{NUMBER}') THEN {OTHER} WHEN contains({v}, ',') THEN CASE WHEN length({v}) - strpos({v}, ',') = 3 THEN {COMMA3} ELSE {COMMA} END \
         WHEN contains({v}, '.') OR contains({v}, 'e') OR contains({v}, 'E') THEN {DECIMAL} \
         WHEN length({v}) > 18 THEN {LONG} ELSE {WHOLE} END"
    )
}

/// A column of a delimited file that DuckDB read as text but that holds numbers, and how to read it.
pub(crate) struct TextNumbers {
    pub column: String,
    /// The column read as a number, in SQL over the text column of the same name.
    pub sql: String,
    pub comma: bool,
    pub dot_code: bool,
    pub na_code: bool,
}

/// The text columns of a loaded delimited file that are numbers written with a decimal comma
/// ("3,50" in a file separated by `;`), or numbers with `.` (SAS, Stata) or `NA` (R) for missing
/// values. Any other text in a column keeps it text, and so does a value with a leading zero, as
/// identifiers such as "00123" have.
///
/// The loaded table is read, not the file: first its first rows, where a column of words is told
/// apart at once, then, for the columns still in question, every row in one query that looks at
/// each value once.
pub(crate) fn text_numbers(conn: &Connection, table: &str, path: &Path, format: Format, options: &str) -> Result<Vec<TextNumbers>> {
    let text: Vec<String> = describe(conn, table)?.into_iter().filter(|c| c.dtype == "VARCHAR").map(|c| c.name).collect();
    if text.is_empty() {
        return Ok(Vec::new());
    }
    // A column of words is told from its first rows, with one test of each value.
    let sample = text
        .iter()
        .map(|c| {
            let v = ident(c);
            format!("bool_or({v} <> '.' AND {v} <> 'NA' AND NOT regexp_full_match({v}, '{NUMBER}'))")
        })
        .collect::<Vec<_>>()
        .join(", ");
    let words: Vec<Option<bool>> =
        conn.query_row(&format!("SELECT {sample} FROM {table} WHERE rowid < 2048"), [], |r| (0..text.len()).map(|i| r.get(i)).collect())?;
    let candidates: Vec<&String> = text.iter().zip(words).filter(|(_, w)| *w != Some(true)).map(|(c, _)| c).collect();
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let select = candidates.iter().map(|c| format!("bit_or({})", kind_of(&ident(c)))).collect::<Vec<_>>().join(", ");
    let kinds: Vec<Option<i64>> =
        conn.query_row(&format!("SELECT {select} FROM {table}"), [], |r| (0..candidates.len()).map(|i| r.get(i)).collect())?;
    let mut found = Vec::new();
    for (c, kind) in candidates.into_iter().zip(kinds) {
        let kind = kind.unwrap_or_default();
        let has = |bit: i64| kind & bit != 0;
        if has(OTHER) || !has(COMMA | COMMA3 | DECIMAL | WHOLE | LONG) {
            continue;
        }
        let missing = format!("NULLIF(NULLIF({}, '.'), 'NA')", ident(c));
        let sql = if has(COMMA | COMMA3) {
            // Decimal commas and decimal points in one column: which is meant is not clear. Nor is
            // it when every comma has three digits after it, as thousands separators do: read as
            // decimals, "12,500" would become 12.5. A column of decimal commas has some values with
            // other than three decimals.
            if has(DECIMAL) || !has(COMMA) {
                continue;
            }
            format!("CAST(replace({missing}, ',', '.') AS DOUBLE)")
        } else if has(DOT_CODE | NA_CODE) {
            let ty = if has(DECIMAL | LONG) { "DOUBLE" } else { "BIGINT" };
            format!("CAST({missing} AS {ty})")
        } else {
            // Numbers DuckDB still read as text: something else made it, so they stay text.
            continue;
        };
        found.push(TextNumbers { column: c.to_string(), sql, comma: has(COMMA | COMMA3), dot_code: has(DOT_CODE), na_code: has(NA_CODE) });
    }
    // A decimal comma is one only in a file whose fields are not separated by commas, where
    // "3,50" would have to be quoted text.
    if found.iter().any(|f| f.comma) {
        let separated = match format {
            Format::Tsv => Some("\t".to_string()),
            _ => {
                let latin1 = if options.contains("latin-1") { ", encoding='latin-1'" } else { "" };
                conn.query_row(&format!("SELECT Delimiter FROM sniff_csv({}, sample_size=2048{latin1})", file_literal(path)), [], |r| {
                    r.get::<_, String>(0)
                })
                .ok()
            }
        };
        if separated.as_deref().is_none_or(|d| d == ",") {
            found.retain(|f| !f.comma);
        }
    }
    Ok(found)
}

/// The note for columns read as numbers, in a sentence or two.
fn text_numbers_note(found: &[TextNumbers]) -> Option<String> {
    let names = |f: &dyn Fn(&TextNumbers) -> bool| {
        let named: Vec<&str> = found.iter().filter(|x| f(x)).map(|x| x.column.as_str()).collect();
        let mut s = named.iter().take(5).copied().collect::<Vec<_>>().join(", ");
        if named.len() > 5 {
            s.push_str(", …");
        }
        s
    };
    let mut notes = Vec::new();
    let comma = names(&|x| x.comma);
    if !comma.is_empty() {
        notes.push(t!("csv.note.decimalComma", columns = comma));
    }
    // Each column is named with the codes it has, so a sentence for each set of codes.
    for (dot, na) in [(true, false), (false, true), (true, true)] {
        let missing = names(&|x| (x.dot_code, x.na_code) == (dot, na));
        if !missing.is_empty() {
            let codes = match (dot, na) {
                (true, true) => t!("csv.note.bothCodes"),
                (true, false) => "\".\"".to_string(),
                _ => "\"NA\"".to_string(),
            };
            notes.push(t!("csv.note.missingCodes", codes = codes, columns = missing));
        }
    }
    (!notes.is_empty()).then(|| notes.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn engine() -> Engine {
        Engine::new(&std::env::temp_dir().join("frds-test-spill")).unwrap()
    }

    #[test]
    fn spills_outside_the_working_directory() {
        let e = engine();
        let conn = e.connection().unwrap();
        let dir: String = conn.query_row("SELECT current_setting('temp_directory')", [], |r| r.get(0)).unwrap();
        assert!(dir.contains("frds-test-spill"), "{dir}");
    }

    #[test]
    fn close_during_open_frees_the_table() {
        let dir = tempfile::tempdir().unwrap();
        let e = std::sync::Arc::new(engine());
        let path = write_fixture(dir.path(), "race.csv", 300_000);
        let opener = {
            let (e, path) = (e.clone(), path.clone());
            // Closed while loading, the load is stopped and the open ends with an error; closed
            // after, it has finished. Either way nothing it loaded may be left behind.
            std::thread::spawn(move || {
                let _ = e.open(&path);
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(5));
        e.close(&path).unwrap();
        opener.join().unwrap();
        let conn = e.connection().unwrap();
        let tables: i64 = conn.query_row("SELECT count(*) FROM duckdb_tables()", [], |r| r.get(0)).unwrap();
        let open = e.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).len() as i64;
        assert_eq!(tables, open, "every loaded table belongs to an open file");
    }

    fn write_fixture(dir: &Path, name: &str, n: u64) -> PathBuf {
        let path = dir.join(name);
        let format = match Format::from_path(&path).unwrap() {
            Format::Parquet => "FORMAT parquet",
            Format::Tsv => "FORMAT csv, DELIMITER '\\t', HEADER",
            Format::Json => "FORMAT json",
            Format::Csv => "FORMAT csv, HEADER",
            Format::Query | Format::Stata | Format::Spss | Format::Excel | Format::Feather | Format::Sas | Format::R => unreachable!(),
        };
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(&format!(
            "COPY (SELECT i AS permno, i % 100 AS gvkey, i * 0.5 AS ret, \
                   CASE WHEN i % 10 = 0 THEN NULL ELSE 'firm ' || i END AS name, \
                   DATE '2000-01-01' + CAST(i % 5000 AS INTEGER) AS date \
             FROM range({n}) t(i)) TO {} ({format})",
            literal(&path.to_string_lossy())
        ))
        .unwrap();
        path
    }

    #[test]
    fn reads_large_files_where_they_are() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        e.set_large_bytes(1);
        let (tx, rx) = std::sync::mpsc::channel();
        e.on_counted(Arc::new(move |p: &Path, n| tx.send((p.to_path_buf(), n)).unwrap()));
        for name in ["big.csv", "big.tsv", "big.json"] {
            let path = write_fixture(dir.path(), name, 50_000);
            let info = e.open(&path).unwrap();
            assert!(info.large, "{name}");
            assert_eq!(info.columns.len(), 5, "{name}");
            let rows = e.rows(&path, 40_000, 2).unwrap();
            assert_eq!(rows[0][0].as_deref(), Some("40000"), "{name}");
            assert_eq!(rows[1][3].as_deref(), Some("firm 40001"), "{name}");
            assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(20)).unwrap(), (path.clone(), 50_000), "{name}");
            let info = e.open(&path).unwrap();
            assert_eq!((info.row_count, info.counting), (50_000, false), "{name}");

            // Whole-file work reads the file; its results go to disk.
            let stats = e.stats(&path).unwrap();
            assert_eq!(stats.iter().find(|s| s.name == "permno").unwrap().max.as_deref(), Some("49999"), "{name}");
            let counts = e.value_counts(&path, "gvkey", 3).unwrap();
            assert_eq!(counts[0].1, 500, "{name}");
            let v = e.view(&path, Some("permno >= 49990"), Some(("permno", true))).unwrap();
            assert_eq!(v.row_count, 10, "{name}");
            assert_eq!(e.rows(Path::new(&v.path), 0, 1).unwrap()[0][0].as_deref(), Some("49999"), "{name}");
            e.close(Path::new(&v.path)).unwrap();
            let v = e.view(&path, Some("permno >= 20000"), Some(("permno", true))).unwrap();
            assert_eq!(v.row_count, 30_000, "{name}");
            assert_eq!(e.rows(Path::new(&v.path), 29_999, 1).unwrap()[0][0].as_deref(), Some("20000"), "{name}");
            let file = e.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner)[Path::new(&v.path)].file.clone().unwrap();
            assert!(file.exists());
            e.close(Path::new(&v.path)).unwrap();
            assert!(!file.exists(), "{name}: the result's file is removed with it");
            e.close(&path).unwrap();
        }
    }

    #[test]
    fn reads_large_binary_files_where_they_are() {
        let e = engine();
        let small = engine();
        e.set_large_bytes(1);
        for name in ["funda_v118.dta", "funda.sav", "funda.sas7bdat", "funda.xpt", "prices.feather"] {
            let path = crate::meta::tests::fixture(name);
            let info = e.open(&path).unwrap();
            let loaded = small.open(&path).unwrap();
            assert!(info.large && !info.counting, "{name}");
            // The same columns, labels and rows as when the file is loaded.
            let cols = |i: &DatasetInfo| i.columns.iter().map(|c| (c.name.clone(), c.dtype.clone(), c.label.clone())).collect::<Vec<_>>();
            assert_eq!(cols(&info), cols(&loaded), "{name}");
            assert_eq!(info.row_count, loaded.row_count, "{name}");
            assert_eq!(e.rows(&path, 0, 100).unwrap(), small.rows(&path, 0, 100).unwrap(), "{name}");
            assert_eq!(e.relation_of(&path).unwrap().0, "", "{name}: nothing loaded to page");

            // Work on every row loads them once, into a file that goes with them.
            let stats = e.stats(&path).unwrap();
            assert_eq!(stats.len(), info.columns.len(), "{name}");
            let first = &info.columns[0].name;
            let v = e.view(&path, None, Some((first, true))).unwrap();
            assert_eq!(v.row_count, info.row_count, "{name}");
            let file = e.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner)[&path].large.as_ref().unwrap().attached.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().unwrap().2.clone();
            assert!(file.exists(), "{name}");
            e.close(Path::new(&v.path)).unwrap();
            e.close(&path).unwrap();
            assert!(!file.exists(), "{name}: the loaded rows are removed on close");
        }
    }

    /// A first sort of a large file DuckDB cannot read keeps its first rows as the file is
    /// read through, then loads and sorts the rest: the same rows, in the same order, as
    /// sorting the file loaded, filtered or not.
    #[test]
    fn sorts_large_binary_files_before_loading_them() {
        let small = engine();
        for name in ["funda_v118.dta", "funda.sav", "funda.sas7bdat", "prices.feather"] {
            let path = crate::meta::tests::fixture(name);
            let loaded = small.open(&path).unwrap();
            let col = loaded.columns.iter().find(|c| c.dtype == "BIGINT" || c.dtype == "DOUBLE").unwrap_or(&loaded.columns[0]).name.clone();
            let all = |e: &Engine, v: &DatasetInfo| e.rows(Path::new(&v.path), 0, v.row_count).unwrap();
            let filter = format!("{} IS NOT NULL", ident(&col));
            for (f, desc) in [(None, true), (Some(filter.as_str()), false)] {
                let want = small.view(&path, f, Some((&col, desc))).unwrap();
                let e = engine();
                e.set_large_bytes(1);
                e.set_head_rows(3);
                e.open(&path).unwrap();
                let (sorted_tx, sorted_rx) = std::sync::mpsc::channel();
                e.on_sorted(Arc::new(move |p: &Path| sorted_tx.send(p.to_path_buf()).unwrap()));
                let v = e.view(&path, f, Some((&col, desc))).unwrap();
                assert_eq!(v.row_count, want.row_count, "{name} {f:?}");
                // The first rows come before anything is loaded; the rest, once it is.
                let got = all(&e, &v);
                let key = |row: &Vec<Option<String>>| row[loaded.columns.iter().position(|c| c.name == col).unwrap()].clone();
                assert_eq!(got.iter().map(key).collect::<Vec<_>>(), all(&small, &want).iter().map(key).collect::<Vec<_>>(), "{name} {f:?}");
                if want.row_count > 3 {
                    assert_eq!(sorted_rx.recv_timeout(std::time::Duration::from_secs(20)).unwrap(), PathBuf::from(&v.path), "{name}");
                    assert_ne!(e.relation_of(&path).unwrap().0, "", "{name}: loaded for the rest");
                }
                e.close(&path).unwrap();
            }
        }
    }

    /// A file with names that differ only in case, or are empty, has the
    /// same column names read where it is as loaded, and sorting, filtering,
    /// reading a column and summarizing it all find the column by them.
    #[test]
    fn large_and_loaded_files_name_columns_alike() {
        use crate::columns::Values;
        use crate::meta::spss::tests::{write_sav, Cell, TestVar};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("case.sav");
        let rows: Vec<Vec<Cell>> = (0..5).map(|k| vec![Cell::N(k as f64), Cell::N(10.0 - k as f64), Cell::N(k as f64 * 2.0)]).collect();
        write_sav(&path, b"", &[TestVar::number("id"), TestVar::number("ID"), TestVar::number("")], &rows, None);
        let names = |i: &DatasetInfo| i.columns.iter().map(|c| c.name.clone()).collect::<Vec<_>>();
        let small = engine();
        let loaded = small.open(&path).unwrap();
        assert_eq!(names(&loaded), ["id", "ID_2", "column3"]);
        let e = engine();
        e.set_large_bytes(1);
        let info = e.open(&path).unwrap();
        assert!(info.large);
        assert_eq!(names(&info), names(&loaded));

        let c = e.read_columns(&path, &["ID_2".to_string()], 0, 10, false).unwrap();
        assert!(matches!(&c.columns[0].1, Values::Numbers(v) if v == &[10.0, 9.0, 8.0, 7.0, 6.0]));
        let stats = crate::profile::profile(&path, 2, &|| false).unwrap();
        assert_eq!(stats.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["id", "ID_2", "column3"]);
        assert_eq!(stats[1].min.as_deref(), Some("6.0"));

        // Sorted by ID_2 smallest first, the rows come with id largest first,
        // read straight from the file and with a filter.
        for filter in [None, Some("ID_2 > 6")] {
            let v = e.view(&path, filter, Some(("ID_2", false))).unwrap();
            let got = e.rows(Path::new(&v.path), 0, 10).unwrap();
            let ids: Vec<_> = got.iter().map(|r| r[0].clone().unwrap()).collect();
            let want: &[&str] = if filter.is_none() { &["4.0", "3.0", "2.0", "1.0", "0.0"] } else { &["3.0", "2.0", "1.0", "0.0"] };
            assert_eq!(ids, want, "{filter:?}");
            e.close(Path::new(&v.path)).unwrap();
        }
    }

    #[test]
    fn reads_columns_for_plugins() {
        use crate::columns::Values;
        let dir = tempfile::tempdir().unwrap();
        let csv = write_fixture(dir.path(), "cols.csv", 1000);
        let names = ["permno".to_string(), "name".to_string(), "date".to_string()];
        let check = |e: &Engine, path: &Path, label: &str| {
            e.open(path).unwrap();
            let c = e.read_columns(path, &names, 10, 5, false).unwrap();
            assert_eq!(c.rows, 5, "{label}");
            match &c.columns[0].1 {
                Values::Numbers(n) => assert_eq!(n[0], 10.0, "{label}"),
                _ => panic!("{label}: permno is a number"),
            }
            match &c.columns[1].1 {
                Values::Texts(t) => {
                    assert_eq!(t[0], None, "{label}: row 10 has no name");
                    assert_eq!(t[1].as_deref(), Some("firm 11"), "{label}");
                }
                _ => panic!("{label}: name is text"),
            }
            match &c.columns[2].1 {
                // 2000-01-01 plus 10 days, in days since 1970-01-01.
                Values::Numbers(n) => assert_eq!(n[0], 10957.0 + 10.0, "{label}"),
                _ => panic!("{label}: date is a number"),
            }
        };
        let e = engine();
        check(&e, &csv, "loaded CSV");
        let big = engine();
        big.set_large_bytes(1);
        check(&big, &csv, "large CSV");
        // A large Stata file, read by frds's own reader.
        let dta = crate::meta::tests::fixture("funda_v118.dta");
        big.open(&dta).unwrap();
        let c = big.read_columns(&dta, &["fyear".to_string(), "conm".to_string()], 1, 2, false).unwrap();
        assert_eq!(c.rows, 2);
        let small = engine();
        small.open(&dta).unwrap();
        let d = small.read_columns(&dta, &["fyear".to_string(), "conm".to_string()], 1, 2, false).unwrap();
        assert_eq!(c.encode(), d.encode(), "the same through either path");
        assert!(e.read_columns(&csv, &["nope".to_string()], 0, 1, false).is_err());
        // Directly from a row: a large SAS file finds it; a Stata file is read from the start, so not.
        let sas = crate::meta::tests::fixture("funda.sas7bdat");
        big.open(&sas).unwrap();
        small.open(&sas).unwrap();
        let cols = ["fyear".to_string(), "at".to_string()];
        // Its pages are found by a scan in the background; reading the rows waits for it to
        // get there, after which they can be found directly.
        big.rows(&sas, 3, 4).unwrap();
        let direct = big.read_columns(&sas, &cols, 3, 4, true).unwrap();
        assert_eq!(direct.encode(), small.read_columns(&sas, &cols, 3, 4, false).unwrap().encode());
        assert!(big.read_columns(&dta, &["fyear".to_string()], 1, 2, true).err().is_some_and(|e| e.to_string().contains(NOT_DIRECT)));
    }

    #[test]
    fn scans_a_file_through_once_in_chunks() {
        use crate::columns::{Columns, Values};
        let dir = tempfile::tempdir().unwrap();
        let csv = write_fixture(dir.path(), "scan.csv", 5000);
        let names = ["permno".to_string(), "name".to_string()];
        let all = |e: &Arc<Engine>, path: &Path, chunk: u64| -> (Vec<f64>, usize) {
            let scan = e.scan_columns(path, &names, chunk, false).unwrap();
            let mut seen = Vec::new();
            let mut chunks = 0;
            while let Some(Columns { rows, columns }) = scan.next().unwrap() {
                chunks += 1;
                match &columns[0].1 {
                    Values::Numbers(n) => seen.extend_from_slice(&n[..rows]),
                    _ => panic!("permno is a number"),
                }
                assert!(matches!(columns[1].1, Values::Texts(_)));
            }
            (seen, chunks)
        };
        let whole: Vec<f64> = {
            let e = engine();
            e.open(&csv).unwrap();
            match &e
                .read_columns(&csv, &names, 0, u64::MAX, false)
                .unwrap()
                .columns[0]
                .1
            {
                Values::Numbers(n) => n.clone(),
                _ => unreachable!(),
            }
        };
        // Loaded into DuckDB, and read by frds's own reader as a large file.
        let loaded = Arc::new(engine());
        loaded.open(&csv).unwrap();
        let big = Arc::new(engine());
        big.set_large_bytes(1);
        big.open(&csv).unwrap();
        for (e, label) in [(&loaded, "loaded"), (&big, "large")] {
            let (seen, chunks) = all(e, &csv, 1200);
            assert_eq!(seen, whole, "{label}: every row once, in order");
            assert!(chunks >= 2, "{label}: in chunks");
        }
        let sas = crate::meta::tests::fixture("funda.sas7bdat");
        big.open(&sas).unwrap();
        let (seen, chunks) = {
            let scan = big.scan_columns(&sas, &["fyear".to_string()], 3, true).unwrap();
            let mut n = 0;
            let mut k = 0;
            while let Some(c) = scan.next().unwrap() {
                n += c.rows;
                k += 1;
            }
            (n, k)
        };
        // A small file comes as one batch from DuckDB: all of it, in one chunk or more.
        assert_eq!(seen as u64, big.open(&sas).unwrap().row_count);
        assert!(chunks >= 1);
        // Stopped early: the reader stops instead of waiting for ever.
        let scan = big.scan_columns(&csv, &names, 100, true).unwrap();
        assert!(scan.next().unwrap().is_some());
        drop(scan);
    }

    #[test]
    fn temporary_files_left_by_a_crash_are_removed() {
        let spill = tempfile::tempdir().unwrap();
        let stale = spill.path().join("work-4000000000");
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::write(stale.join("ds_1.duckdb"), "x").unwrap();
        let e = Engine::new(spill.path()).unwrap();
        assert!(!stale.exists());
        assert_eq!(e.spill.parent(), Some(spill.path()));
        assert!(e.spill.file_name().unwrap().to_string_lossy().starts_with(&format!("work-{}-", std::process::id())));
        drop(e);
        assert_eq!(std::fs::read_dir(spill.path()).unwrap().count(), 0, "an engine removes its folder when it goes");
    }

    #[test]
    fn closing_a_file_stops_its_statistics() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_fixture(dir.path(), "slow.csv", 3_000_000);
        let e = Arc::new(engine());
        e.set_large_bytes(1);
        e.open(&path).unwrap();
        let (e2, p2) = (e.clone(), path.clone());
        let stats = std::thread::spawn(move || e2.stats(&p2));
        while e.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_empty() {
            std::thread::yield_now();
        }
        // Whether DuckDB had begun or not, a closed file's statistics are not returned.
        e.close(&path).unwrap();
        let r = stats.join().unwrap();
        assert!(r.as_ref().is_err_and(|e| e.to_string().contains("nterrupt")), "{:?}", r.map(|s| s.len()));
        assert!(e.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_empty());
    }

    #[test]
    fn a_large_csv_whose_type_changes_late_still_filters() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("late.csv");
        let mut text = String::from("k,code\n");
        for i in 0..60_000 {
            text.push_str(&format!("{i},{}\n", if i == 59_000 { "B".to_string() } else { i.to_string() }));
        }
        std::fs::write(&path, text).unwrap();
        let e = engine();
        e.set_large_bytes(1);
        let info = e.open(&path).unwrap();
        assert_eq!(info.columns[1].dtype, "BIGINT", "typed from the first rows");
        let v = e.view(&path, Some("k BETWEEN 58999 AND 59000"), None).unwrap();
        assert_eq!(v.row_count, 2);
        assert_eq!(e.rows(Path::new(&v.path), 1, 1).unwrap()[0][1].as_deref(), Some("B"));
        // A filter written for text, as on the loaded file.
        let e = engine();
        e.set_large_bytes(1);
        e.open(&path).unwrap();
        assert_eq!(e.view(&path, Some("code = 'B'"), None).unwrap().row_count, 1);
        assert_eq!(e.rows(&path, 59_000, 1).unwrap()[0][1].as_deref(), Some("B"));
    }

    /// How long the first page of FRDS_STATS_FILE takes while its statistics
    /// are being computed, against on its own.
    #[test]
    #[ignore]
    fn bench_stats_contention() {
        let Ok(file) = std::env::var("FRDS_STATS_FILE") else { return };
        let path = PathBuf::from(file);
        let e = Arc::new(engine());
        e.open(&path).unwrap();
        let t = Instant::now();
        e.rows(&path, 1000, 200).unwrap();
        println!("page alone {:>6} us", t.elapsed().as_micros());
        let (e2, p2) = (e.clone(), path.clone());
        let stats = std::thread::spawn(move || {
            let t = Instant::now();
            e2.stats(&p2).unwrap();
            t.elapsed()
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        let t = Instant::now();
        e.rows(&path, 5000, 200).unwrap();
        println!("page during stats {:>6} us", t.elapsed().as_micros());
        println!("stats took {:>6} ms", stats.join().unwrap().as_millis());
    }

    /// Time statistics, a filter (FRDS_FILTER) and a sort on a column
    /// (FRDS_SORT) of FRDS_LARGE_FILE, with the temporary files they leave.
    #[test]
    #[ignore]
    fn bench_large_work() {
        let Ok(file) = std::env::var("FRDS_LARGE_FILE") else { return };
        let path = PathBuf::from(file);
        let spill = std::env::temp_dir().join("frds-bench-spill");
        let e = Engine::new(&spill).unwrap();
        let size = |d: &Path| -> u64 { std::fs::read_dir(d).map(|r| r.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()).unwrap_or(0) };
        let t = Instant::now();
        let info = e.open(&path).unwrap();
        println!("open {:>8} ms  large {}  {} columns", t.elapsed().as_millis(), info.large, info.columns.len());
        if std::env::var_os("FRDS_COLUMNS").is_some() {
            println!("{:?}", info.columns.iter().map(|c| c.name.as_str()).collect::<Vec<_>>());
        }
        if std::env::var_os("FRDS_NO_STATS").is_none() {
            let t = Instant::now();
            let stats = e.stats(&path).unwrap();
            println!("stats {:>7} ms  ({} columns)  temp files {} MB", t.elapsed().as_millis(), stats.len(), size(&e.spill) >> 20);
        }
        if let Ok(f) = std::env::var("FRDS_FILTER") {
            let t = Instant::now();
            let v = e.view(&path, Some(&f), None).unwrap();
            println!("filter {:>6} ms  {} rows  temp files {} MB", t.elapsed().as_millis(), v.row_count, size(&e.spill) >> 20);
            e.close(Path::new(&v.path)).unwrap();
        }
        if let Ok(c) = std::env::var("FRDS_SORT") {
            let t = Instant::now();
            let v = e.view(&path, None, Some((&c, true))).unwrap();
            println!("sort {:>8} ms  {} rows  temp files {} MB", t.elapsed().as_millis(), v.row_count, size(&e.spill) >> 20);
            let t = Instant::now();
            e.rows(Path::new(&v.path), 0, 200).unwrap();
            println!("first page {:>5} ms", t.elapsed().as_millis());
            let t = Instant::now();
            e.rows(Path::new(&v.path), v.row_count / 2, 200).unwrap();
            println!("middle page {:>4} ms (waits for every row to be sorted)", t.elapsed().as_millis());
            e.close(Path::new(&v.path)).unwrap();
            let t = Instant::now();
            let v = e.view(&path, None, Some((&c, false))).unwrap();
            println!("sort again {:>4} ms", t.elapsed().as_millis());
            e.close(Path::new(&v.path)).unwrap();
        }
        e.close(&path).unwrap();
        println!("after close temp files {} MB", size(&e.spill) >> 20);
    }

    /// Time opening, paging and counting FRDS_LARGE_FILE read where it is.
    #[test]
    #[ignore]
    fn bench_large_file() {
        let Ok(file) = std::env::var("FRDS_LARGE_FILE") else { return };
        let path = PathBuf::from(file);
        let e = engine();
        let (tx, rx) = std::sync::mpsc::channel();
        e.on_counted(Arc::new(move |_: &Path, n| tx.send(n).unwrap()));
        let t = Instant::now();
        let info = e.open(&path).unwrap();
        println!("open {:>6} ms  about {} rows x {} cols", t.elapsed().as_millis(), info.row_count, info.columns.len());
        let t = Instant::now();
        e.rows(&path, 0, 200).unwrap();
        println!("first page {:>6} ms", t.elapsed().as_millis());
        let t = Instant::now();
        // Formats with the count in their header have it at once.
        let n = if info.counting { rx.recv().unwrap() } else { info.row_count };
        println!("counted {n} rows in {:>6} ms", t.elapsed().as_millis());
        for at in [n / 2, n - 100] {
            let t = Instant::now();
            let rows = e.rows(&path, at, 200).unwrap();
            println!("page at {at} {:>6} ms ({} rows)", t.elapsed().as_millis(), rows.len());
        }
    }

    #[test]
    fn opens_each_format() {
        let dir = tempfile::tempdir().unwrap();
        let engine = engine();
        for name in ["a.csv", "a.tsv", "a.parquet", "a.json"] {
            let path = write_fixture(dir.path(), name, 1000);
            let info = engine.open(&path).unwrap();
            assert_eq!(info.row_count, 1000, "{name}");
            let names: Vec<_> = info.columns.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(names, ["permno", "gvkey", "ret", "name", "date"], "{name}");

            let rows = engine.rows(&path, 10, 5).unwrap();
            assert_eq!(rows.len(), 5);
            assert_eq!(rows[0][0].as_deref(), Some("10"));
            assert_eq!(rows[0][3], None, "{name}: null is preserved");
            assert_eq!(rows[1][3].as_deref(), Some("firm 11"));
        }
    }

    #[test]
    fn stats_report_nulls() {
        let dir = tempfile::tempdir().unwrap();
        let engine = engine();
        let path = write_fixture(dir.path(), "s.parquet", 1000);
        engine.open(&path).unwrap();
        let stats = engine.stats(&path).unwrap();
        let name = stats.iter().find(|s| s.name == "name").unwrap();
        assert!(name.null_percentage.as_deref().unwrap().starts_with("10"));
        let permno = stats.iter().find(|s| s.name == "permno").unwrap();
        assert_eq!(permno.min.as_deref(), Some("0"));
        assert_eq!(permno.max.as_deref(), Some("999"));
    }

    #[test]
    fn reopens_after_change() {
        let dir = tempfile::tempdir().unwrap();
        let engine = engine();
        let path = write_fixture(dir.path(), "c.csv", 10);
        assert_eq!(engine.open(&path).unwrap().row_count, 10);
        // DuckDB writes the new file beside the old and moves it over, which
        // Windows refuses while the statistics job is reading the old one.
        // A virus scanner looking at the file just written can refuse it too,
        // so the new file is copied over the old one until that is let go.
        engine.stats_jobs.idle();
        let new = write_fixture(dir.path(), "c_new.csv", 20);
        for tries in 1.. {
            match std::fs::copy(&new, &path) {
                Ok(_) => break,
                Err(e) if tries < 50 => {
                    eprintln!("retrying: {e}");
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                Err(e) => panic!("{e}"),
            }
        }
        // Until its tab reads it again, a look at it reads the file, not the rows of before.
        let conn = engine.connection().unwrap();
        let look = || {
            let lent = engine.lend(&conn, &path, &|| false).unwrap().unwrap();
            conn.query_row(&format!("SELECT count(*) FROM {}", lent.relation), [], |r| r.get::<_, i64>(0)).unwrap()
        };
        assert!(engine.is_open(&path) && !engine.holds_rows(&path));
        assert_eq!(look(), 20);
        let before = engine.let_go_count(&path);
        assert_eq!(engine.open(&path).unwrap().row_count, 20);
        assert!(engine.let_go_count(&path) > before, "who was reading the rows of before can tell they went");
        assert!(engine.holds_rows(&path));
        assert_eq!(look(), 20);
    }

    #[test]
    fn opens_messy_csv_files() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();

        // A numeric column that turns to letter codes after the sampled rows,
        // like CRSP returns with "C" and "B" codes.
        let mut late = String::from("permno,ret\n");
        for i in 0..30_000 {
            late.push_str(&format!("{i},{}\n", if i == 25_000 { "C".to_string() } else { format!("0.{i}") }));
        }
        let path = dir.path().join("late.csv");
        std::fs::write(&path, late).unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(info.row_count, 30_000);
        assert_eq!(e.rows(&path, 25_000, 1).unwrap()[0][1].as_deref(), Some("C"));
    }

    #[test]
    fn opens_ragged_csv_files() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        // A row with too many fields.
        let path = dir.path().join("ragged.csv");
        std::fs::write(&path, "a,b\n1,2\n3,4,5\n6,7\n").unwrap();
        let info = e.open(&path).unwrap();
        assert!(info.row_count >= 2, "{info:?}");
        assert!(info.note.is_some());
    }

    #[test]
    fn a_csv_with_short_and_long_rows_keeps_its_header_and_every_row() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let path = dir.path().join("ragged.csv");
        std::fs::write(&path, "a,b,c\n1,2,3\n4,5\n6,7,8,9\n").unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(info.row_count, 3, "{info:?}");
        assert_eq!(info.columns.iter().take(3).map(|c| c.name.as_str()).collect::<Vec<_>>(), ["a", "b", "c"]);
        assert!(info.note.is_some(), "the rows that did not fit are spoken of");
        assert_eq!(e.rows(&path, 1, 1).unwrap()[0][..3], [Some("4".to_string()), Some("5".to_string()), None]);
    }

    #[test]
    fn a_damaged_parquet_file_is_spoken_of_plainly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cut.parquet");
        std::fs::write(&path, b"PAR1 not the rest").unwrap();
        let e = plain_read_error(engine().open(&path).unwrap_err(), &path).to_string();
        assert!(e.starts_with("not a readable Parquet file: "), "{e}");
        assert!(!e.contains("DESCRIBE") && !e.contains(&*dir.path().to_string_lossy()) && !e.contains('^'), "{e}");
    }

    #[test]
    fn opens_latin1_csv_files() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        // Latin-1 text.
        let path = dir.path().join("latin1.csv");
        std::fs::write(&path, b"name,city\nJos\xe9,Montr\xe9al\n").unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(info.row_count, 1);
        assert_eq!(e.rows(&path, 0, 1).unwrap()[0][0].as_deref(), Some("José"));
    }

    fn dtype(info: &DatasetInfo, name: &str) -> String {
        info.columns.iter().find(|c| c.name == name).unwrap().dtype.clone()
    }

    #[test]
    fn decimal_commas_are_read_as_numbers() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        crate::i18n::set_current(crate::i18n::Lang::En);
        let mut s = String::from("id;price;qty;words;code\n");
        for i in 0..3000 {
            let price = if i % 7 == 0 { format!("{i}") } else { format!("{},{}", i % 100, i % 10) };
            s.push_str(&format!("{i};{price};{};some, words {i};{:05}\n", if i % 50 == 0 { ".".into() } else { format!("-{},5", i % 9) }, i + 1));
        }
        let path = dir.path().join("europe.csv");
        std::fs::write(&path, &s).unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(info.row_count, 3000);
        assert_eq!(dtype(&info, "price"), "DOUBLE");
        assert_eq!(dtype(&info, "qty"), "DOUBLE");
        assert_eq!(dtype(&info, "words"), "VARCHAR", "commas in words stay text");
        assert_eq!(dtype(&info, "code"), "VARCHAR", "identifiers with leading zeros stay text");
        let note = info.note.clone().unwrap();
        assert!(note.contains("decimal comma: price, qty."), "{note}");
        assert!(note.contains("\".\" shown as missing: qty."), "{note}");
        let row = &e.rows(&path, 1, 1).unwrap()[0];
        assert_eq!(row[1].as_deref(), Some("1.1"));
        assert_eq!(row[2].as_deref(), Some("-1.5"));
        assert_eq!(e.rows(&path, 50, 1).unwrap()[0][2], None, "\".\" is missing");

        // Sorted and filtered as numbers: "99,9" is more than "100", which as text it is not.
        let v = e.view(&path, Some("price > 99.5"), Some(("price", true))).unwrap();
        assert!(v.row_count > 0);
        assert_eq!(e.rows(Path::new(&v.path), 0, 1).unwrap()[0][1].as_deref(), Some("2996.0"));
        e.close(Path::new(&v.path)).unwrap();
        let v = e.view(&path, None, Some(("price", false))).unwrap();
        assert_eq!(v.row_count, 3000);
        assert_eq!(e.rows(Path::new(&v.path), 0, 1).unwrap()[0][1].as_deref(), Some("0.0"));
        e.close(Path::new(&v.path)).unwrap();

        // Statistics, worked out in the background from the file, see the same numbers.
        e.stats_jobs.idle();
        let kept = match e.stats_jobs.get(&path) {
            crate::stats::Known::Ready(s) => s,
            _ => panic!("statistics are ready"),
        };
        let now = e.stats(&path).unwrap();
        for name in ["price", "qty"] {
            let a = kept.iter().find(|c| c.name == name).unwrap();
            let b = now.iter().find(|c| c.name == name).unwrap();
            assert_eq!((&a.min, &a.max, &a.null_percentage), (&b.min, &b.max, &b.null_percentage), "{name}");
        }
        assert_eq!(now.iter().find(|c| c.name == "price").unwrap().max.as_deref(), Some("2996.0"));
    }

    #[test]
    fn decimal_commas_in_a_comma_separated_file_stay_text() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let path = dir.path().join("quoted.csv");
        std::fs::write(&path, "id,amount\n1,\"3,50\"\n2,\"4,25\"\n3,\"10,00\"\n").unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(dtype(&info, "amount"), "VARCHAR");
        assert_eq!(info.note, None);
        assert_eq!(e.rows(&path, 0, 1).unwrap()[0][1].as_deref(), Some("3,50"));

        // Separated by tabs, the same values are numbers.
        let path = dir.path().join("tabs.tsv");
        std::fs::write(&path, "id\tamount\n1\t3,50\n2\t4,25\n").unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(dtype(&info, "amount"), "DOUBLE");
        assert_eq!(e.rows(&path, 0, 1).unwrap()[0][1].as_deref(), Some("3.5"));
    }

    #[test]
    fn missing_value_codes_are_shown_as_missing() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        crate::i18n::set_current(crate::i18n::Lang::En);
        let mut s = String::from("id,stata,r,ratio,mixed,zip\n");
        for i in 0..5000 {
            let stata = if i % 10 == 0 { ".".to_string() } else { (i * 3).to_string() };
            let r = if i % 4 == 0 { "NA".to_string() } else { format!("{}.25", i) };
            let ratio = if i == 4000 { "NA".to_string() } else { format!("{}e-2", i) };
            let mixed = if i == 4999 { "none".to_string() } else if i % 3 == 0 { ".".into() } else { i.to_string() };
            let zip = if i % 10 == 0 { ".".to_string() } else { format!("{:05}", i % 3) };
            s.push_str(&format!("{i},{stata},{r},{ratio},{mixed},{zip}\n"));
        }
        let path = dir.path().join("codes.csv");
        std::fs::write(&path, &s).unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(info.row_count, 5000);
        assert_eq!(dtype(&info, "stata"), "BIGINT");
        assert_eq!(dtype(&info, "r"), "DOUBLE");
        assert_eq!(dtype(&info, "ratio"), "DOUBLE", "a code after the sampled rows");
        assert_eq!(dtype(&info, "mixed"), "VARCHAR", "a word among the numbers keeps it text");
        assert_eq!(dtype(&info, "zip"), "VARCHAR");
        let note = info.note.clone().unwrap();
        assert!(note.contains("\".\" shown as missing: stata. "), "{note}");
        assert!(note.ends_with("\"NA\" shown as missing: r, ratio."), "{note}");
        assert!(!note.contains("decimal comma"), "{note}");
        assert_eq!(e.rows(&path, 0, 1).unwrap()[0][1..3], [None, None]);
        assert_eq!(e.rows(&path, 4999, 1).unwrap()[0][4].as_deref(), Some("none"));

        let v = e.view(&path, Some("stata >= 14000"), Some(("stata", true))).unwrap();
        assert_eq!(e.rows(Path::new(&v.path), 0, 1).unwrap()[0][1].as_deref(), Some("14997"));
        e.close(Path::new(&v.path)).unwrap();
        let stats = e.stats(&path).unwrap();
        let stata = stats.iter().find(|c| c.name == "stata").unwrap();
        assert_eq!(stata.null_percentage.as_deref(), Some("10.00"));
        assert_eq!(stata.max.as_deref(), Some("14997"));
    }

    #[test]
    fn columns_that_are_only_codes_or_all_numbers_are_left_as_read() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let path = dir.path().join("only.csv");
        std::fs::write(&path, "a;b;c;d\nNA;1;x;1.5\n.;2;3,5;1,5\nNA;3;y;2\n").unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(dtype(&info, "a"), "VARCHAR", "no number among the codes");
        assert_eq!(dtype(&info, "b"), "BIGINT");
        assert_eq!(dtype(&info, "c"), "VARCHAR");
        assert_eq!(dtype(&info, "d"), "VARCHAR", "a decimal point and a decimal comma in one column");
        assert_eq!(info.note, None);
        assert_eq!(info.row_count, 3);
    }

    #[test]
    fn thousands_separators_are_not_read_as_decimal_commas() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        // Every comma has three digits after it: thousands, perhaps, so the column stays text.
        let path = dir.path().join("thousands.csv");
        std::fs::write(&path, "id;amount\n1;1,234\n2;12,500\n3;999\n").unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(dtype(&info, "amount"), "VARCHAR");
        assert_eq!(info.note, None);
        assert_eq!(e.rows(&path, 1, 1).unwrap()[0][1].as_deref(), Some("12,500"));

        // One value with other than three decimals shows the commas are decimal.
        let path = dir.path().join("decimals.csv");
        std::fs::write(&path, "id;amount\n1;1,234\n2;12,5\n3;999\n").unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(dtype(&info, "amount"), "DOUBLE");
        assert_eq!(e.rows(&path, 0, 1).unwrap()[0][1].as_deref(), Some("1.234"));
    }

    #[test]
    fn each_column_is_named_with_its_own_missing_value_codes() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        crate::i18n::set_current(crate::i18n::Lang::En);
        let path = dir.path().join("codes.csv");
        std::fs::write(&path, "id,v,w,x\n1,.,2,.\n2,3,NA,NA\n3,4,5,6\n").unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(info.row_count, 3);
        assert_eq!(
            info.note.as_deref(),
            Some(
                "Read as numbers, with \".\" shown as missing: v. Read as numbers, with \"NA\" shown as missing: w. \
                 Read as numbers, with \".\" and \"NA\" shown as missing: x."
            )
        );
    }

    #[test]
    fn decimal_commas_in_latin1_files_are_read_as_numbers() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        crate::i18n::set_current(crate::i18n::Lang::En);
        let path = dir.path().join("latin1.csv");
        std::fs::write(&path, b"name;price\nJos\xe9;3,50\nRen\xe9;4,25\n").unwrap();
        let info = e.open(&path).unwrap();
        assert_eq!(dtype(&info, "price"), "DOUBLE");
        let note = info.note.unwrap();
        assert!(note.starts_with("Read as Latin-1 text") && note.ends_with("decimal comma: price."), "{note}");
        assert_eq!(e.rows(&path, 1, 1).unwrap()[0], [Some("René".to_string()), Some("4.25".to_string())]);
    }

    /// How long opening takes with columns to turn into numbers, and without.
    /// Run with `cargo test --lib text_numbers_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn text_numbers_timing() {
        let dir = tempfile::tempdir().unwrap();
        let mut plain = String::from("id,ret,name,city,date\n");
        let mut europe = String::from("id;ret;price;qty;name\n");
        let mut codes = String::from("id,ret,v,w,name\n");
        let mut words = String::from("a,b,c,d,e,f,g,h\n");
        for i in 0..200_000u64 {
            plain.push_str(&format!("{i},0.{i},firm {i},city {},2020-01-{:02}\n", i % 97, i % 28 + 1));
            europe.push_str(&format!("{i};0,{i};{},{};{};firm {i}\n", i % 1000, i % 100, if i % 9 == 0 { "." } else { "3" }));
            codes.push_str(&format!("{i},0.{i},{},{},firm {i}\n", if i % 9 == 0 { ".".into() } else { i.to_string() }, if i % 7 == 0 { "NA".into() } else { format!("{i}.5") }));
            words.push_str(&format!("w{i},x{i},y {i},z {i},v{i},u{i},t{i},s{i}\n"));
        }
        for (name, text) in [("plain.csv", plain), ("europe.csv", europe), ("codes.csv", codes), ("words.csv", words)] {
            let path = dir.path().join(name);
            std::fs::write(&path, text).unwrap();
            let e = engine();
            let t = Instant::now();
            let info = e.open(&path).unwrap();
            let open = t.elapsed();
            // The same load on its own, and the search for numbers in it.
            let conn = e.connection().unwrap();
            let t = Instant::now();
            conn.execute_batch(&format!("CREATE TABLE timing AS SELECT * FROM {}", source_with(&path, Format::Csv, "sample_size=20480"))).unwrap();
            let load = t.elapsed();
            let t = Instant::now();
            let found = text_numbers(&conn, "timing", &path, Format::Csv, "sample_size=20480").unwrap();
            let search = t.elapsed();
            let t = Instant::now();
            if !found.is_empty() {
                let replace = found.iter().map(|f| format!("{} AS {}", f.sql, ident(&f.column))).collect::<Vec<_>>().join(", ");
                conn.execute_batch(&format!("CREATE OR REPLACE TABLE timing AS SELECT * REPLACE ({replace}) FROM timing")).unwrap();
            }
            let alter = t.elapsed();
            conn.execute_batch("DROP TABLE timing").unwrap();
            println!(
                "{name:>11}: open {:>5} ms; load alone {:>5} ms, finding numbers {:>4} ms, changing types {:>4} ms; {} columns read as numbers ({:?})",
                open.as_millis(),
                load.as_millis(),
                search.as_millis(),
                alter.as_millis(),
                found.len(),
                info.note
            );
        }
    }

    #[test]
    fn queries_files_relative_to_the_project() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        std::fs::create_dir(dir.path().join("raw")).unwrap();
        write_fixture(&dir.path().join("raw"), "a_2020.parquet", 10);
        write_fixture(&dir.path().join("raw"), "a_2021.parquet", 5);
        std::fs::write(dir.path().join("raw").join("names.csv"), "permno,company\n1,Alpha\n2,Beta\n").unwrap();

        let info = e.query(dir.path(), &[], "SELECT * FROM 'raw/a_*.parquet' WHERE permno < 3;").unwrap();
        assert_eq!(info.row_count, 6);
        assert_eq!(info.format, Format::Query);

        // Join across files, as when checking merge keys.
        let info = e
            .query(
                dir.path(),
                &[],
                "SELECT n.company, count(*) AS n FROM 'raw/a_2020.parquet' a JOIN 'raw/names.csv' n USING (permno) GROUP BY 1 ORDER BY 1",
            )
            .unwrap();
        let key = PathBuf::from(&info.path);
        let rows = e.rows(&key, 0, 10).unwrap();
        assert_eq!(rows, [vec![Some("Alpha".into()), Some("1".into())], vec![Some("Beta".into()), Some("1".into())]]);
        e.close(&key).unwrap();
        assert!(e.rows(&key, 0, 1).is_err());
    }

    fn count(e: &Engine, root: &Path, sql: &str) -> i64 {
        let info = e.query(root, &[], sql).unwrap();
        let n = e.rows(Path::new(&info.path), 0, 1).unwrap()[0][0].clone().unwrap().parse().unwrap();
        e.close(Path::new(&info.path)).unwrap();
        n
    }

    #[test]
    fn queries_read_stata_and_sas() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let raw = dir.path().join("raw");
        std::fs::create_dir(&raw).unwrap();
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), raw.join("funda.dta")).unwrap();
        std::fs::copy(crate::meta::tests::fixture("funda.sas7bdat"), raw.join("funda.sas7bdat")).unwrap();
        std::fs::write(raw.join("names.csv"), "permno,company\n1,Alpha\n2,Beta\n").unwrap();
        let stata = e.open(&raw.join("funda.dta")).unwrap().row_count as i64;
        let sas = e.open(&raw.join("funda.sas7bdat")).unwrap().row_count as i64;
        assert!(stata > 0 && sas > 0);
        assert_eq!(count(&e, dir.path(), "SELECT count(*) FROM 'raw/funda.dta'"), stata);
        assert_eq!(count(&e, dir.path(), "SELECT count(*) FROM \"raw/funda.sas7bdat\" AS f"), sas);
        // With files DuckDB reads itself, in one query.
        assert_eq!(
            count(&e, dir.path(), "SELECT (SELECT count(*) FROM 'raw/funda.dta') + (SELECT count(*) FROM 'raw/names.csv')"),
            stata + 2
        );
    }

    #[test]
    fn a_query_may_start_with_comments_but_still_only_reads() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        assert_eq!(count(&e, dir.path(), "-- how many?\n/* a note */ SELECT 42"), 42);
        let out = dir.path().join("x.csv");
        let write = format!("-- harmless\nCOPY (SELECT 1) TO '{}'", out.display());
        assert!(e.query(dir.path(), &[], &write).is_err());
        assert!(e.query(dir.path(), &[], "-- only a comment").is_err());
        assert!(!out.exists());
    }

    /// A script's margin: kept statistics at once; others only when asked, worked out, kept,
    /// and the file let go again.
    #[test]
    fn a_glance_works_out_statistics_only_when_asked_and_lets_go() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let path = dir.path().join("funda.dta");
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), &path).unwrap();
        assert!(e.glance_stats(&path, Glance::Kept).unwrap().is_none(), "nothing worked out unasked");
        assert!(!e.is_open(&path));
        // A large file, only when asked whatever its size.
        e.set_large_bytes(1);
        assert!(e.glance_stats(&path, Glance::Small).unwrap().is_none(), "a large file waits to be asked");
        e.set_large_bytes(1 << 30);
        let s = e.glance_stats(&path, Glance::Small).unwrap().expect("a small one at once");
        assert!(s.iter().any(|c| c.name == "at"));
        assert!(!e.is_open(&path), "let go again");
        assert_eq!(e.glance_stats(&path, Glance::Kept).unwrap(), Some(s), "and kept");
    }

    /// A glance or a query that found a file closed lets it go after, but not when a tab
    /// opened it meanwhile (two tabs at start, a folder's and the file's, open it at once).
    #[test]
    fn what_a_tab_opens_is_not_let_go_by_a_glance() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let path = dir.path().join("funda.dta");
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), &path).unwrap();
        // The glance found it closed and opened it; the tab opens it before the glance is done.
        e.open(&path).unwrap();
        e.open_held(&path).unwrap();
        e.let_go(&path);
        assert!(e.is_open(&path), "the tab's file stays open");
        assert!(e.rows(&path, 0, 1).is_ok());
        // Once the tab closes it, a glance lets it go again.
        e.close(&path).unwrap();
        e.open(&path).unwrap();
        e.let_go(&path);
        assert!(!e.is_open(&path));
        // A file a tab could not open is not held: once it can be, a glance lets it go.
        let later = dir.path().join("later.dta");
        assert!(e.open_held(&later).is_err());
        std::fs::copy(&path, &later).unwrap();
        e.open(&later).unwrap();
        e.let_go(&later);
        assert!(!e.is_open(&later));
    }

    #[test]
    fn a_page_loading_again_leaves_nothing_of_the_window_open() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let csv = dir.path().join("a.csv");
        std::fs::write(&csv, "a,b\n1,x\n2,y\n3,z\n").unwrap();
        // A tab's file, a filter on it and a query's result, none closed by the page; and a file
        // something else has open for a moment, which is not the window's to close.
        e.open_held(&csv).unwrap();
        let view = e.view(&csv, Some("a > 1"), None).unwrap();
        let result = e.query(dir.path(), &[], "SELECT * FROM 'a.csv'").unwrap();
        let other = dir.path().join("other.csv");
        std::fs::write(&other, "c\n1\n").unwrap();
        e.open(&other).unwrap();
        assert!(e.is_open(Path::new(&view.path)) && e.is_open(Path::new(&result.path)));
        e.close_window();
        let open: Vec<PathBuf> = e.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).keys().cloned().collect();
        assert_eq!(open, vec![other], "only what the window did not open is left");
        assert!(e.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_empty());
    }

    #[test]
    fn a_query_leaves_nothing_loaded_but_what_was_open() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), dir.path().join("funda.dta")).unwrap();
        std::fs::copy(crate::meta::tests::fixture("funda.sas7bdat"), dir.path().join("funda.sas7bdat")).unwrap();
        assert!(count(&e, dir.path(), "SELECT count(*) FROM 'funda.dta'") > 0);
        assert!(e.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_empty(), "the query's own file is let go");
        // Open in a tab, by the name the tab uses: it stays open.
        let tab = crate::files::strip_verbatim(std::fs::canonicalize(dir.path().join("funda.sas7bdat")).unwrap());
        e.open(&tab).unwrap();
        e.set_large_bytes(1);
        assert!(count(&e, dir.path(), "SELECT (SELECT count(*) FROM 'funda.sas7bdat') + (SELECT count(*) FROM 'funda.dta')") > 0);
        let open: Vec<PathBuf> = e.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).keys().cloned().collect();
        assert_eq!(open, [tab]);
        // A large file loaded to disk for the query: its temporary database file goes too.
        let files = |d: &Path| std::fs::read_dir(d).map(|r| r.filter_map(|x| x.ok()).filter(|x| x.path().extension().is_some_and(|e| e == "duckdb")).count()).unwrap_or(0);
        assert_eq!(files(&e.spill), 0, "no temporary database left in {}", e.spill.display());
    }

    #[test]
    fn a_query_names_a_stata_file_twice() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), dir.path().join("funda.dta")).unwrap();
        let n = e.open(&dir.path().join("funda.dta")).unwrap().row_count as i64;
        assert_eq!(count(&e, dir.path(), "SELECT count(*) FROM 'funda.dta' a, 'funda.dta' b"), n * n);
    }

    #[test]
    fn a_query_reads_a_large_stata_file_from_disk() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), dir.path().join("funda.dta")).unwrap();
        let n = engine().open(&dir.path().join("funda.dta")).unwrap().row_count as i64;
        e.set_large_bytes(1);
        assert!(e.open(&dir.path().join("funda.dta")).unwrap().large);
        assert_eq!(count(&e, dir.path(), "SELECT count(*) FROM 'funda.dta'"), n);
    }

    #[test]
    fn a_glob_over_stata_files_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), dir.path().join("a.dta")).unwrap();
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), dir.path().join("b.dta")).unwrap();
        let err = e.query(dir.path(), &[], "SELECT * FROM '*.dta'").unwrap_err().to_string();
        assert!(err.contains("one at a time"), "{err}");
    }

    #[test]
    fn a_refused_stata_file_is_not_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), dir.path().join("funda.dta")).unwrap();
        let refuse = |_: &Path| Err(Error::CloudOnly("x".into()));
        assert!(e.query_with(dir.path(), &[], "SELECT * FROM 'funda.dta'", &refuse).is_err());
        assert!(e.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_empty());
    }

    #[test]
    fn queries_cannot_write() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let out = dir.path().join("out.csv");
        let copy = format!("COPY (SELECT 1) TO '{}'", out.display());
        assert!(e.query(dir.path(), &[], &copy).is_err());
        assert!(e.query(dir.path(), &[], &format!("SELECT 1; {copy}")).is_err());
        assert!(e.query(dir.path(), &[], "INSTALL httpfs").is_err());
        assert!(!out.exists());
        assert!(e.query(dir.path(), &[], "SELECT ';' AS semicolon").is_ok());

        // A quote in a comment once hid a second statement from the check.
        let hidden = format!("SELECT 1 AS a -- '\n; {copy}; SELECT 1 AS b -- '");
        assert!(e.query(dir.path(), &[], &hidden).is_err());
        let hidden = format!("SELECT 1 AS a /* ' */; {copy}");
        assert!(e.query(dir.path(), &[], &hidden).is_err());
        assert!(e.query(dir.path(), &[], &format!("SELECT * FROM query('{}')", copy.replace('\'', "''"))).is_err());
        assert!(!out.exists());

        // Nor can a filter on an open file.
        let data = write_fixture(dir.path(), "d.csv", 3);
        e.open(&data).unwrap();
        assert!(e.view(&data, Some(&format!("true -- '\n); {copy}; SELECT (1")), None).is_err());
        assert!(!out.exists());
    }

    #[test]
    fn finds_every_file_a_query_reads() {
        let e = engine();
        let conn = e.connection().unwrap();
        let sources = |sql: &str| query_sources(&conn, sql);
        assert_eq!(
            sources("SELECT * FROM \"raw/x.csv\" JOIN read_csv($$a.csv$$, header = true) USING (k) WHERE k IN (FROM read_parquet(['b.parquet', 'c/*.parquet']))").unwrap(),
            ["a.csv", "b.parquet", "c/*.parquet", "raw/x.csv"]
        );
        assert_eq!(sources("SELECT 1 -- 'x.csv'").unwrap(), Vec::<String>::new());
        assert_eq!(sources("FROM range(3), (SELECT unnest([1, 2]))").unwrap(), Vec::<String>::new());
        assert!(sources("SELECT * FROM read_csv('raw/x' || '.csv')").is_err());
        assert!(sources("SELECT * FROM read_text(concat('a', '.txt'))").is_err());
        assert!(sources("SELECT 1; SELECT 2").is_err());
        assert_eq!(sources("FROM raw.csv").unwrap(), ["csv", "raw.csv"]);
        assert!(sources("PIVOT (SELECT 1 AS a, 2 AS b) ON a USING sum(b)").unwrap_err().to_string().contains("IN ("));
    }

    #[test]
    fn running_two_statements_is_refused_even_unchecked() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.csv");
        let e = engine();
        let conn = e.connection().unwrap();
        let copy = format!("SELECT 1; COPY (SELECT 1) TO '{}'", out.display());
        assert!(e.store_result(&conn, &copy, Format::Query).is_err());
        assert!(!out.exists());
    }

    #[test]
    fn filters_read_only_the_open_file() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let data = write_fixture(dir.path(), "d.parquet", 5);
        write_fixture(dir.path(), "other.csv", 5);
        e.open(&data).unwrap();
        assert_eq!(e.view(&data, Some("permno < 2"), None).unwrap().row_count, 2);
        for f in ["permno IN (FROM 'other.csv' SELECT permno)", "EXISTS (FROM other.csv)", "EXISTS (FROM read_csv($$other.csv$$))"] {
            let err = e.view(&data, Some(f), None).unwrap_err();
            assert!(err.to_string().contains("not read other files"), "{f}: {err}");
        }
        // Reading the Parquet file again goes through the gate.
        let seen = Mutex::new(Vec::new());
        e.view_with(&data, None, None, &|p| {
            seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(p.to_path_buf());
            Ok(())
        })
        .unwrap();
        assert_eq!(seen.into_inner().unwrap().len(), 1);
    }

    /// A file that is only in the cloud is refused by name, by glob, in
    /// another project folder, or behind `**/`, unless downloads are allowed.
    #[cfg(windows)]
    #[test]
    fn a_query_may_not_read_a_cloud_file() {
        use crate::cloud::check_read;
        use crate::settings::CloudFiles;
        use std::os::windows::ffi::OsStrExt;
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        std::fs::create_dir(b.path().join("raw")).unwrap();
        let f = b.path().join("raw").join("c.csv");
        let top = b.path().join("top.csv");
        for p in [&f, &top] {
            std::fs::write(p, "x\n1\n").unwrap();
        }
        let e = engine();
        let folders = vec![b.path().to_string_lossy().into_owned()];
        let run = |sql: &str, policy| e.query_with(a.path(), &folders, sql, &|p| check_read(p, policy, false));
        assert!(run("SELECT * FROM 'raw/c.csv'", CloudFiles::Ask).is_ok());
        assert!(run("FROM top.csv", CloudFiles::Ask).is_ok());
        let flag = |p: &Path, attrs: u32| {
            let wide: Vec<u16> = p.as_os_str().encode_wide().chain([0]).collect();
            unsafe { windows_sys::Win32::Storage::FileSystem::SetFileAttributesW(wide.as_ptr(), attrs) };
        };
        flag(&f, 0x1000);
        flag(&top, 0x1000);
        for sql in [
            "SELECT * FROM 'raw/c.csv'",
            r"FROM read_csv($$RAW\C.CSV$$)",
            "FROM top.csv",
            "FROM \"**/*.csv\"",
            "SELECT 1 WHERE EXISTS (FROM 'raw/*.csv')",
        ] {
            for policy in [CloudFiles::Ask, CloudFiles::Never] {
                let err = run(sql, policy).unwrap_err();
                assert!(err.to_string().starts_with("cloud-only:"), "{sql}: {err}");
            }
        }
        assert!(run("SELECT * FROM 'raw/c.csv'", CloudFiles::Open).is_ok());
        flag(&f, 0x80);
        flag(&top, 0x80);
    }

    #[test]
    fn queries_ask_before_reading_each_file() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        std::fs::create_dir(dir.path().join("raw")).unwrap();
        write_fixture(&dir.path().join("raw"), "a_2020.parquet", 3);
        write_fixture(&dir.path().join("raw"), "a_2021.parquet", 3);
        let seen = Mutex::new(Vec::new());
        let note = |p: &Path| {
            seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(p.file_name().unwrap().to_string_lossy().into_owned());
            Ok(())
        };
        e.query_with(dir.path(), &[], "SELECT * FROM \"raw/a_*.parquet\"", &note).unwrap();
        let mut got = seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        got.sort();
        assert_eq!(got, ["a_2020.parquet", "a_2021.parquet"]);

        // A refusal stops the query.
        let refuse = |_: &Path| Err(Error::CloudOnly("x".into()));
        assert!(e.query_with(dir.path(), &[], "FROM read_parquet($$raw/a_2020.parquet$$)", &refuse).is_err());
        assert!(e.query_with(dir.path(), &[], "SELECT 42", &refuse).is_ok());

        // Network shares and URLs are never touched.
        for name in ["//server/share/x.csv", "\\\\server\\share\\x.csv", "https://example.com/x.csv"] {
            let e2 = e.query(dir.path(), &[], &format!("SELECT * FROM '{name}'")).unwrap_err();
            assert!(e2.to_string().contains("on this computer"), "{name}: {e2}");
        }
    }

    #[test]
    fn filters_and_sorts_an_open_file() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let path = write_fixture(dir.path(), "f.parquet", 100);
        e.open(&path).unwrap();
        let v = e.view(&path, Some("gvkey = 7"), Some(("permno", true))).unwrap();
        assert_eq!(v.row_count, 1);
        assert_eq!(e.rows(Path::new(&v.path), 0, 1).unwrap()[0][0].as_deref(), Some("7"));
        let v = e.view(&path, Some("permno < 10"), Some(("permno", true))).unwrap();
        assert_eq!(e.rows(Path::new(&v.path), 0, 1).unwrap()[0][0].as_deref(), Some("9"));
        assert!(e.view(&path, Some("1=1; DROP TABLE x"), None).is_err());
    }

    /// A sort shows its first rows at once and the rest as they are sorted: pages past
    /// them, and anything else that reads the view, see every row in order.
    #[test]
    fn a_sort_shows_its_first_rows_then_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let n = HEAD_ROWS * 3;
        let path = write_fixture(dir.path(), "f.parquet", n);
        e.open(&path).unwrap();
        let v = e.view(&path, None, Some(("permno", true))).unwrap();
        assert_eq!((v.row_count, v.first_sorted), (n, Some(HEAD_ROWS)));
        let key = Path::new(&v.path);
        let first = |offset| e.rows(key, offset, 1).unwrap()[0][0].clone().unwrap();
        assert_eq!(first(0), (n - 1).to_string());
        assert_eq!(first(HEAD_ROWS - 1), (n - HEAD_ROWS).to_string());
        assert_eq!(first(HEAD_ROWS), (n - HEAD_ROWS - 1).to_string());
        assert_eq!(first(n - 1), "0");
        assert_eq!(e.rows(key, HEAD_ROWS - 100, 200).unwrap().len(), 200);
        assert_eq!(e.value_counts(key, "gvkey", 1).unwrap()[0].1, n / 100);
        // A filter counts the rows it leaves.
        let v = e.view(&path, Some("gvkey < 50"), Some(("permno", false))).unwrap();
        assert_eq!(v.row_count, n / 2);
        assert_eq!(e.rows(Path::new(&v.path), n / 2 - 1, 1).unwrap()[0][0].as_deref(), Some((n - 51).to_string().as_str()));
        // Closed while the rest are sorted: nothing is left, and its pages say it is gone.
        let v = e.view(&path, None, Some(("ret", false))).unwrap();
        e.close(Path::new(&v.path)).unwrap();
        assert!(e.rows(Path::new(&v.path), n - 1, 1).is_err());
        e.close(&path).unwrap();
    }

    #[test]
    fn rejects_unknown_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.txt");
        std::fs::write(&path, "hello").unwrap();
        assert!(matches!(engine().open(&path), Err(Error::Unsupported(_))));
    }

    #[test]
    fn handles_awkward_paths() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("O'Brien data");
        std::fs::create_dir(&sub).unwrap();
        let path = write_fixture(&sub, "x y.csv", 3);
        assert_eq!(engine().open(&path).unwrap().row_count, 3);
        // Letters DuckDB reads as a pattern: the file named, not one the pattern fits.
        let e = engine();
        for (folder, name, other) in [("O'Brien data", "data[1].csv", "data1.csv"), ("[2024] project", "a.parquet", "b.parquet"), ("O'Brien data", "what?.json", "whats.json")] {
            if cfg!(windows) && name.contains('?') {
                continue;
            }
            let sub = dir.path().join(folder);
            std::fs::create_dir_all(&sub).unwrap();
            write_fixture(&sub, other, 5);
            let path = write_fixture(&sub, name, 4);
            assert_eq!(e.open(&path).unwrap().row_count, 4, "{name} in {folder}");
            assert_eq!(e.rows(&path, 0, 10).unwrap().len(), 4, "{name} in {folder}");
        }
        // A project's folder with a comma in its name, and a file of it named in a query.
        let risk = dir.path().join("Risk, Return");
        std::fs::create_dir_all(risk.join("raw")).unwrap();
        write_fixture(&risk.join("raw"), "a.parquet", 6);
        assert_eq!(e.query(&risk, &[], "SELECT * FROM 'raw/a.parquet'").unwrap().row_count, 6);
    }

    /// Run with `cargo test --release -- --ignored` to check speed on large files.
    #[test]
    #[ignore]
    fn large_files_page_quickly() {
        let dir = tempfile::tempdir().unwrap();
        let engine = engine();
        for name in ["big.parquet", "big.csv"] {
            let path = write_fixture(dir.path(), name, 5_000_000);
            let t = Instant::now();
            let info = engine.open(&path).unwrap();
            let opened = t.elapsed();
            assert_eq!(info.row_count, 5_000_000);
            let t = Instant::now();
            let rows = engine.rows(&path, 4_900_000, 200).unwrap();
            let paged = t.elapsed();
            assert_eq!(rows[0][0].as_deref(), Some("4900000"));
            println!("{name}: open {opened:?}, deep page {paged:?}");
        }
    }

    /// Time opening every data file in `FRDS_BENCH_DIR`, as frds does when
    /// one is clicked: `cargo test --release bench_dir -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_dir() {
        let Ok(dir) = std::env::var("FRDS_BENCH_DIR") else { return };
        let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        files.sort();
        struct Discard;
        impl crate::rows::Sink for Discard {
            fn columns(&mut self, _: &[(String, crate::rows::ColType)]) -> Result<()> {
                Ok(())
            }
            fn row(&mut self, _: &[crate::rows::Value]) -> Result<()> {
                Ok(())
            }
        }
        for path in files {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            // How long reading takes on its own, without loading into DuckDB.
            let t = Instant::now();
            let parsed = match crate::rows::loadable(&path) {
                Some(Format::Stata) => crate::meta::stata::rows(&path, &mut Discard),
                Some(Format::Spss) => crate::meta::spss::rows(&path, &mut Discard),
                Some(Format::Sas) => crate::meta::sas::rows(&path, &mut Discard),
                Some(Format::Feather) => crate::meta::feather::rows(&path, &mut Discard),
                Some(Format::Excel) => crate::meta::excel::rows(&path, &mut Discard),
                Some(Format::R) => crate::meta::rds::rows(&path, &mut Discard),
                _ => Err(Error::Other("-".into())),
            };
            if parsed.is_ok() {
                println!("{name:<20} parse only {:>6} ms", t.elapsed().as_millis());
                let conn = offline_connection().unwrap();
                let t = Instant::now();
                crate::rows::load(&conn, "t", &path).unwrap();
                println!("{name:<20} load only  {:>6} ms", t.elapsed().as_millis());
                let t = Instant::now();
                let _ = crate::meta::read(&path, &conn);
                println!("{name:<20} meta only  {:>6} ms", t.elapsed().as_millis());
            }
            let engine = engine();
            let t = Instant::now();
            match engine.open(&path) {
                Ok(info) => {
                    let opened = t.elapsed();
                    let t = Instant::now();
                    let deep = info.row_count.saturating_sub(200);
                    let rows = engine.rows(&path, deep, 200).map(|r| r.len());
                    println!(
                        "{name:<20} open {:>6} ms  page {:>4} ms  {} rows x {} cols  {:?}",
                        opened.as_millis(),
                        t.elapsed().as_millis(),
                        info.row_count,
                        info.columns.len(),
                        rows.err()
                    );
                }
                Err(e) => println!("{name:<20} FAILED after {:?}: {e}", t.elapsed()),
            }
        }
    }
}
#[cfg(test)]
mod query_safety {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn rewrites_csv_reads() {
        assert_eq!(
            protect_csv_scans("SELECT * FROM 'raw/a.csv' a JOIN 'b.parquet' USING (id)"),
            "SELECT * FROM read_csv('raw/a.csv', sample_size=-1) a JOIN 'b.parquet' USING (id)"
        );
        assert_eq!(
            protect_csv_scans("select * from read_csv('x.csv', header=true) join 'y.TSV' using (k)"),
            "select * from read_csv('x.csv', header=true, sample_size=-1) join read_csv('y.TSV', sample_size=-1) using (k)"
        );
        assert_eq!(protect_csv_scans("FROM read_csv_auto('x.csv', sample_size=100)"), "FROM read_csv_auto('x.csv', sample_size=100)");
        assert_eq!(protect_csv_scans("SELECT 'a.csv' AS name"), "SELECT 'a.csv' AS name");
    }

    /// DuckDB 1.4 never returned from a CSV conversion error; 1.5 does. The
    /// protections above stay, since they also avoid the error altogether.
    #[test]
    fn csv_conversion_errors_return() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("late.csv");
        let mut s = String::from("a
");
        for i in 0..30_000 {
            s.push_str(if i == 25_000 { "C
" } else { "1.5
" });
        }
        std::fs::write(&f, s).unwrap();
        let sql = format!("SELECT avg(a) FROM read_csv({}, sample_size=20480)", literal(&f.to_string_lossy()));
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let c = offline_connection().unwrap();
            let r: std::result::Result<f64, _> = c.query_row(&sql, [], |r| r.get(0));
            let _ = tx.send(r.is_err());
        });
        assert!(rx.recv_timeout(Duration::from_secs(30)).expect("DuckDB did not return"));
    }

    #[test]
    fn queries_over_messy_csv_files_return() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = String::from("permno,ret
");
        for i in 0..30_000 {
            s.push_str(&format!("{i},{}
", if i == 25_000 { "C".to_string() } else { format!("0.{i}") }));
        }
        std::fs::write(dir.path().join("late.csv"), s).unwrap();
        let root = dir.path().to_path_buf();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let e = Engine::new(&std::env::temp_dir().join("frds-test-spill")).unwrap();
            let r = e.query(&root, &[], "SELECT count(*) AS n, count(TRY_CAST(ret AS DOUBLE)) AS numeric FROM 'late.csv'");
            let rows = r.and_then(|i| e.rows(Path::new(&i.path), 0, 1));
            let _ = tx.send(rows.map_err(|e| e.to_string()));
        });
        let rows = rx.recv_timeout(Duration::from_secs(30)).expect("query did not return").unwrap();
        assert_eq!(rows[0], [Some("30000".to_string()), Some("29999".to_string())]);
    }

    /// The same messy CSV beside a Stata file: the query with the Stata file
    /// swapped for its table is read again with the CSV's types from all rows.
    #[test]
    fn a_messy_csv_beside_a_stata_file_returns() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = String::from("permno,ret\n");
        for i in 0..30_000 {
            s.push_str(&format!("{i},{}\n", if i == 25_000 { "C".to_string() } else { format!("0.{i}") }));
        }
        std::fs::write(dir.path().join("late.csv"), s).unwrap();
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), dir.path().join("funda.dta")).unwrap();
        let e = Engine::new(&std::env::temp_dir().join("frds-test-spill")).unwrap();
        let n = e.open(&dir.path().join("funda.dta")).unwrap().row_count;
        let sql = "SELECT (SELECT count(*) FROM 'funda.dta') + (SELECT count(TRY_CAST(ret AS DOUBLE)) FROM 'late.csv')";
        let info = e.query(dir.path(), &[], sql).unwrap();
        let got = e.rows(Path::new(&info.path), 0, 1).unwrap()[0][0].clone();
        assert_eq!(got, Some((n + 29_999).to_string()));
    }
}
#[cfg(test)]
mod loaded_formats {
    use super::*;

    #[test]
    fn opens_stata_spss_and_excel() {
        let e = Engine::new(&std::env::temp_dir().join("frds-test-spill")).unwrap();
        let fx = |n: &str| crate::meta::tests::fixture(n);
        for (file, format, rows) in [
            ("prices.feather", Format::Feather, 3),
            ("funda.sas7bdat", Format::Sas, 3),
            ("funda.xpt", Format::Sas, 3),
            ("funda_v118.dta", Format::Stata, 5),
            ("dates_strl_v118.dta", Format::Stata, 2),
            ("funda_long.sav", Format::Spss, 5),
            ("dates_long.sav", Format::Spss, 2),
            ("crsp.xlsx", Format::Excel, 4),
        ] {
            let info = e.open(&fx(file)).unwrap();
            assert_eq!((info.format, info.row_count), (format, rows), "{file}");
        }
        let info = e.open(&fx("funda_v118.dta")).unwrap();
        assert_eq!(info.columns[1].label.as_deref(), Some("Fiscal year"));
        let r = e.rows(&fx("dates_strl_v118.dta"), 0, 1).unwrap();
        assert_eq!(r[0][1].as_deref(), Some("2020-01-31"));
        assert_eq!(r[0][2].as_deref(), Some("2020-01-31 12:30:00"));
        let stats = e.stats(&fx("funda_v118.dta")).unwrap();
        assert_eq!(stats.iter().find(|s| s.name == "fyear").unwrap().max.as_deref(), Some("2021"));
        let counts = e.value_counts(&fx("dates_long.sav"), "x", 10).unwrap();
        assert_eq!(counts.len(), 2);
        assert!(counts.contains(&(None, 1)), "missing values are counted");
        let v = e.view(&fx("crsp.xlsx"), Some("ret > 0.015"), None).unwrap();
        assert_eq!(v.row_count, 2);
    }

    /// Another sheet of a workbook chosen: its rows, columns, statistics and filters come from that sheet.
    #[test]
    fn opens_the_sheet_chosen() {
        let e = Engine::new(&std::env::temp_dir().join("frds-test-spill")).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("two.xlsx");
        std::fs::copy(crate::meta::tests::fixture("crsp.xlsx"), &path).unwrap();
        let names = |i: &DatasetInfo| i.columns.iter().map(|c| c.name.clone()).collect::<Vec<_>>();
        let info = e.open_held(&path).unwrap();
        assert_eq!((names(&info), info.row_count), (vec!["permno".into(), "ticker".into(), "ret".into()], 4));
        assert_eq!(info.sheet.as_deref(), Some("firms"), "the sheet read is named");
        assert_eq!(e.background_stats(&path).unwrap().unwrap().len(), 3);

        crate::meta::excel::choose(&path, "notes");
        e.read_again(&path);
        let info = e.open_held(&path).unwrap();
        assert_eq!((names(&info), info.row_count), (vec!["note".into()], 1));
        assert_eq!(info.sheet.as_deref(), Some("notes"));
        // What reads the open file again, a check or a comparison, is told the same sheet.
        assert_eq!(e.open(&path).unwrap().sheet.as_deref(), Some("notes"));
        assert_eq!(e.rows(&path, 0, 10).unwrap(), [[Some("hello".to_string())]]);
        let stats = e.background_stats(&path).unwrap().unwrap();
        assert_eq!(stats.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["note"], "statistics of the sheet shown");
        assert_eq!(e.value_counts(&path, "note", 10).unwrap(), [(Some("hello".to_string()), 1)]);
        assert_eq!(e.view(&path, Some("note = 'hello'"), None).unwrap().row_count, 1);
        // What is loaded for agents and matches is the workbook as saved, its first sheet.
        let conn = offline_connection().unwrap();
        crate::rows::load(&conn, "t", &path).unwrap();
        assert_eq!(describe(&conn, "t").unwrap().len(), 3);

        crate::meta::excel::choose(&path, "firms");
        e.read_again(&path);
        let info = e.open_held(&path).unwrap();
        assert_eq!(info.row_count, 4);
        assert_eq!(e.background_stats(&path).unwrap().unwrap().len(), 3);
        assert_eq!(e.view(&path, Some("ret > 0.015"), None).unwrap().row_count, 2);
        e.close(&path).unwrap();
    }
}
