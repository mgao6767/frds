//! The index: every file in the folders of the user's projects, what is in
//! it, and a full-text index over all of it.
//!
//! The index can always be rebuilt from the files, so it lives in local app
//! data and is recreated when its schema changes. Everything is keyed by a
//! file id; the full-text row of a file has the same id.

mod graph;
mod search;
mod columns;
mod definitions;

pub use graph::{DatasetLinks, GraphEdge, GraphNode, NodeKind, ProjectGraph, ScriptLinks, UnresolvedVar};
pub use columns::ColumnLineage;
pub use definitions::DefSite;
pub use search::{Duplicates, SearchResult, VariableUse};

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;

use crate::error::{Error, Result};
use crate::files::{self, Kind};
use crate::links::{self, FileRef, Language};
use crate::meta::{self, DataMeta, Variable};
use crate::settings::Settings;
use crate::t;

/// Bump when the schema changes; an older index is then rebuilt from scratch.
/// 9: what scripts read and write is worked out across each folder (`links::project`).
/// 10: a paper's title passes over typesetting stamps and garbled cover pages, and its year is the one it
/// was published (`papers::read`).
/// 11: the words of Word documents are searchable (`docx::text`).
/// 12: bulk folders (`BULK_FILES`) are listed by name, their contents read when asked.
/// 14: Quarto and R Markdown documents are code, and a notebook's cells are read in their own languages
/// (`links::parts`).
/// 15: a .json file is text, not a dataset (JSON Lines still are).
const VERSION: i64 = 15;

const SCHEMA: &str = "
PRAGMA journal_mode = WAL;
PRAGMA journal_size_limit = 67108864;
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS folders (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    available INTEGER NOT NULL DEFAULT 1,
    scanned INTEGER
);
CREATE TABLE IF NOT EXISTS bulk (
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    ext TEXT NOT NULL,
    files INTEGER NOT NULL,
    indexed INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    ext TEXT NOT NULL,
    kind TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime INTEGER NOT NULL,
    cloud INTEGER NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS files_folder ON files(folder_id, kind);
CREATE INDEX IF NOT EXISTS files_name ON files(name);
CREATE TABLE IF NOT EXISTS datasets (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    format TEXT,
    nrows INTEGER,
    label TEXT
);
CREATE TABLE IF NOT EXISTS variables (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    name TEXT NOT NULL,
    name_lc TEXT NOT NULL,
    label TEXT,
    dtype TEXT
);
CREATE INDEX IF NOT EXISTS variables_name ON variables(name_lc);
CREATE INDEX IF NOT EXISTS variables_file ON variables(file_id);
CREATE TABLE IF NOT EXISTS refs (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    access TEXT NOT NULL,
    line INTEGER NOT NULL,
    target TEXT NOT NULL,
    base TEXT,
    partial INTEGER NOT NULL,
    name_key TEXT NOT NULL,
    -- Why a path's unknown part was taken to be what it was: `agree:3`, `columns:5`, `only`.
    note TEXT
);
CREATE INDEX IF NOT EXISTS refs_name ON refs(name_key);
CREATE INDEX IF NOT EXISTS refs_file ON refs(file_id);
CREATE TABLE IF NOT EXISTS papers (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    title TEXT,
    authors TEXT,
    journal TEXT,
    year INTEGER,
    doi TEXT,
    pages INTEGER
);
CREATE TABLE IF NOT EXISTS defs (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    name_lc TEXT NOT NULL,
    kind TEXT NOT NULL,
    line INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS defs_name ON defs(name_lc);
CREATE INDEX IF NOT EXISTS defs_file ON defs(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(
    name, vars, body, note, parts, comments,
    tokenize = \"porter unicode61 tokenchars '_'\"
);
";

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Summary {
    pub files: u64,
    pub datasets: u64,
    pub variables: u64,
    pub scripts: u64,
    pub papers: u64,
    pub texts: u64,
    pub links: u64,
    pub cloud: u64,
    /// Folders that could not be read last time, e.g. an unplugged drive.
    pub unavailable: Vec<String>,    /// Folders of thousands of texts, listed by name unless asked for their contents.
    pub bulk: Vec<BulkFolder>,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScanResult {
    pub updated: u64,
    pub removed: u64,
    pub failed: u64,
    pub available: bool,
}

/// A PDF as indexed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pdf {
    pub path: String,
    pub size: i64,
    pub mtime: i64,
    pub cloud: bool,
    pub title: Option<String>,
    pub authors: Option<String>,
    pub journal: Option<String>,
    pub year: Option<i64>,
    pub doi: Option<String>,
}

/// A dataset as indexed.
#[derive(Debug, Clone)]
pub struct DataFile {
    /// The project folder it is in, by its number in the index.
    pub folder: i64,
    pub path: String,
    pub size: u64,
    pub cloud: bool,
    pub rows: Option<u64>,
    pub columns: Vec<String>,
}

/// The folders a query covers: one project's folders, as (id, path).
#[derive(Debug, Clone, Default)]
pub struct Scope {
    pub folders: Vec<(i64, PathBuf)>,
    /// Path variables set for the project, as (name, value).
    pub vars: Vec<(String, String)>,
}

impl Scope {
    /// `(1,2,3)` for SQL; ids are integers from the index.
    fn ids(&self) -> String {
        let ids: Vec<String> = self.folders.iter().map(|f| f.0.to_string()).collect();
        format!("({})", if ids.is_empty() { "-1".to_string() } else { ids.join(",") })
    }

    fn root_of(&self, folder: i64) -> Option<&Path> {
        self.folders.iter().find(|f| f.0 == folder).map(|f| f.1.as_path())
    }

    fn contains(&self, path: &Path) -> bool {
        self.folders.iter().any(|f| links::normalize(path).starts_with(&f.1))
    }

    /// Whether frds may look for `path` on disk. A network share is looked
    /// at only when a project folder or a path variable the user set is on
    /// it: otherwise a script naming `\\host\share` would make Windows
    /// contact that computer and offer it this user's sign-in.
    pub fn may_look_at(&self, path: &Path) -> bool {
        !links::on_network(path)
            || self.folders.iter().any(|f| links::is_under(path, &f.1))
            || self.vars.iter().any(|(_, v)| links::is_under(path, Path::new(v)))
    }

    pub fn paths(&self) -> Vec<String> {
        self.folders.iter().map(|f| f.1.to_string_lossy().into_owned()).collect()
    }
}

pub struct Index {
    pub(crate) db: Mutex<Connection>,
}

impl From<rusqlite::Error> for Error {
    fn from(e: rusqlite::Error) -> Self {
        Error::Other(format!("index: {e}"))
    }
}

/// When a file last changed, in ms since 1970; 0 where the file system does not say.
pub(crate) fn mtime_ms(m: &std::fs::Metadata) -> i64 {
    m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_millis() as i64).unwrap_or(0)
}

/// A file on the Timeline: its kind as `kind_name` gives it, and when it last changed, in ms.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TimedFile {
    pub path: String,
    pub kind: String,
    pub size: i64,
    pub mtime: i64,
    /// Its role (raw data, script…), filled in by the `timeline` command.
    pub role: Option<crate::roles::FileRole>,
}

/// A file as the side bar's Roles view starts from it: in a bulk folder or not.
#[derive(Debug, Clone, PartialEq)]
pub struct RoleSource {
    pub path: String,
    pub kind: String,
    pub size: i64,
    pub mtime: i64,
    pub bulk: bool,
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Dir => "dir",
        Kind::Data => "data",
        Kind::Code => "code",
        Kind::Paper => "paper",
        Kind::Text => "text",
        Kind::Other => "other",
    }
}

/// Text for the name column: the name as written and split into words, so
/// that `funda_clean.dta` is found by `funda_clean`, `funda` and `clean`.
fn words_of(s: &str) -> String {
    let split = s.replace(['_', '.', '-', '/', '\\'], " ");
    format!("{s} {split}")
}

/// A file found on disk.
struct Found {
    path: PathBuf,
    name: String,
    kind: Kind,
    size: u64,
    mtime: i64,
    cloud: bool,
}

/// Every file under `root`, skipping folders the settings exclude and
/// `nested` folders, which are indexed on their own.
fn walk(root: &Path, settings: &Settings, nested: &[PathBuf]) -> Vec<Found> {
    // Folders the cloud keeps as names alone are listed (their names, not their files' contents, are fetched).
    crate::cloud::fetching(|| walk_here(root, settings, nested))
}

fn walk_here(root: &Path, settings: &Settings, nested: &[PathBuf]) -> Vec<Found> {
    walkdir::WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| {
            e.depth() == 0
                || !(e.file_type().is_dir()
                    && (settings.skips(&e.file_name().to_string_lossy()) || nested.iter().any(|n| e.path() == n)))
        })
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .filter_map(|e| {
            // Metadata from the directory listing: this never opens the file.
            let m = e.metadata().ok()?;
            let raw = e.file_name().to_string_lossy().into_owned();
            let (name, path, stub) = match crate::cloud::icloud_stub(e.path()) {
                Some(real) => (real.clone(), e.path().with_file_name(&real), true),
                None => (raw.clone(), e.path().to_path_buf(), false),
            };
            if !stub && !settings.show_hidden_files && name.starts_with('.') {
                return None;
            }
            Some(Found {
                kind: files::kind_of_name(&path),
                cloud: stub || crate::cloud::entry_online_only(e.path(), &m),
                size: m.len(),
                mtime: mtime_ms(&m),
                name,
                path,
            })
        })
        .collect()
}

/// A folder holding this many files of one kind, and little else, is a bulk folder (a
/// corpus of announcements, one text per filing): its files are listed by name, and
/// their contents read only when asked (`Settings::bulk_indexed`).
pub const BULK_FILES: usize = 2000;

/// A bulk folder found in a scan.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BulkFolder {
    pub path: String,
    /// The kind of file, by extension.
    pub ext: String,
    pub files: u64,
    /// Their contents are read, as asked.
    pub indexed: bool,
}

/// Whether a file's contents are what a bulk folder is made of: texts, papers, documents.
fn bulky(f: &Found) -> bool {
    matches!(f.kind, Kind::Text | Kind::Paper) || (f.kind == Kind::Other && crate::docx::is_word(&f.path))
}

fn ext_of(p: &Path) -> String {
    p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

/// The bulk folders under `root`: for each kind of file, the deepest folders holding at
/// least `BULK_FILES` of them that are nine in ten of all their files.
fn bulk_folders(root: &Path, found: &[Found]) -> Vec<(PathBuf, String, usize)> {
    let mut all: HashMap<&Path, usize> = HashMap::new();
    let mut kind: HashMap<(&Path, String), usize> = HashMap::new();
    for f in found {
        let ext = bulky(f).then(|| ext_of(&f.path));
        for dir in f.path.ancestors().skip(1).take_while(|d| d.starts_with(root)) {
            *all.entry(dir).or_default() += 1;
            if let Some(e) = &ext {
                *kind.entry((dir, e.clone())).or_default() += 1;
            }
        }
    }
    let candidates: Vec<(&Path, &String, usize)> = kind
        .iter()
        .filter(|((d, _), n)| **n >= BULK_FILES && **n * 10 >= all[d] * 9)
        .map(|((d, e), n)| (*d, e, *n))
        .collect();
    let mut out: Vec<(PathBuf, String, usize)> = candidates
        .iter()
        .filter(|(d, e, _)| !candidates.iter().any(|(d2, e2, _)| e2 == e && d2 != d && d2.starts_with(d)))
        .map(|(d, e, n)| (d.to_path_buf(), (*e).clone(), *n))
        .collect();
    out.sort();
    out
}

/// A path as the index compares paths (`graph::path_key`).
pub fn path_key_of(p: &str) -> String {
    graph::path_key(Path::new(p))
}

/// What was read from one file.
#[derive(Default)]
struct Content {
    dataset: Option<std::result::Result<DataMeta, String>>,
    refs: Vec<FileRef>,
    paper: Option<crate::papers::Paper>,
    vars_text: String,
    /// Searchable text; for scripts, the code with comments blanked out.
    body: String,
    /// A script's comments, at the same places in the text as in the file.
    comments: String,
    defs: Vec<crate::syntax::Def>,
    error: Option<String>,
}

/// The language syntax reads for code links read in a language (SAS has none of its own).
fn syntax_lang(l: Language) -> Option<crate::syntax::Lang> {
    use crate::syntax::Lang;
    Some(match l {
        Language::Stata => Lang::Stata,
        Language::Python => Lang::Python,
        Language::R => Lang::R,
        Language::Sql => Lang::Sql,
        Language::Julia => Lang::Julia,
        _ => return None,
    })
}

/// A file whose reader panics (a file no reader expected) is listed as unreadable; the rest of its folder is still read.
fn read_guarded(f: &Found, settings: &Settings, machine: Option<&links::Machine>, duck: Option<&duckdb::Connection>) -> Content {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read_content(f, settings, machine, duck)))
        .unwrap_or_else(|_| Content { error: Some(t!("error.unreadable")), ..Default::default() })
}

/// `duck` reads datasets; without it (files read on many threads, never datasets) they are listed by name.
fn read_content(f: &Found, settings: &Settings, machine: Option<&links::Machine>, duck: Option<&duckdb::Connection>) -> Content {
    let mut c = Content::default();
    // Never read a cloud-only file while indexing: that would download it.
    if f.cloud {
        return c;
    }
    let small = links::readable_size(&f.path, f.size, settings.max_index_mb as u64 * 1024 * 1024);
    let read_text = |p: &Path| -> std::result::Result<String, String> {
        std::fs::read(p).map(|b| String::from_utf8_lossy(&b).into_owned()).map_err(|e| e.to_string())
    };
    match f.kind {
        // Listed by name only: their variables cannot be read without
        // reading the whole file.
        Kind::Data if meta::reads_whole(&f.path) && f.size >= settings.large_file_mb.saturating_mul(1 << 20) => {}
        Kind::Data if duck.is_some() => {
            // Headers only; they are small even for large files.
            let r = meta::read(&f.path, duck.unwrap()).map_err(|e| e.to_string());
            if let Ok(m) = &r {
                c.vars_text = m
                    .variables
                    .iter()
                    .map(|v| format!("{} {}", words_of(&v.name), v.label.clone().unwrap_or_default()))
                    .collect::<Vec<_>>()
                    .join(" ");
            }
            if let Err(e) = &r {
                c.error = Some(e.clone());
            }
            c.dataset = Some(r);
        }
        Kind::Code if small => match read_text(&f.path) {
            Ok(src) => {
                let lang = links::language_of(&f.path);
                // A notebook or a Quarto document is read once, into each language's code.
                let split = lang.and_then(|l| links::split(l, &src));
                if let Some(lang) = lang {
                    c.refs = match &split {
                        Some(parts) => links::extract_parts(parts, machine),
                        None => links::extract_on(lang, &src, machine),
                    };
                    // What a document makes of itself: a LaTeX document's PDF, a Quarto document's page.
                    c.refs.extend(links::made_by(lang, &f.path, &src));
                }
                // A notebook is read as its kernel's language; a Quarto document's words are kept whole.
                let syntax = match &split {
                    Some(parts) => parts.main.and_then(syntax_lang),
                    None => crate::syntax::lang_of(&f.path),
                };
                let code = match split {
                    Some(parts) => parts.shown,
                    // Not a notebook's JSON: no code is read from it.
                    None if lang == Some(Language::Notebook) => String::new(),
                    None => src,
                };
                match syntax {
                    Some(l) => {
                        let reading = crate::syntax::read(l, &code);
                        c.defs = reading.defs;
                        if settings.index_contents {
                            (c.body, c.comments) = crate::syntax::split_comments(&code, &reading.comments);
                        }
                    }
                    None if settings.index_contents => c.body = code,
                    None => {}
                }
            }
            Err(e) => c.error = Some(e),
        },
        Kind::Paper if small && settings.index_contents => match crate::papers::read(&f.path) {
            Ok(p) => {
                c.body = [p.title.clone().unwrap_or_default(), p.authors.join(" "), p.journal.clone().unwrap_or_default(), p.doi.clone().unwrap_or_default(), p.excerpt.clone()].join("\n");
                c.paper = Some(p);
            }
            Err(e) => c.error = Some(e.to_string()),
        },
        Kind::Text if small && settings.index_contents => match read_text(&f.path) {
            Ok(t) => c.body = t,
            Err(e) => c.error = Some(e),
        },
        // Drafts in Word: their words, as the document now reads.
        Kind::Other if small && settings.index_contents && crate::docx::is_word(&f.path) => match crate::docx::text(&f.path) {
            Ok(t) => c.body = t,
            Err(e) => c.error = Some(e),
        },
        _ => {}
    }
    c
}

impl Index {
    pub fn open(file: &Path) -> Result<Index> {
        if let Some(dir) = file.parent() {
            crate::own::create_dir_all(dir)?;
        }
        let db = Connection::open(crate::own::check(file)?)?;
        // A file that is not a database (damaged, or cut short by a full disk) reads as no version.
        let version: Option<i64> = db.query_row("PRAGMA user_version", [], |r| r.get(0)).ok();
        if version != Some(VERSION) {
            // The index is a cache: start again rather than migrate or repair.
            drop(db);
            for suffix in ["", "-wal", "-shm"] {
                let _ = crate::own::remove_file(format!("{}{suffix}", file.display()));
            }
            return Self::init(Connection::open(crate::own::check(file)?)?);
        }
        Self::init(db)
    }

    #[cfg(test)]
    pub fn in_memory() -> Index {
        Self::init(Connection::open_in_memory().unwrap()).unwrap()
    }

    fn init(db: Connection) -> Result<Index> {
        db.execute_batch(SCHEMA)?;
        db.execute_batch(&format!("PRAGMA user_version = {VERSION}"))?;
        Ok(Index { db: Mutex::new(db) })
    }

    /// Fold the write-ahead log back into the index and cut it short, so that a big scan does not
    /// leave hundreds of megabytes for the next start to read.
    pub fn checkpoint(&self) {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = db.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)");
    }

    /// The folder rows for `paths`, created when new.
    pub fn scope(&self, paths: &[String]) -> Result<Scope> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut folders = Vec::new();
        for p in paths {
            db.execute("INSERT OR IGNORE INTO folders (path) VALUES (?1)", [p])?;
            let id: i64 = db.query_row("SELECT id FROM folders WHERE path = ?1", [p], |r| r.get(0))?;
            folders.push((id, PathBuf::from(p)));
        }
        Ok(Scope { folders, vars: Vec::new() })
    }

    /// Forget folders no project uses any more.
    pub fn prune(&self, keep: &[String]) -> Result<u64> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT id, path FROM folders")?;
        let all: Vec<(i64, String)> = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<std::result::Result<_, _>>()?;
        let mut removed = 0;
        for (id, path) in all {
            if !keep.contains(&path) {
                db.execute("DELETE FROM docs WHERE rowid IN (SELECT id FROM files WHERE folder_id = ?1)", [id])?;
                db.execute("DELETE FROM folders WHERE id = ?1", [id])?;
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Bring one folder's files up to date. Only new and changed files are
    /// read. A folder that cannot be listed is marked unavailable and its
    /// files are kept.
    #[cfg(test)]
    pub fn scan(
        &self,
        folder: (i64, &Path),
        settings: &Settings,
        note_of: &dyn Fn(&str) -> String,
        progress: impl FnMut(u64, u64),
    ) -> Result<ScanResult> {
        self.scan_with(folder, settings, note_of, progress, &mut || {})
    }

    /// `scan`, calling `linked` as soon as what scripts read and write is
    /// worked out, which comes before the folder's other files are read: in a
    /// project with a hundred thousand text files, lineage is there in
    /// seconds, not after all of them.
    pub fn scan_with(
        &self,
        folder: (i64, &Path),
        settings: &Settings,
        note_of: &dyn Fn(&str) -> String,
        mut progress: impl FnMut(u64, u64),
        linked: &mut dyn FnMut(),
    ) -> Result<ScanResult> {
        let (folder_id, root) = folder;
        let mut result = ScanResult::default();
        if crate::cloud::read_dir(root).is_err() {
            self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("UPDATE folders SET available = 0 WHERE id = ?1", [folder_id])?;
            return Ok(result);
        }
        result.available = true;

        // Other indexed folders inside this one are scanned on their own.
        let nested: Vec<PathBuf> = {
            let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut stmt = db.prepare("SELECT path FROM folders WHERE id != ?1")?;
            let rows = stmt.query_map([folder_id], |r| r.get::<_, String>(0))?;
            rows.filter_map(|r| r.ok()).map(PathBuf::from).filter(|p| p.starts_with(root) && p != root).collect()
        };
        let found = walk(root, settings, &nested);

        let known: HashMap<String, (i64, u64, i64, bool)> = {
            let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut stmt = db.prepare("SELECT path, id, size, mtime, cloud FROM files WHERE folder_id = ?1")?;
            let rows = stmt.query_map([folder_id], |r| Ok((r.get::<_, String>(0)?, (r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        let seen: HashSet<String> = found.iter().map(|f| f.path.to_string_lossy().into_owned()).collect();
        let gone: Vec<i64> = known.iter().filter(|(p, _)| !seen.contains(*p)).map(|(_, v)| v.0).collect();
        if !gone.is_empty() {
            let mut db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let tx = db.transaction()?;
            for id in &gone {
                tx.execute("DELETE FROM docs WHERE rowid = ?1", [id])?;
                tx.execute("DELETE FROM files WHERE id = ?1", [id])?;
            }
            tx.commit()?;
            result.removed = gone.len() as u64;
        }

        let mut changed: Vec<&Found> = found
            .iter()
            .filter(|f| known.get(f.path.to_string_lossy().as_ref()).map(|k| (k.1, k.2, k.3)) != Some((f.size, f.mtime, f.cloud)))
            .collect();
        // Scripts first, then datasets: lineage needs them, and they are few beside the
        // texts, papers and other files a project can hold by the hundred thousand.
        changed.sort_by_key(|f| match f.kind {
            Kind::Code => 0,
            Kind::Data => 1,
            _ => 2,
        });
        let scripts = changed.iter().take_while(|f| f.kind == Kind::Code).count();
        let datasets = scripts + changed[scripts..].iter().take_while(|f| f.kind == Kind::Data).count();
        let total = changed.len() as u64;
        progress(0, total);
        let machine = settings.resolve_with_computer.then(links::Machine::current);
        let anything = !changed.is_empty() || result.removed > 0;
        // What scripts read and write depends on one another (a master do-file's globals, a
        // config module's paths) and on the files there are, all listed already, not on what the
        // other files say: worked out again for the whole folder when anything in it changed, as
        // soon as the scripts are read. Told then, and again once the datasets are in.
        let mut again = false;
        let mut step = |i: usize, this: &Self| -> Result<()> {
            if i == scripts && anything {
                again = this.link_pass(folder_id, root, &found, settings, machine.as_ref())?;
                linked();
            } else if i == datasets && datasets > scripts {
                // A guess wanted the columns of datasets just read: worked out again with them.
                if again {
                    this.link_pass(folder_id, root, &found, settings, machine.as_ref())?;
                }
                linked();
            }
            Ok(())
        };
        // Scripts, then dataset headers (each thread with its own DuckDB connection), read on
        // every core and stored a batch at a time; links are worked out between the two.
        use rayon::prelude::*;
        let mut done = 0usize;
        for (phase, range) in [(0, 0..scripts), (1, scripts..datasets)] {
            if phase == 1 {
                step(scripts, self)?;
            }
            for chunk in changed[range].chunks(256) {
                let items: Vec<(&Found, Content)> = chunk
                    .par_iter()
                    .map_init(
                        || if phase == 1 { crate::engine::offline_connection().ok() } else { None },
                        |duck, f| (*f, read_guarded(f, settings, machine.as_ref(), duck.as_ref())),
                    )
                    .collect();
                result.failed += items.iter().filter(|(_, c)| c.error.is_some()).count() as u64;
                self.store_all(folder_id, root, items, note_of)?;
                done += chunk.len();
                result.updated += chunk.len() as u64;
                progress(done as u64, total);
            }
        }
        if datasets > scripts {
            step(datasets, self)?;
        }

        // Bulk folders: their files listed by name, unless asked for their contents too.
        let bulk = bulk_folders(root, &found);
        let asked = |d: &Path| settings.bulk_indexed.iter().any(|b| graph::path_key(Path::new(b)) == graph::path_key(d));
        let skipped: Vec<(&PathBuf, &String)> = bulk.iter().filter(|(d, _, _)| !asked(d)).map(|(d, e, _)| (d, e)).collect();
        let skip = |f: &Found| bulky(f) && skipped.iter().any(|(d, e)| f.path.starts_with(d) && ext_of(&f.path) == **e);
        {
            let mut db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let tx = db.transaction()?;
            tx.execute("DELETE FROM bulk WHERE folder_id = ?1", [folder_id])?;
            for (d, e, n) in &bulk {
                tx.execute(
                    "INSERT INTO bulk (folder_id, path, ext, files, indexed) VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![folder_id, d.to_string_lossy(), e, *n as u64, asked(d)],
                )?;
            }
            tx.commit()?;
        }

        // The rest (texts, papers, documents), read on every core and stored a batch at a time.
        for chunk in changed[datasets..].chunks(256) {
            let items: Vec<(&Found, Content)> = chunk
                .par_iter()
                .map(|f| (*f, if skip(f) { Content::default() } else { read_guarded(f, settings, machine.as_ref(), None) }))
                .collect();
            result.failed += items.iter().filter(|(_, c)| c.error.is_some()).count() as u64;
            self.store_all(folder_id, root, items, note_of)?;
            done += chunk.len();
            result.updated += chunk.len() as u64;
            progress(done as u64, total);
        }
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute(
            "UPDATE folders SET available = 1, scanned = strftime('%s','now') WHERE id = ?1",
            [folder_id],
        )?;
        Ok(result)
    }

    /// The files every script in a folder reads and writes, worked out across the folder (see
    /// `links::project`), in place of what each script said on its own. Files only in the cloud,
    /// and scripts over the size read for the index, are not read.
    /// Whether a guess wanted the columns of datasets not read yet: worth doing again once they are.
    fn link_pass(&self, folder_id: i64, root: &Path, found: &[Found], settings: &Settings, machine: Option<&links::Machine>) -> Result<bool> {
        let most = settings.max_index_mb as u64 * 1024 * 1024;
        let readable: HashSet<String> = found.iter().filter(|f| matches!(f.kind, Kind::Code) && !f.cloud && links::readable_size(&f.path, f.size, most)).map(|f| graph::path_key(&f.path)).collect();
        let files: Vec<PathBuf> = found.iter().map(|f| f.path.clone()).collect();
        let read = |p: &Path| -> Option<String> {
            if !readable.contains(&graph::path_key(p)) {
                return None;
            }
            std::fs::read(p).ok().map(|b| String::from_utf8_lossy(&b).into_owned())
        };
        // The columns of the datasets read so far, to tell apart datasets of one name.
        let mut columns: HashMap<String, Vec<String>> = HashMap::new();
        {
            let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut stmt = db.prepare("SELECT f.path, v.name FROM variables v JOIN files f ON f.id = v.file_id WHERE f.folder_id = ?1")?;
            let rows = stmt.query_map([folder_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            for row in rows {
                let (path, name) = row?;
                columns.entry(graph::path_key(Path::new(&path))).or_default().push(name);
            }
        }
        let columns_of = |p: &Path| columns.get(&graph::path_key(p)).cloned();
        let project = links::project::Project::new(root, &files, &read).with_columns(&columns_of);
        let (resolved, notes) = links::project::resolve_noted(&project, machine);
        let mut db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = db.transaction()?;
        for (path, refs) in resolved {
            let key = path.to_string_lossy();
            let Some(id) = tx.query_row("SELECT id FROM files WHERE path = ?1 AND folder_id = ?2", params![key, folder_id], |r| r.get::<_, i64>(0)).optional()? else {
                continue;
            };
            tx.execute("DELETE FROM refs WHERE file_id = ?1", [id])?;
            let mut stmt = tx.prepare("INSERT INTO refs (file_id, access, line, target, base, partial, name_key, note) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)")?;
            for r in &refs {
                let note = notes.get(&(path.clone(), r.line, r.target.clone()));
                stmt.execute(params![id, r.access.as_str(), r.line, r.target, r.base, r.partial, links::file_name_key(&r.target), note])?;
            }
        }
        tx.commit()?;
        Ok(project.wanted_columns.get())
    }

    /// Many files in one transaction: a folder of texts is stored as fast as it is read.
    fn store_all(&self, folder_id: i64, root: &Path, items: Vec<(&Found, Content)>, note_of: &dyn Fn(&str) -> String) -> Result<()> {
        let mut db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = db.transaction()?;
        for (f, c) in items {
            Self::store_in(&tx, folder_id, root, f, c, &note_of(&f.path.to_string_lossy()))?;
        }
        tx.commit()?;
        Ok(())
    }

    fn store_in(tx: &rusqlite::Transaction, folder_id: i64, root: &Path, f: &Found, c: Content, note: &str) -> Result<()> {
        let path = f.path.to_string_lossy();
        let ext = f.path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let old: Option<i64> = tx.query_row("SELECT id FROM files WHERE path = ?1", [&path], |r| r.get(0)).optional()?;
        if let Some(id) = old {
            tx.execute("DELETE FROM docs WHERE rowid = ?1", [id])?;
            tx.execute("DELETE FROM files WHERE id = ?1", [id])?;
        }
        tx.execute(
            "INSERT INTO files (folder_id, path, name, ext, kind, size, mtime, cloud, error) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![folder_id, path, f.name, ext, kind_name(f.kind), f.size, f.mtime, f.cloud, c.error],
        )?;
        let id = tx.last_insert_rowid();
        if let Some(Ok(m)) = &c.dataset {
            tx.execute("INSERT INTO datasets (file_id, format, nrows, label) VALUES (?1, ?2, ?3, ?4)", params![id, m.format, m.rows, m.label])?;
            let mut stmt = tx.prepare("INSERT INTO variables (file_id, position, name, name_lc, label, dtype) VALUES (?1, ?2, ?3, ?4, ?5, ?6)")?;
            for (i, v) in m.variables.iter().enumerate() {
                stmt.execute(params![id, i, v.name, v.name.to_lowercase(), v.label, v.dtype])?;
            }
        } else if matches!(c.dataset, Some(Err(_))) {
            tx.execute("INSERT INTO datasets (file_id) VALUES (?1)", [id])?;
        }
        {
            let mut stmt = tx.prepare(
                "INSERT INTO refs (file_id, access, line, target, base, partial, name_key) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for r in &c.refs {
                stmt.execute(params![id, r.access.as_str(), r.line, r.target, r.base, r.partial, links::file_name_key(&r.target)])?;
            }
        }
        if let Some(p) = &c.paper {
            tx.execute(
                "INSERT INTO papers (file_id, title, authors, journal, year, doi, pages) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![id, p.title, p.authors.join("; "), p.journal, p.year, p.doi, p.pages],
            )?;
        }
        let rel = f.path.strip_prefix(root).unwrap_or(&f.path).to_string_lossy().into_owned();
        {
            let mut stmt = tx.prepare("INSERT INTO defs (file_id, name, name_lc, kind, line) VALUES (?1, ?2, ?3, ?4, ?5)")?;
            for d in &c.defs {
                stmt.execute(params![id, d.name, d.name.to_lowercase(), d.kind.as_str(), d.line])?;
            }
        }
        let parts = search::parts_of(&format!("{rel}\n{}\n{}", c.vars_text, c.body));
        tx.execute(
            "INSERT INTO docs (rowid, name, vars, body, note, parts, comments) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![id, words_of(&rel), c.vars_text, c.body, note, parts, c.comments],
        )?;
        Ok(())
    }

    /// Forget the files under `dir`, so the next scan reads them again (a bulk folder whose
    /// contents are now asked for, or no longer).
    pub fn forget_under(&self, dir: &Path) -> Result<()> {
        // Only what is inside the folder: not a neighbour whose name starts the same, and `_` and `%` in a name as themselves.
        let dir = dir.to_string_lossy();
        let inside = dir.trim_end_matches(['\\', '/']).replace('^', "^^").replace('%', "^%").replace('_', "^_");
        let key = format!("{inside}{}%", std::path::MAIN_SEPARATOR);
        let mut db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = db.transaction()?;
        tx.execute("DELETE FROM docs WHERE rowid IN (SELECT id FROM files WHERE path LIKE ?1 ESCAPE '^')", [&key])?;
        tx.execute("DELETE FROM files WHERE path LIKE ?1 ESCAPE '^'", [&key])?;
        tx.commit()?;
        Ok(())
    }

    /// Keep a file's note searchable after it changes.
    pub fn set_note_text(&self, path: &str, note: &str) -> Result<()> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(id) = db.query_row("SELECT id FROM files WHERE path = ?1", [path], |r| r.get::<_, i64>(0)).optional()? {
            let (name, vars, body, parts, comments): (String, String, String, String, String) = db.query_row(
                "SELECT name, vars, body, parts, comments FROM docs WHERE rowid = ?1",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )?;
            db.execute("DELETE FROM docs WHERE rowid = ?1", [id])?;
            db.execute(
                "INSERT INTO docs (rowid, name, vars, body, note, parts, comments) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![id, name, vars, body, note, parts, comments],
            )?;
        }
        Ok(())
    }

    pub fn summary(&self, scope: &Scope) -> Result<Summary> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ids = scope.ids();
        let count = |sql: String| db.query_row(&sql, [], |r| r.get::<_, u64>(0));
        let by_kind = |k: &str| format!("SELECT count(*) FROM files WHERE folder_id IN {ids} AND kind = '{k}'");
        let mut s = Summary {
            files: count(format!("SELECT count(*) FROM files WHERE folder_id IN {ids}"))?,
            datasets: count(by_kind("data"))?,
            scripts: count(by_kind("code"))?,
            papers: count(by_kind("paper"))?,
            texts: count(by_kind("text"))?,
            variables: count(format!("SELECT count(*) FROM variables v JOIN files f ON f.id = v.file_id WHERE f.folder_id IN {ids}"))?,
            links: count(format!("SELECT count(*) FROM refs r JOIN files f ON f.id = r.file_id WHERE f.folder_id IN {ids}"))?,
            cloud: count(format!("SELECT count(*) FROM files WHERE folder_id IN {ids} AND cloud = 1"))?,
            unavailable: Vec::new(),
            bulk: Vec::new(),
        };
        let mut stmt = db.prepare(&format!("SELECT path FROM folders WHERE id IN {ids} AND available = 0"))?;
        s.unavailable = stmt.query_map([], |r| r.get(0))?.collect::<std::result::Result<_, _>>()?;
        let mut stmt = db.prepare(&format!("SELECT path, ext, files, indexed FROM bulk WHERE folder_id IN {ids} ORDER BY path"))?;
        s.bulk = stmt
            .query_map([], |r| Ok(BulkFolder { path: r.get(0)?, ext: r.get(1)?, files: r.get(2)?, indexed: r.get(3)? }))?
            .collect::<std::result::Result<_, _>>()?;
        Ok(s)
    }

    /// A dataset's variables as indexed, and why it could not be read, if so.
    pub fn dataset(&self, path: &Path) -> Result<Option<(DataMeta, Option<String>)>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let row = db
            .query_row(
                "SELECT f.id, d.format, d.nrows, d.label, f.error FROM files f JOIN datasets d ON d.file_id = f.id WHERE f.path = ?1",
                [path.to_string_lossy()],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, Option<u64>>(2)?, r.get::<_, Option<String>>(3)?, r.get::<_, Option<String>>(4)?)),
            )
            .optional()?;
        let Some((id, format, rows, label, error)) = row else { return Ok(None) };
        let mut stmt = db.prepare("SELECT name, label, dtype FROM variables WHERE file_id = ?1 ORDER BY position")?;
        let variables = stmt
            .query_map([id], |r| Ok(Variable { name: r.get(0)?, label: r.get(1)?, dtype: r.get(2)? }))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Some((DataMeta { format: format.unwrap_or_default(), rows, label, variables }, error)))
    }

    pub fn paper(&self, path: &Path) -> Result<Option<crate::papers::Paper>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(db
            .query_row(
                "SELECT p.title, p.authors, p.journal, p.year, p.doi, p.pages, d.body FROM files f
                 JOIN papers p ON p.file_id = f.id JOIN docs d ON d.rowid = f.id WHERE f.path = ?1",
                [path.to_string_lossy()],
                |r| {
                    Ok(crate::papers::Paper {
                        title: r.get(0)?,
                        authors: r.get::<_, Option<String>>(1)?.map(|a| a.split("; ").filter(|s| !s.is_empty()).map(String::from).collect()).unwrap_or_default(),
                        journal: r.get(2)?,
                        year: r.get(3)?,
                        doi: r.get(4)?,
                        pages: r.get::<_, Option<u32>>(5)?.unwrap_or(0),
                        excerpt: r.get::<_, String>(6)?.lines().skip(4).collect::<Vec<_>>().join(" "),
                    })
                },
            )
            .optional()?)
    }

    /// Make the next scan read again the files that could not be read, so
    /// their messages are in the language now shown.
    pub fn mark_stale_errors(&self) -> Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("UPDATE files SET mtime = -1 WHERE error IS NOT NULL", [])?;
        Ok(())
    }

    /// Make the next scan read every file again, after a setting that
    /// changes what is read from them.
    pub fn mark_stale(&self) -> Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("UPDATE files SET mtime = -1", [])?;
        Ok(())
    }

    /// Whether every folder of the scope that can be reached has been scanned at least once.
    pub fn scanned(&self, scope: &Scope) -> Result<bool> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let waiting: i64 = db.query_row(&format!("SELECT COUNT(*) FROM folders WHERE id IN {} AND available = 1 AND scanned IS NULL", scope.ids()), [], |r| r.get(0))?;
        Ok(waiting == 0)
    }

    /// Every file the index lists in the scope's folders.
    pub fn file_paths(&self, scope: &Scope) -> Result<Vec<String>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare(&format!("SELECT path FROM files WHERE folder_id IN {}", scope.ids()))?;
        let rows = stmt.query_map([], |r| r.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// The project's files by when they last changed, newest first, for the Timeline: at most
    /// `most`, and none in bulk folders (thousands of texts or PDFs of one kind). Also how many
    /// were left out.
    pub fn timed_files(&self, scope: &Scope, most: usize) -> Result<(Vec<TimedFile>, u64)> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ids = scope.ids();
        let mut stmt = db.prepare(&format!("SELECT path FROM bulk WHERE folder_id IN {ids}"))?;
        let bulk: Vec<PathBuf> = stmt.query_map([], |r| r.get::<_, String>(0))?.filter_map(|p| p.ok().map(PathBuf::from)).collect();
        let mut stmt = db.prepare(&format!("SELECT path, kind, size, mtime FROM files WHERE folder_id IN {ids} AND kind != 'dir' ORDER BY mtime DESC"))?;
        let rows = stmt.query_map([], |r| Ok(TimedFile { path: r.get(0)?, kind: r.get(1)?, size: r.get(2)?, mtime: r.get(3)?, role: None }))?;
        let mut out = Vec::new();
        let mut left_out = 0;
        for f in rows {
            let f = f?;
            if out.len() >= most || bulk.iter().any(|b| Path::new(&f.path).starts_with(b)) {
                left_out += 1;
            } else {
                out.push(f);
            }
        }
        Ok((out, left_out))
    }

    /// Every file of the project but folders, however many, each marked when it is in a bulk folder.
    pub fn role_files(&self, scope: &Scope) -> Result<Vec<RoleSource>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ids = scope.ids();
        let mut stmt = db.prepare(&format!("SELECT path FROM bulk WHERE folder_id IN {ids}"))?;
        let bulk: Vec<PathBuf> = stmt.query_map([], |r| r.get::<_, String>(0))?.filter_map(|p| p.ok().map(PathBuf::from)).collect();
        let mut stmt = db.prepare(&format!("SELECT path, kind, size, mtime FROM files WHERE folder_id IN {ids} AND kind != 'dir'"))?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?, r.get::<_, i64>(3)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (path, kind, size, mtime) = row?;
            let bulk = !bulk.is_empty() && bulk.iter().any(|b| Path::new(&path).starts_with(b));
            out.push(RoleSource { path, kind, size, mtime, bulk });
        }
        Ok(out)
    }

    /// The project's datasets with the names of their columns, as indexed.
    pub fn data_files(&self, scope: &Scope) -> Result<Vec<DataFile>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare(&format!(
            "SELECT f.id, f.folder_id, f.path, f.size, f.cloud, d.nrows FROM files f LEFT JOIN datasets d ON d.file_id = f.id
             WHERE f.folder_id IN {} AND f.kind = 'data' ORDER BY f.path",
            scope.ids()
        ))?;
        let mut at = HashMap::new();
        let mut out: Vec<DataFile> = Vec::new();
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, i64>(0)?, DataFile { folder: r.get(1)?, path: r.get(2)?, size: r.get(3)?, cloud: r.get(4)?, rows: r.get(5)?, columns: Vec::new() }))
        })?;
        for row in rows {
            let (id, f) = row?;
            at.insert(id, out.len());
            out.push(f);
        }
        let mut stmt = db.prepare(&format!(
            "SELECT v.file_id, v.name FROM variables v JOIN files f ON f.id = v.file_id WHERE f.folder_id IN {} AND f.kind = 'data' ORDER BY v.file_id, v.position",
            scope.ids()
        ))?;
        for row in stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))? {
            let (id, name) = row?;
            if let Some(&i) = at.get(&id) {
                out[i].columns.push(name);
            }
        }
        Ok(out)
    }

    /// The project's PDFs, with what their metadata says (for frds Pro's Literature).
    pub fn pdfs(&self, scope: &Scope) -> Result<Vec<Pdf>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare(&format!(
            "SELECT f.path, f.size, f.mtime, f.cloud, p.title, p.authors, p.journal, p.year, p.doi FROM files f LEFT JOIN papers p ON p.file_id = f.id
             WHERE f.folder_id IN {} AND f.ext = 'pdf'",
            scope.ids()
        ))?;
        let rows = stmt.query_map([], |r| {
            Ok(Pdf { path: r.get(0)?, size: r.get(1)?, mtime: r.get(2)?, cloud: r.get(3)?, title: r.get(4)?, authors: r.get(5)?, journal: r.get(6)?, year: r.get(7)?, doi: r.get(8)? })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Whether the index lists a file as cloud-only.
    #[cfg(all(test, windows))]
    pub fn is_cloud(&self, path: &Path) -> Result<bool> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(db
            .query_row("SELECT cloud FROM files WHERE path = ?1", [path.to_string_lossy()], |r| r.get::<_, bool>(0))
            .optional()?
            .unwrap_or(false))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The index is a cache: a damaged file is started again, and frds still opens.
    #[test]
    fn a_damaged_index_is_made_again() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("index.sqlite");
        std::fs::write(&file, b"not a database, half written".repeat(200)).unwrap();
        let index = Index::open(&file).unwrap();
        assert_eq!(index.summary(&Scope { folders: vec![], vars: vec![] }).unwrap().files, 0);
    }

    /// What a scan writes is folded back into the index once it is idle: the log is left empty.
    #[test]
    fn a_checkpoint_leaves_the_log_empty() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("index.sqlite");
        let index = Index::open(&file).unwrap();
        index.scope(&(0..2000).map(|i| format!("/folder/{i}")).collect::<Vec<_>>()).unwrap();
        let wal = dir.path().join("index.sqlite-wal");
        assert!(std::fs::metadata(&wal).unwrap().len() > 0);
        index.checkpoint();
        assert_eq!(std::fs::metadata(&wal).unwrap().len(), 0);
    }

    pub fn write(root: &Path, rel: &str, text: &[u8]) -> PathBuf {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        p
    }

    /// Index every folder of `roots` with default settings.
    pub fn indexed(roots: &[&Path]) -> (Index, Scope) {
        let index = Index::in_memory();
        let paths: Vec<String> = roots.iter().map(|r| r.to_string_lossy().into_owned()).collect();
        let scope = index.scope(&paths).unwrap();
        for (id, p) in &scope.folders {
            index.scan((*id, p), &Settings::default(), &|_| String::new(), |_, _| {}).unwrap();
        }
        (index, scope)
    }

    pub fn rescan(index: &Index, scope: &Scope) -> Vec<ScanResult> {
        scope
            .folders
            .iter()
            .map(|(id, p)| index.scan((*id, p), &Settings::default(), &|_| String::new(), |_, _| {}).unwrap())
            .collect()
    }

    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        std::fs::copy(crate::meta::tests::fixture("funda_v118.dta"), {
            std::fs::create_dir_all(r.join("raw")).unwrap();
            r.join("raw").join("funda.dta")
        })
        .unwrap();
        write(r, "raw/msf.csv", b"permno,date,ret\n1,2020-01-31,0.1\n");
        write(r, "raw/broken.dta", b"not stata");
        write(r, "code/clean.py", b"import pandas as pd\npd.read_csv('raw/msf.csv')\n");
        write(r, "notes/meeting.md", b"# Notes\nUse winsorized returns.\n");
        write(r, "node_modules/x.csv", b"a\n1\n");
        write(r, ".git/y.csv", b"a\n1\n");
        write(r, "report.docx", b"binary");
        dir
    }

    #[test]
    fn indexes_every_kind_of_file() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        let s = index.summary(&scope).unwrap();
        assert_eq!((s.files, s.datasets, s.scripts, s.texts), (6, 3, 1, 1), "{s:?}");
        assert_eq!(s.variables, 7 + 3);
        assert_eq!(s.links, 1);
        let (m, err) = index.dataset(&dir.path().join("raw").join("broken.dta")).unwrap().unwrap();
        assert!(m.variables.is_empty() && err.unwrap().contains("Stata"));
    }

    /// Forgetting a folder forgets what is inside it, not a neighbour whose name starts the same or fits it as a pattern.
    #[test]
    fn forgetting_a_folder_leaves_its_neighbours() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        for f in ["te_ts/in.txt", "te_ts/deep/in.txt", "te_ts_old/out.txt", "teXts/out.txt", "te_ts.txt"] {
            write(r, f, b"words");
        }
        let index = Index::in_memory();
        let scope = index.scope(&[r.to_string_lossy().into_owned()]).unwrap();
        index.scan((scope.folders[0].0, scope.folders[0].1.as_path()), &Settings::default(), &|_| String::new(), |_, _| {}).unwrap();
        assert_eq!(index.summary(&scope).unwrap().texts, 5);
        index.forget_under(&scope.folders[0].1.join("te_ts")).unwrap();
        assert_eq!(index.summary(&scope).unwrap().texts, 3);
    }

    /// A folder of thousands of texts is listed by name, not read, unless asked; then read.
    #[test]
    fn bulk_folders_are_listed_by_name_until_asked() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        for i in 0..BULK_FILES {
            write(r, &format!("corpus/firm{}/{i:05}.txt", i % 7), b"announcement of drilling results");
        }
        write(r, "notes/plan.txt", b"remember the drilling programme");
        let index = Index::in_memory();
        let scope = index.scope(&[r.to_string_lossy().into_owned()]).unwrap();
        let folder = (scope.folders[0].0, scope.folders[0].1.as_path());
        let none = |_: &str| Vec::<String>::new();
        let names = |q: &str| index.search(&scope, q, &none, true, 50).unwrap().into_iter().map(|h| h.name).collect::<Vec<_>>();
        index.scan(folder, &Settings::default(), &|_| String::new(), |_, _| {}).unwrap();
        let s = index.summary(&scope).unwrap();
        assert_eq!(s.bulk.len(), 1, "{:?}", s.bulk);
        assert!(s.bulk[0].path.ends_with("corpus") && s.bulk[0].ext == "txt" && s.bulk[0].files == BULK_FILES as u64 && !s.bulk[0].indexed);
        assert_eq!(s.texts, BULK_FILES as u64 + 1, "listed");
        assert_eq!(names("drilling"), ["plan.txt"], "only the note's words, not the corpus's");
        assert_eq!(names("00042"), ["00042.txt"], "found by name");
        // The Timeline leaves them out, and counts them.
        let (timed, left_out) = index.timed_files(&scope, 10).unwrap();
        assert!(timed.len() == 1 && timed[0].path.ends_with("plan.txt") && timed[0].kind == "text" && timed[0].mtime > 0, "{timed:?}");
        assert_eq!(left_out, BULK_FILES as u64);
        // Asked for: read again, all of them.
        let asked = Settings { bulk_indexed: vec![s.bulk[0].path.clone()], ..Settings::default() };
        index.forget_under(Path::new(&s.bulk[0].path)).unwrap();
        index.scan(folder, &asked, &|_| String::new(), |_, _| {}).unwrap();
        assert!(index.summary(&scope).unwrap().bulk[0].indexed);
        assert!(index.search(&scope, "drilling", &none, true, 5000).unwrap().len() > BULK_FILES, "the corpus's words too");
    }

    /// A project with many text files (announcements, say) has its scripts read and linked
    /// first: lineage is there before the texts are read.
    #[test]
    fn lineage_comes_before_the_other_files() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        // Text files that sort before the scripts' folder, as data/ comes before scripts/.
        for i in 0..50 {
            write(r, &format!("a_texts/{i:03}.txt"), b"announcement");
        }
        write(r, "data/raw.csv", b"permno\n1\n");
        write(r, "scripts/paths.py", b"from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\nRAW = ROOT / 'data' / 'raw.csv'\n");
        write(r, "scripts/clean.py", b"from paths import RAW\nimport pandas as pd\npd.read_csv(RAW)\n");
        let index = Index::in_memory();
        let scope = index.scope(&[r.to_string_lossy().into_owned()]).unwrap();
        let mut seen = None;
        index
            .scan_with((scope.folders[0].0, scope.folders[0].1.as_path()), &Settings::default(), &|_| String::new(), |_, _| {}, &mut || {
                let s = index.summary(&scope).unwrap();
                let g = index.graph(&scope).unwrap();
                seen = Some((s.scripts, s.texts, g.orphans.len(), g.edges.len()));
            })
            .unwrap();
        let (scripts, texts, orphans, edges) = seen.expect("told when linked");
        assert_eq!((scripts, texts), (2, 0), "scripts read, texts not yet");
        assert_eq!(orphans, 0, "raw.csv is read by clean.py through paths.py");
        assert!(edges >= 1);
        assert_eq!(index.summary(&scope).unwrap().texts, 50, "and the texts after");
    }

    #[test]
    fn rescans_read_only_what_changed() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        assert_eq!(rescan(&index, &scope)[0].updated, 0);
        // Another size, so the change shows whatever the file system's clock.
        write(dir.path(), "raw/msf.csv", b"permno,prc\n1,2\n");
        std::fs::remove_file(dir.path().join("notes").join("meeting.md")).unwrap();
        let r = rescan(&index, &scope);
        assert_eq!((r[0].updated, r[0].removed), (1, 1));
        assert_eq!(index.summary(&scope).unwrap().texts, 0);
    }

    #[test]
    fn an_unreadable_folder_keeps_its_files() {
        let dir = project();
        let (index, _) = indexed(&[dir.path()]);
        let moved = dir.path().with_extension("away");
        std::fs::rename(dir.path(), &moved).unwrap();
        let scope = index.scope(&[dir.path().to_string_lossy().into_owned()]).unwrap();
        let r = rescan(&index, &scope);
        assert!(!r[0].available);
        let s = index.summary(&scope).unwrap();
        assert_eq!(s.files, 6, "nothing is purged while the folder is away");
        assert_eq!(s.unavailable.len(), 1);
        std::fs::rename(&moved, dir.path()).unwrap();
        assert!(rescan(&index, &scope)[0].available);
        assert!(index.summary(&scope).unwrap().unavailable.is_empty());
    }

    #[test]
    fn nested_folders_are_owned_by_the_deepest() {
        let dir = project();
        let outer = dir.path().to_path_buf();
        let inner = outer.join("raw");
        let (index, scope) = indexed(&[&inner, &outer]);
        let counts: Vec<u64> = scope.folders.iter().map(|f| index.summary(&Scope { folders: vec![f.clone()], vars: Vec::new() }).unwrap().files).collect();
        assert_eq!(counts, [3, 3], "raw's files belong to raw only");
        assert_eq!(index.summary(&scope).unwrap().files, 6);
        // Forgetting the inner folder removes only its files.
        assert_eq!(index.prune(&[outer.to_string_lossy().into_owned()]).unwrap(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn cloud_only_files_are_listed_but_not_read() {
        use std::os::windows::ffi::OsStrExt;
        let dir = project();
        let f = dir.path().join("raw").join("msf.csv");
        let wide: Vec<u16> = f.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        unsafe { windows_sys::Win32::Storage::FileSystem::SetFileAttributesW(wide.as_ptr(), 0x20 | 0x1000) };
        let (index, scope) = indexed(&[dir.path()]);
        let s = index.summary(&scope).unwrap();
        assert_eq!(s.cloud, 1);
        assert_eq!(s.variables, 7, "the cloud-only CSV's header was not read");
        assert!(index.is_cloud(&f).unwrap());
        unsafe { windows_sys::Win32::Storage::FileSystem::SetFileAttributesW(wide.as_ptr(), 0x20) };
        // Once downloaded, the next scan reads it.
        rescan(&index, &scope);
        assert_eq!(index.summary(&scope).unwrap().variables, 10);
    }
}
