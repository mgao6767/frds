//! The project index: every dataset under a folder and its variables, kept in
//! SQLite so that searches are instant and re-indexing only reads changed files.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;

use crate::error::{Error, Result};
use crate::links::{self, Access, FileRef, Language};
use crate::meta::{self, DataMeta, Variable};

const SCHEMA: &str = "
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    format TEXT,
    size INTEGER NOT NULL,
    mtime INTEGER NOT NULL,
    nrows INTEGER,
    label TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS variables (
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    name TEXT NOT NULL,
    name_lc TEXT NOT NULL,
    label TEXT,
    dtype TEXT
);
CREATE INDEX IF NOT EXISTS variables_name ON variables(name_lc);
CREATE INDEX IF NOT EXISTS variables_dataset ON variables(dataset_id);
CREATE TABLE IF NOT EXISTS scripts (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    mtime INTEGER NOT NULL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS refs (
    script_id INTEGER NOT NULL REFERENCES scripts(id) ON DELETE CASCADE,
    access TEXT NOT NULL,
    line INTEGER NOT NULL,
    target TEXT NOT NULL,
    base TEXT,
    partial INTEGER NOT NULL,
    name_key TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS refs_name ON refs(name_key);
CREATE INDEX IF NOT EXISTS refs_script ON refs(script_id);
";

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexSummary {
    pub datasets: u64,
    pub variables: u64,
    pub scripts: u64,
    pub links: u64,
    pub updated: u64,
    pub removed: u64,
    pub failed: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetHit {
    pub path: String,
    pub format: Option<String>,
    pub rows: Option<u64>,
    pub label: Option<String>,
    pub variable_count: u64,
    /// The variables that matched the query.
    pub matches: Vec<Variable>,
}

pub struct Index {
    db: Mutex<Connection>,
}

/// Folders that never hold project data worth indexing.
fn skip_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(name, "node_modules" | "__pycache__" | "venv" | "site-packages")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileKind {
    Dataset,
    Script(Language),
}

impl FileKind {
    fn of(path: &Path) -> Option<FileKind> {
        if meta::is_dataset(path) {
            Some(FileKind::Dataset)
        } else {
            links::language_of(path).map(FileKind::Script)
        }
    }
}

struct Found {
    path: PathBuf,
    kind: FileKind,
    size: u64,
    mtime: i64,
}

/// Every dataset and script under `root`, with size and modification time.
fn scan(root: &Path) -> Vec<Found> {
    walkdir::WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !(e.file_type().is_dir() && skip_dir(&e.file_name().to_string_lossy())))
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .filter_map(|e| {
            let kind = FileKind::of(e.path())?;
            let m = e.metadata().ok()?;
            let mtime = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_millis() as i64;
            Some(Found { path: e.into_path(), kind, size: m.len(), mtime })
        })
        .collect()
}

/// Scripts larger than this are not parsed.
const MAX_SCRIPT_BYTES: u64 = 8 << 20;

/// SQL condition selecting the paths that start with the prefix bound to `?1`.
const UNDER_ROOT: &str = "substr(path, 1, length(?1)) = ?1";

fn root_prefix(root: &Path) -> String {
    let mut s = root.to_string_lossy().into_owned();
    if !s.ends_with(std::path::MAIN_SEPARATOR) {
        s.push(std::path::MAIN_SEPARATOR);
    }
    s
}

impl Index {
    pub fn open(file: &Path) -> Result<Index> {
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let db = Connection::open(file)?;
        db.execute_batch(SCHEMA)?;
        Ok(Index { db: Mutex::new(db) })
    }

    #[cfg(test)]
    pub fn in_memory() -> Index {
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch(SCHEMA).unwrap();
        Index { db: Mutex::new(db) }
    }

    /// Bring the index for `root` up to date. `progress(done, total)` is called
    /// as changed files are read.
    pub fn update(&self, root: &Path, mut progress: impl FnMut(u64, u64)) -> Result<IndexSummary> {
        let prefix = root_prefix(root);
        let files = scan(root);
        let mut summary = IndexSummary::default();

        let mut known: HashMap<String, (u64, i64)> = HashMap::new();
        {
            let db = self.db.lock().unwrap();
            for table in ["datasets", "scripts"] {
                let mut stmt = db.prepare(&format!("SELECT path, size, mtime FROM {table} WHERE {UNDER_ROOT}"))?;
                let rows = stmt.query_map([&prefix], |r| Ok((r.get::<_, String>(0)?, (r.get(1)?, r.get(2)?))))?;
                for row in rows {
                    let (path, stamp) = row?;
                    known.insert(path, stamp);
                }
            }
        }

        let seen: HashSet<String> = files.iter().map(|f| f.path.to_string_lossy().into_owned()).collect();
        let gone: Vec<&String> = known.keys().filter(|p| !seen.contains(*p)).collect();
        if !gone.is_empty() {
            let mut db = self.db.lock().unwrap();
            let tx = db.transaction()?;
            for p in &gone {
                tx.execute("DELETE FROM datasets WHERE path = ?1", [p])?;
                tx.execute("DELETE FROM scripts WHERE path = ?1", [p])?;
            }
            tx.commit()?;
            summary.removed = gone.len() as u64;
        }

        let changed: Vec<Found> = files
            .into_iter()
            .filter(|f| known.get(f.path.to_string_lossy().as_ref()) != Some(&(f.size, f.mtime)))
            .collect();
        let total = changed.len() as u64;
        progress(0, total);
        let duck = crate::engine::offline_connection()?;
        for (i, f) in changed.iter().enumerate() {
            let ok = match f.kind {
                FileKind::Dataset => {
                    let result = meta::read(&f.path, &duck);
                    let ok = result.is_ok();
                    self.store(&f.path, f.size, f.mtime, result)?;
                    ok
                }
                FileKind::Script(lang) => self.store_script(&f.path, lang, f.size, f.mtime)?,
            };
            if !ok {
                summary.failed += 1;
            }
            summary.updated += 1;
            progress(i as u64 + 1, total);
        }

        let db = self.db.lock().unwrap();
        let count = |sql: &str| db.query_row(sql, [&prefix], |r| r.get::<_, u64>(0));
        summary.datasets = count(&format!("SELECT count(*) FROM datasets WHERE {UNDER_ROOT}"))?;
        summary.variables =
            count(&format!("SELECT count(*) FROM variables JOIN datasets ON id = dataset_id WHERE {UNDER_ROOT}"))?;
        summary.scripts = count(&format!("SELECT count(*) FROM scripts WHERE {UNDER_ROOT}"))?;
        summary.links = count(&format!("SELECT count(*) FROM refs JOIN scripts ON id = script_id WHERE {UNDER_ROOT}"))?;
        Ok(summary)
    }

    /// Parse a script and store the files it reads and writes. Returns whether
    /// the script could be read.
    fn store_script(&self, path: &Path, lang: Language, size: u64, mtime: i64) -> Result<bool> {
        let source = if size > MAX_SCRIPT_BYTES {
            Err(format!("larger than {} MB", MAX_SCRIPT_BYTES >> 20))
        } else {
            std::fs::read(path).map(|b| String::from_utf8_lossy(&b).into_owned()).map_err(|e| e.to_string())
        };
        let mut db = self.db.lock().unwrap();
        let tx = db.transaction()?;
        tx.execute("DELETE FROM scripts WHERE path = ?1", [path.to_string_lossy()])?;
        tx.execute(
            "INSERT INTO scripts (path, size, mtime, error) VALUES (?1, ?2, ?3, ?4)",
            params![path.to_string_lossy(), size, mtime, source.as_ref().err()],
        )?;
        let id = tx.last_insert_rowid();
        if let Ok(src) = &source {
            let mut stmt = tx.prepare(
                "INSERT INTO refs (script_id, access, line, target, base, partial, name_key)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for r in links::extract(lang, src) {
                stmt.execute(params![
                    id,
                    r.access.as_str(),
                    r.line,
                    r.target,
                    r.base,
                    r.partial,
                    links::file_name_key(&r.target)
                ])?;
            }
        }
        tx.commit()?;
        Ok(source.is_ok())
    }

    fn store(&self, path: &Path, size: u64, mtime: i64, result: Result<DataMeta>) -> Result<()> {
        let mut db = self.db.lock().unwrap();
        let tx = db.transaction()?;
        tx.execute("DELETE FROM datasets WHERE path = ?1", [path.to_string_lossy()])?;
        match result {
            Ok(m) => {
                tx.execute(
                    "INSERT INTO datasets (path, format, size, mtime, nrows, label) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![path.to_string_lossy(), m.format, size, mtime, m.rows, m.label],
                )?;
                let id = tx.last_insert_rowid();
                let mut stmt = tx.prepare(
                    "INSERT INTO variables (dataset_id, position, name, name_lc, label, dtype) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )?;
                for (i, v) in m.variables.iter().enumerate() {
                    stmt.execute(params![id, i, v.name, v.name.to_lowercase(), v.label, v.dtype])?;
                }
            }
            Err(e) => {
                tx.execute(
                    "INSERT INTO datasets (path, size, mtime, error) VALUES (?1, ?2, ?3, ?4)",
                    params![path.to_string_lossy(), size, mtime, e.to_string()],
                )?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Datasets under `root` that match every term in `query`.
    ///
    /// A term matches a variable whose name equals it (ignoring case), whose
    /// name fits it as a pattern when it contains `*` or `?`, or whose label
    /// contains it. Terms are separated by spaces or commas.
    pub fn search(&self, root: &Path, query: &str, limit: usize) -> Result<Vec<DatasetHit>> {
        let terms: Vec<String> = query
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|t| !t.is_empty())
            .map(|t| t.to_lowercase())
            .collect();
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let prefix = root_prefix(root);
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare(
            "SELECT d.id, v.name, v.label, v.dtype FROM variables v JOIN datasets d ON d.id = v.dataset_id
             WHERE substr(d.path, 1, length(?1)) = ?1
               AND (v.name_lc = ?2
                    OR (instr(?2, '*') + instr(?2, '?') > 0 AND v.name_lc GLOB ?2)
                    OR instr(lower(coalesce(v.label, '')), ?2) > 0)
             ORDER BY d.id, v.position",
        )?;

        // dataset id -> matched variables, for the datasets matching every term so far
        let mut hits: Option<HashMap<i64, Vec<Variable>>> = None;
        for term in &terms {
            let mut found: HashMap<i64, Vec<Variable>> = HashMap::new();
            let rows = stmt.query_map(params![prefix, term], |r| {
                Ok((r.get::<_, i64>(0)?, Variable { name: r.get(1)?, label: r.get(2)?, dtype: r.get(3)? }))
            })?;
            for row in rows {
                let (id, v) = row?;
                found.entry(id).or_default().push(v);
            }
            hits = Some(match hits {
                None => found,
                Some(mut prev) => {
                    prev.retain(|id, _| found.contains_key(id));
                    for (id, vars) in prev.iter_mut() {
                        for v in found.remove(id).unwrap_or_default() {
                            if !vars.iter().any(|x| x.name == v.name) {
                                vars.push(v);
                            }
                        }
                    }
                    prev
                }
            });
        }

        let mut out = Vec::new();
        let mut info = db.prepare(
            "SELECT path, format, nrows, label, (SELECT count(*) FROM variables WHERE dataset_id = id)
             FROM datasets WHERE id = ?1",
        )?;
        for (id, matches) in hits.unwrap_or_default() {
            let hit = info
                .query_row([id], |r| {
                    Ok(DatasetHit {
                        path: r.get(0)?,
                        format: r.get(1)?,
                        rows: r.get(2)?,
                        label: r.get(3)?,
                        variable_count: r.get(4)?,
                        matches,
                    })
                })
                .optional()?;
            out.extend(hit);
        }
        out.sort_by(|a, b| a.path.to_lowercase().cmp(&b.path.to_lowercase()));
        out.truncate(limit);
        Ok(out)
    }

    /// The indexed variables of one file, or `None` if it is not in the index.
    pub fn dataset(&self, path: &Path) -> Result<Option<(DataMeta, Option<String>)>> {
        let db = self.db.lock().unwrap();
        let row = db
            .query_row(
                "SELECT id, format, nrows, label, error FROM datasets WHERE path = ?1",
                [path.to_string_lossy()],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, Option<String>>(1)?,
                        r.get::<_, Option<u64>>(2)?,
                        r.get::<_, Option<String>>(3)?,
                        r.get::<_, Option<String>>(4)?,
                    ))
                },
            )
            .optional()?;
        let Some((id, format, rows, label, error)) = row else { return Ok(None) };
        let mut stmt = db.prepare("SELECT name, label, dtype FROM variables WHERE dataset_id = ?1 ORDER BY position")?;
        let variables = stmt
            .query_map([id], |r| Ok(Variable { name: r.get(0)?, label: r.get(1)?, dtype: r.get(2)? }))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Some((DataMeta { format: format.unwrap_or_default(), rows, label, variables }, error)))
    }
}

/// A script that reads or writes a given dataset.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptUse {
    pub script: String,
    pub line: u32,
    pub target: String,
    /// False when the link rests on the file name alone, because the path in
    /// the script could not be fully resolved.
    pub certain: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetLinks {
    pub read_by: Vec<ScriptUse>,
    pub written_by: Vec<ScriptUse>,
}

/// A file that a script reads or writes.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileUse {
    pub line: u32,
    /// The path as written in the script, after expanding what could be expanded.
    pub target: String,
    /// Where it points, when that could be worked out.
    pub path: Option<String>,
    pub exists: bool,
    /// Whether frds can open it as a dataset.
    pub dataset: bool,
    pub partial: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptLinks {
    pub reads: Vec<FileUse>,
    pub writes: Vec<FileUse>,
}

type RefRow = (String, String, u32, String, Option<String>, bool);

fn ref_from_row(row: &RefRow) -> FileRef {
    FileRef {
        access: if row.1 == "write" { Access::Write } else { Access::Read },
        line: row.2,
        target: row.3.clone(),
        base: row.4.clone(),
        partial: row.5,
    }
}

impl Index {
    /// The scripts under `root` that read or write `dataset`.
    pub fn dataset_links(&self, root: &Path, dataset: &Path) -> Result<DatasetLinks> {
        let key = dataset.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        let rows: Vec<RefRow> = {
            let db = self.db.lock().unwrap();
            let mut stmt = db.prepare(
                "SELECT s.path, r.access, r.line, r.target, r.base, r.partial
                 FROM refs r JOIN scripts s ON s.id = r.script_id
                 WHERE r.name_key = ?2 AND substr(s.path, 1, length(?1)) = ?1
                 ORDER BY s.path, r.line",
            )?;
            let rows = stmt.query_map(params![root_prefix(root), key], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?))
            })?;
            rows.collect::<std::result::Result<_, _>>()?
        };

        let mut out = DatasetLinks::default();
        for row in &rows {
            let r = ref_from_row(row);
            let script = Path::new(&row.0);
            let cands = links::candidates(&r, script, root);
            let certain = if cands.iter().any(|c| links::same_path(c, dataset)) {
                true
            } else if !cands.iter().any(|c| c.exists()) && links::tail_matches(&r.target, dataset) {
                false
            } else {
                continue;
            };
            let entry = ScriptUse { script: row.0.clone(), line: r.line, target: r.target.clone(), certain };
            match r.access {
                Access::Read => out.read_by.push(entry),
                Access::Write => out.written_by.push(entry),
            }
        }
        Ok(out)
    }

    /// The files a script reads and writes.
    pub fn script_links(&self, root: &Path, script: &Path) -> Result<ScriptLinks> {
        let rows: Vec<RefRow> = {
            let db = self.db.lock().unwrap();
            let mut stmt = db.prepare(
                "SELECT s.path, r.access, r.line, r.target, r.base, r.partial
                 FROM refs r JOIN scripts s ON s.id = r.script_id
                 WHERE s.path = ?1 ORDER BY r.line",
            )?;
            let rows = stmt.query_map([links::normalize(script).to_string_lossy()], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?))
            })?;
            rows.collect::<std::result::Result<_, _>>()?
        };

        let mut out = ScriptLinks::default();
        for row in &rows {
            let r = ref_from_row(row);
            let cands = links::candidates(&r, script, root);
            let found = cands.iter().find(|c| c.exists());
            let path = if r.partial { found } else { found.or(cands.last()) };
            let entry = FileUse {
                line: r.line,
                target: r.target.clone(),
                path: path.map(|p| p.to_string_lossy().into_owned()),
                exists: found.is_some(),
                dataset: path.is_some_and(|p| meta::is_dataset(p)),
                partial: r.partial,
            };
            match r.access {
                Access::Read => out.reads.push(entry),
                Access::Write => out.writes.push(entry),
            }
        }
        Ok(out)
    }
}

impl From<rusqlite::Error> for Error {
    fn from(e: rusqlite::Error) -> Self {
        Error::Other(format!("index: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;

    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let raw = dir.path().join("raw");
        std::fs::create_dir(&raw).unwrap();
        std::fs::copy(fixture("funda_v118.dta"), raw.join("funda.dta")).unwrap();
        std::fs::copy(fixture("funda.sav"), raw.join("funda.sav")).unwrap();
        std::fs::copy(fixture("crsp.xlsx"), raw.join("crsp.xlsx")).unwrap();
        std::fs::write(raw.join("msf.csv"), "permno,date,ret\n1,2020-01-31,0.1\n").unwrap();
        std::fs::write(raw.join("broken.dta"), "not stata").unwrap();
        std::fs::create_dir(dir.path().join(".git")).unwrap();
        std::fs::write(dir.path().join(".git").join("hidden.csv"), "a\n1\n").unwrap();
        std::fs::write(dir.path().join("notes.txt"), "permno").unwrap();
        dir
    }

    fn names(hits: &[DatasetHit]) -> Vec<String> {
        hits.iter()
            .map(|h| Path::new(&h.path).file_name().unwrap().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn indexes_and_searches_variables() {
        let dir = project();
        let index = Index::in_memory();
        let s = index.update(dir.path(), |_, _| {}).unwrap();
        assert_eq!(s.datasets, 5);
        assert_eq!(s.failed, 1);

        assert_eq!(names(&index.search(dir.path(), "permno", 10).unwrap()), ["crsp.xlsx", "msf.csv"]);
        assert_eq!(names(&index.search(dir.path(), "PERMNO, ret", 10).unwrap()), ["crsp.xlsx", "msf.csv"]);
        assert_eq!(names(&index.search(dir.path(), "permno date", 10).unwrap()), ["msf.csv"]);
        assert_eq!(names(&index.search(dir.path(), "gvkey fyear", 10).unwrap()), ["funda.dta", "funda.sav"]);
        // Labels are searched too.
        let hits = index.search(dir.path(), "assets", 10).unwrap();
        assert_eq!(names(&hits), ["funda.dta", "funda.sav"]);
        assert_eq!(hits[0].matches[0].name, "at");
        // Patterns.
        assert_eq!(names(&index.search(dir.path(), "perm*", 10).unwrap()), ["crsp.xlsx", "msf.csv"]);
        assert!(index.search(dir.path(), "nothing_here", 10).unwrap().is_empty());
    }

    #[test]
    fn reindexes_only_what_changed() {
        let dir = project();
        let index = Index::in_memory();
        index.update(dir.path(), |_, _| {}).unwrap();
        let again = index.update(dir.path(), |_, _| {}).unwrap();
        assert_eq!(again.updated, 0);

        std::fs::remove_file(dir.path().join("raw").join("funda.sav")).unwrap();
        std::fs::write(dir.path().join("raw").join("msf.csv"), "permno,prc\n1,2\n").unwrap();
        let s = index.update(dir.path(), |_, _| {}).unwrap();
        assert_eq!(s.removed, 1);
        assert_eq!(s.updated, 1);
        assert_eq!(names(&index.search(dir.path(), "prc", 10).unwrap()), ["msf.csv"]);
        assert_eq!(names(&index.search(dir.path(), "gvkey", 10).unwrap()), ["funda.dta"]);
    }

    #[test]
    fn keeps_folders_separate() {
        let a = project();
        let b = project();
        let index = Index::in_memory();
        index.update(a.path(), |_, _| {}).unwrap();
        index.update(b.path(), |_, _| {}).unwrap();
        let hits = index.search(a.path(), "permno", 10).unwrap();
        assert!(hits.iter().all(|h| h.path.starts_with(&*a.path().to_string_lossy())));
        assert_eq!(hits.len(), 2);
    }

    #[test]
    fn records_unreadable_files() {
        let dir = project();
        let index = Index::in_memory();
        index.update(dir.path(), |_, _| {}).unwrap();
        let (_, error) = index.dataset(&dir.path().join("raw").join("broken.dta")).unwrap().unwrap();
        assert!(error.unwrap().contains("Stata"));
    }
}

#[cfg(test)]
mod link_tests {
    use super::*;

    fn write(root: &Path, rel: &str, text: &str) -> PathBuf {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn links_scripts_and_datasets() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let msf = write(root, "raw/msf.csv", "permno,ret\n1,0.1\n");
        let funda = write(root, "raw/funda.csv", "gvkey\n1\n");
        let clean = write(root, "clean/panel.csv", "permno\n1\n");
        // Stata run from the project root
        let stata = write(
            root,
            "code/01_clean.do",
            "global raw \"raw\"\nimport delimited using \"$raw/msf.csv\"\nexport delimited using clean/panel.csv\nuse \"$elsewhere/funda.csv\"\n",
        );
        // Python run from its own folder
        let py = write(root, "code/02_analysis.py", "import pandas as pd\ndf = pd.read_csv('../clean/panel.csv')\ndf.to_csv('../out/missing_dir/t.csv')\npd.read_csv('../raw/gone.csv')\n");

        let index = Index::in_memory();
        let s = index.update(root, |_, _| {}).unwrap();
        assert_eq!(s.scripts, 2);
        assert_eq!(s.links, 6);

        let l = index.dataset_links(root, &msf).unwrap();
        assert_eq!(l.read_by.len(), 1);
        assert!(l.read_by[0].certain);
        assert_eq!(l.read_by[0].line, 2);

        let l = index.dataset_links(root, &clean).unwrap();
        assert_eq!(l.written_by.len(), 1);
        assert_eq!(Path::new(&l.written_by[0].script), stata);
        assert_eq!(l.read_by.len(), 1);
        assert_eq!(Path::new(&l.read_by[0].script), py);

        // Linked on the file name only, since $elsewhere is unknown.
        let l = index.dataset_links(root, &funda).unwrap();
        assert_eq!(l.read_by.len(), 1);
        assert!(!l.read_by[0].certain);

        let s = index.script_links(root, &py).unwrap();
        assert_eq!(s.reads.len(), 2);
        assert!(s.reads[0].exists && s.reads[0].dataset);
        assert!(links::same_path(Path::new(s.reads[0].path.as_ref().unwrap()), &clean));
        assert!(!s.reads[1].exists, "broken link to a file that is gone");
        assert_eq!(s.writes.len(), 1);
        assert!(!s.writes[0].exists);
    }

    #[test]
    fn absolute_root_globals() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let funda = write(root, "data/raw/funda.csv", "gvkey\n1\n");
        let mine = root.to_string_lossy().replace('\\', "/");
        write(root, "mine.do", &format!("global root \"{mine}\"\nimport delimited using \"$root/data/raw/funda.csv\"\n"));
        write(
            root,
            "coauthor.do",
            "global root \"D:/Dropbox/Someone Else/project\"\nimport delimited using \"$root/data/raw/funda.csv\"\n",
        );
        let index = Index::in_memory();
        index.update(root, |_, _| {}).unwrap();
        let mut uses = index.dataset_links(root, &funda).unwrap().read_by;
        uses.sort_by(|a, b| a.script.cmp(&b.script));
        let got: Vec<_> = uses
            .iter()
            .map(|u| (Path::new(&u.script).file_name().unwrap().to_string_lossy().into_owned(), u.certain))
            .collect();
        assert_eq!(got, [("coauthor.do".to_string(), false), ("mine.do".to_string(), true)]);
    }

    #[test]
    fn script_changes_update_links() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let a = write(root, "a.csv", "x\n1\n");
        write(root, "s.py", "pd.read_csv('a.csv')\n");
        let index = Index::in_memory();
        index.update(root, |_, _| {}).unwrap();
        assert_eq!(index.dataset_links(root, &a).unwrap().read_by.len(), 1);
        std::thread::sleep(std::time::Duration::from_millis(20));
        write(root, "s.py", "pd.read_csv('b.csv')\n");
        index.update(root, |_, _| {}).unwrap();
        assert!(index.dataset_links(root, &a).unwrap().read_by.is_empty());
        std::fs::remove_file(root.join("s.py")).unwrap();
        let s = index.update(root, |_, _| {}).unwrap();
        assert_eq!(s.scripts, 0);
        assert_eq!(s.links, 0);
    }
}
