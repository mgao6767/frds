//! frds Pro's literature library: the user's papers as records, kept in
//! `papers.sqlite` in the app's data folder. A paper is a record; the PDFs in
//! the literature folders of every project are copies of it, found by the
//! DOI the PDF gives, by the file's SHA-256 (a moved or copied file) or by
//! title and year. Lists, tags and notes are on papers, so moving or renaming
//! a PDF keeps them. A paper the user made (from BibTeX, by hand or found by
//! a lookup) needs no PDF.
//!
//! This is the user's own work and cannot be rebuilt: the schema only grows.
//! The search index is made from it (`lit_index`) and can always be rebuilt.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use frds_pro_literature::library::{self, BibEntry, Ref};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::store::Pdf;

const VERSION: i64 = 1;

const SCHEMA: &str = "
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY,
    title TEXT, title_key TEXT NOT NULL DEFAULT '',
    authors TEXT NOT NULL DEFAULT '[]',
    year INTEGER, venue TEXT, doi TEXT, abstract TEXT, kind TEXT,
    volume TEXT, issue TEXT, pages TEXT, url TEXT,
    -- A lookup confirmed the DOI (one read from a PDF may be another paper's).
    doi_checked INTEGER NOT NULL DEFAULT 0,
    -- The fields the user typed, which nothing else changes.
    edited TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL,
    cite_key TEXT,
    added INTEGER NOT NULL, updated INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS papers_doi ON papers(doi);
CREATE INDEX IF NOT EXISTS papers_title ON papers(title_key);
CREATE TABLE IF NOT EXISTS copies (
    path TEXT PRIMARY KEY,
    paper INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    size INTEGER NOT NULL, mtime INTEGER NOT NULL,
    sha TEXT,
    cloud INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS copies_paper ON copies(paper);
CREATE INDEX IF NOT EXISTS copies_sha ON copies(sha);
CREATE TABLE IF NOT EXISTS tags (
    paper INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    tag TEXT NOT NULL,
    PRIMARY KEY (paper, tag)
);
CREATE TABLE IF NOT EXISTS notes (
    paper INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    body TEXT NOT NULL, updated INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS lists (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL, note TEXT NOT NULL DEFAULT '',
    created INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS list_items (
    list INTEGER NOT NULL REFERENCES lists(id) ON DELETE CASCADE,
    paper INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    position REAL NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (list, paper)
);
CREATE TABLE IF NOT EXISTS lookups (
    paper INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    at INTEGER NOT NULL,
    -- found (taken), offered (to confirm), none, failed
    outcome TEXT NOT NULL,
    source TEXT,
    candidate TEXT
);
-- A paper's brief written by a model (frds_pro_literature::brief), as JSON: hours of work, kept with the records.
-- (Named for the distillation that came before it.)
CREATE TABLE IF NOT EXISTS distilled (
    paper INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    model TEXT NOT NULL,
    at INTEGER NOT NULL,
    body TEXT NOT NULL
);
-- Papers whose search entry is out of date.
CREATE TABLE IF NOT EXISTS dirty (paper INTEGER PRIMARY KEY);
-- Those taken to be written again, until they are: frds closed or a failure partway leaves them here for the next time.
CREATE TABLE IF NOT EXISTS doing (paper INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT NOT NULL);
";

fn backups_dir(file: &Path) -> PathBuf {
    file.parent().unwrap_or(Path::new(".")).join("library-backups")
}

/// A copy of the records, whole and consistent, as `library-backups/<name>.sqlite`.
fn backup(db: &Connection, file: &Path, name: &str) -> Result<()> {
    let dir = backups_dir(file);
    crate::own::create_dir_all(&dir)?;
    // Made under another name and put in place only when whole: a backup that fails leaves the one before.
    let (to, making) = (dir.join(format!("{name}.sqlite")), dir.join(format!("{name}.sqlite.making")));
    if making.exists() {
        crate::own::remove_file(&making)?;
    }
    if let Err(e) = db.execute("VACUUM INTO ?1", [crate::own::check(&making)?.to_string_lossy()]) {
        let _ = crate::own::remove_file(&making);
        return Err(db_err(e));
    }
    crate::own::rename(&making, &to)?;
    Ok(())
}

/// The setting: when every brief was asked to be written again.
const AGAIN: &str = "brief.again";
/// The library's sources the user left out, as JSON: folders, and `imported` for papers from BibTeX.
const SOURCES_OFF: &str = "sources.off";
/// The source of the papers imported from BibTeX.
pub const IMPORTED: &str = "imported";

fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn db_err(e: rusqlite::Error) -> Error {
    Error::Other(format!("library: {e}"))
}

/// A PDF of a paper.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Copy {
    pub path: String,
    pub size: i64,
    pub cloud: bool,
}

/// What a lookup came to for a paper.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Lookup {
    pub at: i64,
    /// "found", "offered", "none" or "failed".
    pub outcome: String,
    pub source: Option<String>,
    /// The record offered to confirm, when the lookup was not sure.
    pub candidate: Option<Ref>,
}

/// A paper as the page shows it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Paper {
    pub id: i64,
    #[serde(flatten)]
    pub reference: Ref,
    pub doi_checked: bool,
    pub edited: Vec<String>,
    pub source: String,
    pub added: i64,
    pub copies: Vec<Copy>,
    pub tags: Vec<String>,
    pub lists: Vec<i64>,
    pub has_note: bool,
    pub lookup: Option<Lookup>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct List {
    pub id: i64,
    pub name: String,
    pub note: String,
    pub papers: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListItem {
    pub paper: i64,
    pub note: String,
}

/// What a sync of the PDFs did.
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Synced {
    pub added: usize,
    pub copies: usize,
    pub gone: usize,
}

/// What an import did.
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Imported {
    pub added: usize,
    /// Entries that were papers already, filled in where they lacked a value.
    pub matched: usize,
    /// Entries that could not be read.
    pub skipped: usize,
}

pub struct Records {
    db: Mutex<Connection>,
    /// The file, for its backups (none for records in memory).
    file: Mutex<Option<PathBuf>>,
}

const FIELDS: &str = "id, title, authors, year, venue, doi, abstract, kind, volume, issue, pages, url, doi_checked, edited, source, added";

/// A paper's row: id, record, DOI checked, fields the user typed, source, time added.
type Row = (i64, Ref, bool, Vec<String>, String, i64);

fn ref_of(r: &rusqlite::Row) -> rusqlite::Result<Row> {
    let authors: String = r.get(2)?;
    let edited: String = r.get(13)?;
    // Records looked up before character references were spelt out (`Gon&#x00E7;alves`) read right.
    let text = |t: Option<String>| t.map(|t| frds_pro_literature::lookup::entities(&t));
    let authors: Vec<String> = serde_json::from_str(&authors).unwrap_or_default();
    Ok((
        r.get(0)?,
        Ref {
            title: text(r.get(1)?),
            authors: authors.iter().map(|a| frds_pro_literature::lookup::entities(a)).collect(),
            year: r.get(3)?,
            venue: text(r.get(4)?),
            doi: r.get(5)?,
            abstract_: r.get(6)?,
            kind: r.get(7)?,
            volume: r.get(8)?,
            issue: r.get(9)?,
            pages: r.get(10)?,
            url: r.get(11)?,
        },
        r.get::<_, i64>(12)? != 0,
        serde_json::from_str(&edited).unwrap_or_default(),
        r.get(14)?,
        r.get(15)?,
    ))
}

/// A PDF's details as the index read them, as a record.
fn ref_of_pdf(p: &Pdf) -> Ref {
    let name = Path::new(&p.path).file_stem().map(|s| s.to_string_lossy().into_owned());
    Ref {
        title: p.title.clone().filter(|t| !t.trim().is_empty()).or(name),
        authors: p.authors.as_deref().map(|a| a.split("; ").filter(|s| !s.trim().is_empty()).map(library::person).collect()).unwrap_or_default(),
        year: p.year,
        venue: p.journal.clone(),
        doi: p.doi.as_deref().and_then(library::doi),
        ..Ref::default()
    }
}

impl Records {
    pub fn open(file: &Path) -> Result<Records> {
        Ok(Records { db: Mutex::new(Self::connect(file)?), file: Mutex::new(Some(file.to_path_buf())) })
    }

    /// The user's records opened, backed up before their format changes.
    fn connect(file: &Path) -> Result<Connection> {
        if let Some(dir) = file.parent() {
            crate::own::create_dir_all(dir)?;
        }
        let db = Connection::open(crate::own::check(file)?).map_err(db_err)?;
        let v: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0)).map_err(db_err)?;
        if v > VERSION {
            return Err(Error::Other(crate::t!("library.newer")));
        }
        if v > 0 && v < VERSION {
            backup(&db, file, &format!("before-v{VERSION}"))?;
        }
        Self::init(db)
    }

    /// Whether the file was saved by a newer frds (it is then left as it is).
    pub fn is_newer(file: &Path) -> bool {
        Connection::open_with_flags(file, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .and_then(|db| db.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0)))
            .is_ok_and(|v| v > VERSION)
    }

    /// Records that hold nothing and keep nothing, for while the user's file cannot be opened.
    pub fn stand_in() -> Records {
        Records { db: Mutex::new(Self::init(Connection::open_in_memory().expect("memory")).expect("schema")), file: Mutex::new(None) }
    }

    /// Open the user's file in place of what these records were (the stand-in, once mended).
    pub fn reopen(&self, file: &Path) -> Result<()> {
        let db = Self::connect(file)?;
        *self.db() = db;
        *self.file.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(file.to_path_buf());
        Ok(())
    }

    /// Today's backup of the records, in `library-backups` beside the file, seven days kept: made
    /// if there is none yet today, and made again if it is older than `again` (after changes).
    pub fn back_up(&self, again: Option<std::time::Duration>) -> Result<()> {
        let Some(file) = self.file.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone() else { return Ok(()) };
        let name = format!("papers-{}", crate::blueprint::ymd(crate::licence::today()));
        let dir = backups_dir(&file);
        let age = std::fs::metadata(dir.join(format!("{name}.sqlite"))).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
        if age.is_some_and(|a| again.is_none_or(|g| a < g)) {
            return Ok(());
        }
        backup(&self.db(), &file, &name)?;
        let mut daily: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("papers-20") && n.ends_with(".sqlite"))).collect())
            .unwrap_or_default();
        daily.sort();
        for old in daily.iter().rev().skip(7) {
            let _ = crate::own::remove_file(old);
        }
        Ok(())
    }

    /// The backups of the records beside `file`, newest first, by name ("papers-2026-12-13").
    pub fn backups(file: &Path) -> Vec<(String, PathBuf)> {
        let mut out: Vec<(String, PathBuf)> = std::fs::read_dir(backups_dir(file))
            .map(|d| d.flatten().map(|e| e.path()).filter_map(|p| Some((p.file_stem()?.to_str()?.to_string(), p.clone()))).filter(|(n, p)| n.starts_with("papers-") && p.extension().is_some_and(|e| e == "sqlite")).collect())
            .unwrap_or_default();
        out.sort();
        out.reverse();
        out
    }

    #[cfg(test)]
    pub fn in_memory() -> Records {
        Self::stand_in()
    }

    fn init(db: Connection) -> Result<Connection> {
        db.execute_batch(SCHEMA).map_err(db_err)?;
        db.execute_batch(&format!("PRAGMA user_version = {VERSION}")).map_err(db_err)?;
        Ok(db)
    }

    fn db(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn insert(db: &Connection, r: &Ref, source: &str) -> Result<i64> {
        let t = now();
        db.execute(
            "INSERT INTO papers (title, title_key, authors, year, venue, doi, abstract, kind, volume, issue, pages, url, source, added, updated)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?14)",
            params![
                r.title,
                library::title_key(r.title.as_deref().unwrap_or("")),
                serde_json::to_string(&r.authors).unwrap_or_else(|_| "[]".into()),
                r.year,
                r.venue,
                r.doi.as_deref().and_then(library::doi),
                r.abstract_,
                r.kind,
                r.volume,
                r.issue,
                r.pages,
                r.url,
                source,
                t
            ],
        )
        .map_err(db_err)?;
        let id = db.last_insert_rowid();
        Self::touch(db, id)?;
        Ok(id)
    }

    fn write(db: &Connection, id: i64, r: &Ref) -> Result<()> {
        db.execute(
            "UPDATE papers SET title = ?2, title_key = ?3, authors = ?4, year = ?5, venue = ?6, doi = ?7, abstract = ?8, kind = ?9, volume = ?10, issue = ?11, pages = ?12, url = ?13, updated = ?14 WHERE id = ?1",
            params![
                id,
                r.title,
                library::title_key(r.title.as_deref().unwrap_or("")),
                serde_json::to_string(&r.authors).unwrap_or_else(|_| "[]".into()),
                r.year,
                r.venue,
                r.doi.as_deref().and_then(library::doi),
                r.abstract_,
                r.kind,
                r.volume,
                r.issue,
                r.pages,
                r.url,
                now()
            ],
        )
        .map_err(db_err)?;
        Self::touch(db, id)
    }

    /// The search entry of a paper is out of date.
    fn touch(db: &Connection, id: i64) -> Result<()> {
        db.execute("INSERT OR IGNORE INTO dirty (paper) VALUES (?1)", [id]).map_err(db_err)?;
        Ok(())
    }

    fn get_ref(db: &Connection, id: i64) -> Result<Option<Row>> {
        db.query_row(&format!("SELECT {FIELDS} FROM papers WHERE id = ?1"), [id], ref_of).optional().map_err(db_err)
    }

    /// The paper a record is, by DOI or by title (with the year, when both have one).
    fn find(db: &Connection, r: &Ref) -> Result<Option<i64>> {
        if let Some(d) = r.doi.as_deref().and_then(library::doi) {
            let mut st = db.prepare("SELECT id, title FROM papers WHERE doi = ?1").map_err(db_err)?;
            let hits: Vec<(i64, Option<String>)> = st.query_map([&d], |x| Ok((x.get(0)?, x.get(1)?))).map_err(db_err)?.flatten().collect();
            // A DOI read from a PDF may be one it cites: taken only when the titles do not say otherwise.
            if let Some((id, _)) = hits.iter().find(|(_, t)| match (t, &r.title) {
                (Some(a), Some(b)) => library::same_title(a, b) || library::title_key(a).split(' ').count() < 4 || library::title_key(b).split(' ').count() < 4,
                _ => true,
            }) {
                return Ok(Some(*id));
            }
        }
        let key = library::title_key(r.title.as_deref().unwrap_or(""));
        if key.split(' ').count() < 4 {
            return Ok(None);
        }
        let mut st = db.prepare("SELECT id, year FROM papers WHERE title_key = ?1").map_err(db_err)?;
        let hits: Vec<(i64, Option<i64>)> = st.query_map([&key], |x| Ok((x.get(0)?, x.get(1)?))).map_err(db_err)?.flatten().collect();
        Ok(hits.into_iter().find(|(_, y)| match (y, r.year) {
            (Some(a), Some(b)) => (a - b).abs() <= 3,
            _ => true,
        }).map(|(id, _)| id))
    }

    /// Bring the copies up to date with the PDFs in the literature folders (`roots`). A new PDF is
    /// a copy of the paper with its DOI, its file's hash or its title, else a new paper; a PDF
    /// gone from the disk or from those folders is no longer a copy, and its paper stays.
    pub fn sync(&self, pdfs: &[Pdf], roots: &[String], hash: impl Fn(&Path) -> Option<String>) -> Result<Synced> {
        // New PDFs are hashed, each read whole, before the library is held: the rest of frds can use it meanwhile.
        let known: HashSet<String> = {
            let db = self.db();
            let mut st = db.prepare("SELECT path FROM copies").map_err(db_err)?;
            let rows = st.query_map([], |r| r.get::<_, String>(0)).map_err(db_err)?;
            rows.flatten().collect()
        };
        let hashed: HashMap<&str, Option<String>> =
            pdfs.iter().filter(|p| !p.cloud && !known.contains(&p.path)).map(|p| (p.path.as_str(), hash(Path::new(&p.path)))).collect();
        let mut db = self.db();
        let tx = db.transaction().map_err(db_err)?;
        let mut out = Synced::default();
        let held: HashMap<String, (i64, i64, i64)> = {
            let mut st = tx.prepare("SELECT path, paper, size, mtime FROM copies").map_err(db_err)?;
            let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, (r.get(1)?, r.get(2)?, r.get(3)?)))).map_err(db_err)?;
            rows.flatten().collect()
        };
        let seen: HashSet<&str> = pdfs.iter().map(|p| p.path.as_str()).collect();
        for p in pdfs {
            match held.get(&p.path) {
                Some((_, size, mtime)) if *size == p.size && *mtime == p.mtime => continue,
                Some(_) => {
                    tx.execute("UPDATE copies SET size = ?2, mtime = ?3, sha = NULL, cloud = ?4 WHERE path = ?1", params![p.path, p.size, p.mtime, p.cloud]).map_err(db_err)?;
                    continue;
                }
                None => {}
            }
            let r = ref_of_pdf(p);
            let sha = match hashed.get(p.path.as_str()) {
                Some(sha) => sha.clone(),
                None if p.cloud => None,
                // Not a copy a moment ago, when the new ones were hashed.
                None => hash(Path::new(&p.path)),
            };
            let by_sha = match &sha {
                Some(s) => tx.query_row("SELECT paper FROM copies WHERE sha = ?1 LIMIT 1", [s], |x| x.get::<_, i64>(0)).optional().map_err(db_err)?,
                None => None,
            };
            let paper = match by_sha {
                Some(id) => Some(id),
                None => Self::find(&tx, &r)?,
            };
            let paper = match paper {
                Some(id) => {
                    // What the paper lacks, the PDF may give.
                    if let Some((_, mut have, ..)) = Self::get_ref(&tx, id)? {
                        let before = have.clone();
                        library::fill(&mut have, &Ref { doi: None, ..r.clone() });
                        if have != before {
                            Self::write(&tx, id, &have)?;
                        }
                    }
                    id
                }
                None => {
                    out.added += 1;
                    // A DOI another paper has is not this one's.
                    let doi_taken = match r.doi.as_deref() {
                        Some(d) => tx.query_row("SELECT 1 FROM papers WHERE doi = ?1", [d], |_| Ok(())).optional().map_err(db_err)?.is_some(),
                        None => false,
                    };
                    let r = if doi_taken { Ref { doi: None, ..r } } else { r };
                    Self::insert(&tx, &r, "pdf")?
                }
            };
            tx.execute(
                "INSERT INTO copies (path, paper, size, mtime, sha, cloud) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(path) DO UPDATE SET paper = ?2, size = ?3, mtime = ?4, sha = ?5, cloud = ?6",
                params![p.path, paper, p.size, p.mtime, sha, p.cloud],
            )
            .map_err(db_err)?;
            Self::touch(&tx, paper)?;
            out.copies += 1;
        }
        let under = |path: &str| roots.iter().any(|r| crate::literature::under(path, r));
        for (path, (paper, ..)) in &held {
            if !seen.contains(path.as_str()) && (!under(path) || !Path::new(path).exists()) {
                tx.execute("DELETE FROM copies WHERE path = ?1", [path]).map_err(db_err)?;
                Self::touch(&tx, *paper)?;
                out.gone += 1;
            }
        }
        tx.commit().map_err(db_err)?;
        Ok(out)
    }

    /// Records from a BibTeX file: each a paper already (filled in where it lacks a value) or a new one.
    pub fn import(&self, entries: &[BibEntry], skipped: usize) -> Result<Imported> {
        let mut db = self.db();
        let tx = db.transaction().map_err(db_err)?;
        // A file's key is taken only where no other paper has it (two files may each call another paper `smith2020`):
        // the paper is then given a key of its own when one is asked for, and no two share one.
        const FREE: &str = "NOT EXISTS (SELECT 1 FROM papers o WHERE o.cite_key = ?2 AND o.id <> ?1)";
        let mut out = Imported { skipped, ..Imported::default() };
        for e in entries {
            match Self::find(&tx, &e.reference)? {
                Some(id) => {
                    if let Some((_, mut have, _, edited, ..)) = Self::get_ref(&tx, id)? {
                        let before = have.clone();
                        fill_unedited(&mut have, &e.reference, &edited, false);
                        if have != before {
                            Self::write(&tx, id, &have)?;
                        }
                    }
                    tx.execute(&format!("UPDATE papers SET cite_key = COALESCE(cite_key, ?2) WHERE id = ?1 AND {FREE}"), params![id, e.key]).map_err(db_err)?;
                    out.matched += 1;
                }
                None => {
                    let id = Self::insert(&tx, &e.reference, "bibtex")?;
                    tx.execute(&format!("UPDATE papers SET cite_key = ?2 WHERE id = ?1 AND {FREE}"), params![id, e.key]).map_err(db_err)?;
                    out.added += 1;
                }
            }
        }
        tx.commit().map_err(db_err)?;
        Ok(out)
    }

    /// A paper typed by the user, or found by a lookup and added.
    pub fn add(&self, r: &Ref, source: &str) -> Result<i64> {
        let db = self.db();
        if let Some(id) = Self::find(&db, r)? {
            return Ok(id);
        }
        Self::insert(&db, r, source)
    }

    /// The user's own values for a paper: kept as typed, and never changed by a lookup or a PDF.
    pub fn edit(&self, id: i64, r: &Ref) -> Result<()> {
        let db = self.db();
        let (_, have, _, mut edited, ..) = Self::get_ref(&db, id)?.ok_or_else(|| Error::Other(crate::t!("library.noPaper")))?;
        let changed = changed_fields(&have, r);
        for f in changed {
            if !edited.contains(&f) {
                edited.push(f);
            }
        }
        Self::write(&db, id, r)?;
        let doi_changed = have.doi.as_deref().and_then(library::doi) != r.doi.as_deref().and_then(library::doi);
        db.execute("UPDATE papers SET edited = ?2, doi_checked = CASE WHEN ?3 THEN 0 ELSE doi_checked END WHERE id = ?1", params![id, serde_json::to_string(&edited).unwrap_or_default(), doi_changed]).map_err(db_err)?;
        Ok(())
    }

    /// A paper's details as printed on it, read by the literature model with its brief: they replace a
    /// title, authors, year and journal guessed from the PDF's first page (a running head, a
    /// publisher's notice, the file's name), but not what a lookup, a BibTeX entry or the user gave.
    /// Whether anything changed.
    pub fn take_printed(&self, id: i64, printed: &frds_pro_literature::brief::Printed) -> Result<bool> {
        let db = self.db();
        let Some((_, mut have, _, edited, source, _)) = Self::get_ref(&db, id)? else { return Ok(false) };
        let looked_up = db.query_row("SELECT 1 FROM lookups WHERE paper = ?1 AND outcome = 'found'", [id], |_| Ok(())).optional().map_err(db_err)?.is_some();
        if source != "pdf" || looked_up {
            return Ok(false);
        }
        let title = printed.title.trim();
        let found = Ref {
            title: (title.chars().count() >= 8 && title.chars().count() <= 300).then(|| title.to_string()),
            authors: printed.authors.iter().map(|a| library::person(a)).filter(|a| !a.is_empty()).collect(),
            year: (printed.year > 0).then_some(i64::from(printed.year)),
            venue: (!printed.journal.trim().is_empty()).then(|| printed.journal.trim().to_string()),
            ..Ref::default()
        };
        let before = have.clone();
        fill_unedited(&mut have, &found, &edited, true);
        if have == before {
            return Ok(false);
        }
        Self::write(&db, id, &have)?;
        Ok(true)
    }

    /// What a lookup found, taken: its values replace what came from a PDF or a file, not what the
    /// user typed; the DOI is then known to be the paper's.
    pub fn take_lookup(&self, id: i64, found: &Ref, source: &str) -> Result<()> {
        let db = self.db();
        let (_, mut have, _, edited, ..) = Self::get_ref(&db, id)?.ok_or_else(|| Error::Other(crate::t!("library.noPaper")))?;
        // A DOI another paper has: the two are one paper, which the user merges.
        let found_doi = found.doi.as_deref().and_then(library::doi);
        let other = match &found_doi {
            Some(d) => db.query_row("SELECT id FROM papers WHERE doi = ?1 AND id != ?2", params![d, id], |r| r.get::<_, i64>(0)).optional().map_err(db_err)?,
            None => None,
        };
        let found = if other.is_some() { Ref { doi: None, ..found.clone() } } else { found.clone() };
        fill_unedited(&mut have, &found, &edited, true);
        Self::write(&db, id, &have)?;
        if found_doi.is_some() && other.is_none() {
            db.execute("UPDATE papers SET doi_checked = 1 WHERE id = ?1", [id]).map_err(db_err)?;
        }
        db.execute("INSERT INTO lookups (paper, at, outcome, source, candidate) VALUES (?1, ?2, 'found', ?3, NULL) ON CONFLICT(paper) DO UPDATE SET at = ?2, outcome = 'found', source = ?3, candidate = NULL", params![id, now(), source]).map_err(db_err)?;
        Ok(())
    }

    /// A lookup that found nothing sure: what it offers to confirm, or nothing.
    pub fn note_lookup(&self, id: i64, outcome: &str, source: Option<&str>, candidate: Option<&Ref>) -> Result<()> {
        let db = self.db();
        db.execute(
            "INSERT INTO lookups (paper, at, outcome, source, candidate) VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(paper) DO UPDATE SET at = ?2, outcome = ?3, source = ?4, candidate = ?5",
            params![id, now(), outcome, source, candidate.map(|c| serde_json::to_string(c).unwrap_or_default())],
        )
        .map_err(db_err)?;
        Ok(())
    }

    /// Two papers are one: the second's copies, tags, lists and note go to the first, and it goes.
    pub fn merge(&self, keep: i64, gone: i64) -> Result<()> {
        if keep == gone {
            return Ok(());
        }
        let mut db = self.db();
        let tx = db.transaction().map_err(db_err)?;
        let (_, mut a, _, edited, ..) = Self::get_ref(&tx, keep)?.ok_or_else(|| Error::Other(crate::t!("library.noPaper")))?;
        let (_, b, b_checked, ..) = Self::get_ref(&tx, gone)?.ok_or_else(|| Error::Other(crate::t!("library.noPaper")))?;
        let doi_from_b = a.doi.is_none() && b.doi.is_some();
        tx.execute("UPDATE papers SET doi = NULL WHERE id = ?1", [gone]).map_err(db_err)?;
        fill_unedited(&mut a, &b, &edited, false);
        Self::write(&tx, keep, &a)?;
        // The key a manuscript may cite the other by, where this one has none yet.
        tx.execute("UPDATE papers SET cite_key = (SELECT cite_key FROM papers WHERE id = ?2) WHERE id = ?1 AND cite_key IS NULL", [keep, gone]).map_err(db_err)?;
        if doi_from_b && b_checked {
            tx.execute("UPDATE papers SET doi_checked = 1 WHERE id = ?1", [keep]).map_err(db_err)?;
        }
        tx.execute("UPDATE copies SET paper = ?1 WHERE paper = ?2", [keep, gone]).map_err(db_err)?;
        tx.execute("INSERT OR IGNORE INTO tags (paper, tag) SELECT ?1, tag FROM tags WHERE paper = ?2", [keep, gone]).map_err(db_err)?;
        tx.execute("INSERT OR IGNORE INTO list_items (list, paper, position, note) SELECT list, ?1, position, note FROM list_items WHERE paper = ?2", [keep, gone]).map_err(db_err)?;
        let note_b: Option<String> = tx.query_row("SELECT body FROM notes WHERE paper = ?1", [gone], |r| r.get(0)).optional().map_err(db_err)?;
        if let Some(nb) = note_b.filter(|n| !n.trim().is_empty()) {
            let na: Option<String> = tx.query_row("SELECT body FROM notes WHERE paper = ?1", [keep], |r| r.get(0)).optional().map_err(db_err)?;
            let body = match na.filter(|n| !n.trim().is_empty()) {
                Some(na) => format!("{na}\n\n{nb}"),
                None => nb,
            };
            tx.execute("INSERT INTO notes (paper, body, updated) VALUES (?1, ?2, ?3) ON CONFLICT(paper) DO UPDATE SET body = ?2, updated = ?3", params![keep, body, now()]).map_err(db_err)?;
        }
        tx.execute("DELETE FROM papers WHERE id = ?1", [gone]).map_err(db_err)?;
        tx.execute("INSERT OR IGNORE INTO dirty (paper) VALUES (?1)", [gone]).map_err(db_err)?;
        Self::touch(&tx, keep)?;
        tx.commit().map_err(db_err)?;
        Ok(())
    }

    /// A PDF is another paper than the one it was taken for: a new paper of its own.
    pub fn split(&self, path: &str) -> Result<i64> {
        let db = self.db();
        let (old, size): (i64, i64) = db.query_row("SELECT paper, size FROM copies WHERE path = ?1", [path], |r| Ok((r.get(0)?, r.get(1)?))).optional().map_err(db_err)?.ok_or_else(|| Error::Other(crate::t!("library.noPaper")))?;
        let _ = size;
        let title = Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned());
        let id = Self::insert(&db, &Ref { title, ..Ref::default() }, "pdf")?;
        db.execute("UPDATE copies SET paper = ?2 WHERE path = ?1", params![path, id]).map_err(db_err)?;
        Self::touch(&db, old)?;
        Ok(id)
    }

    /// A paper removed from the library. One with PDFs in the literature folders would come back
    /// with them, so it is refused.
    pub fn remove(&self, id: i64) -> Result<()> {
        let db = self.db();
        let copies: i64 = db.query_row("SELECT count(*) FROM copies WHERE paper = ?1", [id], |r| r.get(0)).map_err(db_err)?;
        if copies > 0 {
            return Err(Error::Other(crate::t!("library.hasPdf")));
        }
        db.execute("DELETE FROM papers WHERE id = ?1", [id]).map_err(db_err)?;
        Self::touch(&db, id)
    }

    pub fn paper(&self, id: i64) -> Result<Option<Paper>> {
        Ok(self.papers_where("WHERE p.id = ?1", &[&id])?.pop())
    }

    /// Every paper, newest first.
    pub fn papers(&self) -> Result<Vec<Paper>> {
        self.papers_where("", &[])
    }

    pub fn papers_by_id(&self, ids: &[i64]) -> Result<Vec<Paper>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let list = ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",");
        let mut all = self.papers_where(&format!("WHERE p.id IN ({list})"), &[])?;
        let order: HashMap<i64, usize> = ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        all.sort_by_key(|p| order.get(&p.id).copied().unwrap_or(usize::MAX));
        Ok(all)
    }

    fn papers_where(&self, filter: &str, args: &[&dyn rusqlite::ToSql]) -> Result<Vec<Paper>> {
        let db = self.db();
        let mut copies: HashMap<i64, Vec<Copy>> = HashMap::new();
        {
            let mut st = db.prepare("SELECT paper, path, size, cloud FROM copies ORDER BY path").map_err(db_err)?;
            for r in st.query_map([], |r| Ok((r.get::<_, i64>(0)?, Copy { path: r.get(1)?, size: r.get(2)?, cloud: r.get::<_, i64>(3)? != 0 }))).map_err(db_err)?.flatten() {
                copies.entry(r.0).or_default().push(r.1);
            }
        }
        let mut tags: HashMap<i64, Vec<String>> = HashMap::new();
        {
            let mut st = db.prepare("SELECT paper, tag FROM tags ORDER BY tag").map_err(db_err)?;
            for (p, t) in st.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))).map_err(db_err)?.flatten() {
                tags.entry(p).or_default().push(t);
            }
        }
        let mut lists: HashMap<i64, Vec<i64>> = HashMap::new();
        {
            let mut st = db.prepare("SELECT paper, list FROM list_items").map_err(db_err)?;
            for (p, l) in st.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))).map_err(db_err)?.flatten() {
                lists.entry(p).or_default().push(l);
            }
        }
        let notes: HashSet<i64> = {
            let mut st = db.prepare("SELECT paper FROM notes WHERE trim(body) != ''").map_err(db_err)?;
            let rows: HashSet<i64> = st.query_map([], |r| r.get(0)).map_err(db_err)?.flatten().collect();
            rows
        };
        let mut lookups: HashMap<i64, Lookup> = HashMap::new();
        {
            let mut st = db.prepare("SELECT paper, at, outcome, source, candidate FROM lookups").map_err(db_err)?;
            for (p, l) in st
                .query_map([], |r| {
                    let c: Option<String> = r.get(4)?;
                    Ok((r.get::<_, i64>(0)?, Lookup { at: r.get(1)?, outcome: r.get(2)?, source: r.get(3)?, candidate: c.and_then(|c| serde_json::from_str(&c).ok()) }))
                })
                .map_err(db_err)?
                .flatten()
            {
                lookups.insert(p, l);
            }
        }
        let fields = FIELDS.split(", ").map(|f| format!("p.{f}")).collect::<Vec<_>>().join(", ");
        let mut st = db.prepare(&format!("SELECT {fields} FROM papers p {filter} ORDER BY p.added DESC, p.id DESC")).map_err(db_err)?;
        let rows = st.query_map(args, ref_of).map_err(db_err)?;
        Ok(rows
            .flatten()
            .map(|(id, reference, doi_checked, edited, source, added)| Paper {
                id,
                reference,
                doi_checked,
                edited,
                source,
                added,
                copies: copies.remove(&id).unwrap_or_default(),
                tags: tags.remove(&id).unwrap_or_default(),
                lists: lists.remove(&id).unwrap_or_default(),
                has_note: notes.contains(&id),
                lookup: lookups.remove(&id),
            })
            .collect())
    }

    /// The paper a PDF is a copy of.
    pub fn paper_of(&self, path: &str) -> Result<Option<i64>> {
        self.db().query_row("SELECT paper FROM copies WHERE path = ?1", [path], |r| r.get(0)).optional().map_err(db_err)
    }

    pub fn set_tags(&self, id: i64, tags: &[String]) -> Result<()> {
        let mut db = self.db();
        let tx = db.transaction().map_err(db_err)?;
        tx.execute("DELETE FROM tags WHERE paper = ?1", [id]).map_err(db_err)?;
        for t in tags.iter().map(|t| t.trim()).filter(|t| !t.is_empty()) {
            tx.execute("INSERT OR IGNORE INTO tags (paper, tag) VALUES (?1, ?2)", params![id, t]).map_err(db_err)?;
        }
        Self::touch(&tx, id)?;
        tx.commit().map_err(db_err)?;
        Ok(())
    }

    /// Every tag with how many papers have it.
    pub fn all_tags(&self) -> Result<Vec<(String, usize)>> {
        let db = self.db();
        let mut st = db.prepare("SELECT tag, count(*) FROM tags GROUP BY tag ORDER BY count(*) DESC, tag").map_err(db_err)?;
        let rows = st.query_map([], |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as usize))).map_err(db_err)?;
        Ok(rows.flatten().collect())
    }

    /// The paper's brief, at the version it was written at (an earlier distillation is none).
    pub fn brief(&self, id: i64) -> Result<Option<(u32, frds_pro_literature::brief::Brief)>> {
        let row: Option<(u32, String)> = self.db().query_row("SELECT version, body FROM distilled WHERE paper = ?1 AND version >= ?2", params![id, frds_pro_literature::brief::BRIEF_VERSION], |r| Ok((r.get(0)?, r.get(1)?))).optional().map_err(db_err)?;
        Ok(row.and_then(|(v, body)| serde_json::from_str(&body).ok().map(|d| (v, d))))
    }

    pub fn set_brief(&self, id: i64, version: u32, d: &frds_pro_literature::brief::Brief) -> Result<()> {
        let db = self.db();
        let body = serde_json::to_string(d).map_err(|e| Error::Other(e.to_string()))?;
        db.execute(
            "INSERT INTO distilled (paper, version, model, at, body) VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT(paper) DO UPDATE SET version = ?2, model = ?3, at = ?4, body = ?5",
            params![id, version, d.model, now(), body],
        )
        .map_err(db_err)?;
        Self::touch(&db, id)
    }

    /// Every paper's brief, by paper.
    pub fn all_briefs(&self) -> Result<HashMap<i64, frds_pro_literature::brief::Brief>> {
        let db = self.db();
        let mut st = db.prepare(&format!("SELECT paper, body FROM distilled WHERE version >= {}", frds_pro_literature::brief::BRIEF_VERSION)).map_err(db_err)?;
        let rows = st.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))).map_err(db_err)?;
        Ok(rows.flatten().filter_map(|(id, b)| serde_json::from_str(&b).ok().map(|d| (id, d))).collect())
    }

    /// Papers lacking publication details (a DOI, journal or year) never looked up, to find them.
    pub fn details_not_looked_up(&self, most: usize) -> Result<Vec<i64>> {
        let skip = self.not_left_out("id");
        let db = self.db();
        let mut st = db
            .prepare(&format!(
                "SELECT id FROM papers WHERE (doi IS NULL OR doi = '' OR venue IS NULL OR venue = '' OR year IS NULL) \
                 AND title IS NOT NULL AND title <> '' AND id NOT IN (SELECT paper FROM lookups){skip} ORDER BY id LIMIT ?1"
            ))
            .map_err(db_err)?;
        let rows = st.query_map([most as i64], |r| r.get::<_, i64>(0)).map_err(db_err)?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(db_err)
    }

    /// Every brief to be written again (the instructions changed): each kept until its new one is
    /// written, and counted as not done.
    pub fn brief_again(&self) -> Result<()> {
        self.set_setting(AGAIN, Some(&now().to_string()))
    }

    /// Briefs written before this are to be written again.
    fn again(&self) -> i64 {
        self.setting(AGAIN).and_then(|x| x.parse().ok()).unwrap_or(0)
    }

    /// The sources left out of the library (folders, or `IMPORTED`): their papers are kept, and
    /// their PDFs kept up to date, but they are not shown, briefed or looked up.
    pub fn sources_off(&self) -> Vec<String> {
        self.setting(SOURCES_OFF).and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default()
    }

    /// Put a source back in the library, or leave it out.
    pub fn set_source_on(&self, source: &str, on: bool) -> Result<()> {
        let mut off = self.sources_off();
        off.retain(|s| s != source);
        if !on {
            off.push(source.to_string());
            off.sort();
        }
        let v = serde_json::to_string(&off).unwrap_or_default();
        self.set_setting(SOURCES_OFF, (!off.is_empty()).then_some(v.as_str()))
    }

    /// The papers left out: those whose every PDF is in a source left out, and that are not also
    /// imported from BibTeX with that source in the library (a paper that is neither, its PDFs
    /// gone, stays). Nothing is read when no source is left out.
    pub fn left_out(&self) -> Result<HashSet<i64>> {
        let off = self.sources_off();
        if off.is_empty() {
            return Ok(HashSet::new());
        }
        let imported_off = off.iter().any(|s| s == IMPORTED);
        let folders: Vec<&String> = off.iter().filter(|s| *s != IMPORTED).collect();
        let db = self.db();
        // Each paper's sources: (any copy in the library, any copy left out, imported).
        let mut of: HashMap<i64, (bool, bool, bool)> = HashMap::new();
        let mut st = db.prepare("SELECT paper, path FROM copies").map_err(db_err)?;
        for (paper, path) in st.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))).map_err(db_err)?.flatten() {
            let e = of.entry(paper).or_default();
            if folders.iter().any(|f| crate::literature::under(&path, f)) {
                e.1 = true;
            } else {
                e.0 = true;
            }
        }
        let mut st = db.prepare("SELECT id FROM papers WHERE source = 'bibtex'").map_err(db_err)?;
        for id in st.query_map([], |r| r.get::<_, i64>(0)).map_err(db_err)?.flatten() {
            of.entry(id).or_default().2 = true;
        }
        Ok(of
            .into_iter()
            .filter(|(_, (kept, gone, imported))| !kept && (*gone || *imported) && (!imported || imported_off))
            .map(|(id, _)| id)
            .collect())
    }

    /// `AND <column> NOT IN (…)` for the papers left out, or nothing.
    fn not_left_out(&self, column: &str) -> String {
        let out = self.left_out().unwrap_or_default();
        if out.is_empty() {
            return String::new();
        }
        let ids: Vec<String> = out.iter().map(|i| i.to_string()).collect();
        format!(" AND {column} NOT IN ({})", ids.join(","))
    }

    /// Papers with a PDF on this computer without a brief at `version`, with the PDF: at most `most`.
    /// A paper left out of the library is not briefed.
    pub fn to_brief(&self, version: u32, most: usize) -> Result<Vec<(i64, String)>> {
        let again = self.again();
        let skip = self.not_left_out("c.paper");
        let db = self.db();
        let mut st = db
            .prepare(&format!(
                "SELECT c.paper, min(c.path) FROM copies c LEFT JOIN distilled d ON d.paper = c.paper \
                 WHERE c.cloud = 0 AND (d.paper IS NULL OR d.version < ?1 OR d.at < ?3){skip} GROUP BY c.paper ORDER BY c.paper LIMIT ?2"
            ))
            .map_err(db_err)?;
        let rows = st.query_map(params![version, most as i64, again], |r| Ok((r.get(0)?, r.get(1)?))).map_err(db_err)?;
        Ok(rows.flatten().collect())
    }

    /// A paper's PDF on this computer (not only in the cloud), if it has one.
    pub fn copy_of(&self, id: i64) -> Result<Option<String>> {
        self.db().query_row("SELECT min(path) FROM copies WHERE paper = ?1 AND cloud = 0", [id], |r| r.get(0)).map_err(db_err)
    }

    /// How many papers with a PDF here have a brief at `version`, of how many.
    pub fn brief_count(&self, version: u32) -> Result<(usize, usize)> {
        let again = self.again();
        let (a, b) = (self.not_left_out("c.paper"), self.not_left_out("paper"));
        self.db()
            .query_row(
                &format!(
                    "SELECT (SELECT count(DISTINCT c.paper) FROM copies c JOIN distilled d ON d.paper = c.paper WHERE c.cloud = 0 AND d.version >= ?1 AND d.at >= ?2{a}), \
                            (SELECT count(DISTINCT paper) FROM copies WHERE cloud = 0{b})"
                ),
                params![version, again],
                |r| Ok((r.get::<_, i64>(0)? as usize, r.get::<_, i64>(1)? as usize)),
            )
            .map_err(db_err)
    }

    pub fn note(&self, id: i64) -> Result<String> {
        Ok(self.db().query_row("SELECT body FROM notes WHERE paper = ?1", [id], |r| r.get(0)).optional().map_err(db_err)?.unwrap_or_default())
    }

    pub fn set_note(&self, id: i64, body: &str) -> Result<()> {
        let db = self.db();
        if body.trim().is_empty() {
            db.execute("DELETE FROM notes WHERE paper = ?1", [id]).map_err(db_err)?;
        } else {
            db.execute("INSERT INTO notes (paper, body, updated) VALUES (?1, ?2, ?3) ON CONFLICT(paper) DO UPDATE SET body = ?2, updated = ?3", params![id, body, now()]).map_err(db_err)?;
        }
        Self::touch(&db, id)
    }

    pub fn lists(&self) -> Result<Vec<List>> {
        let db = self.db();
        let mut st = db.prepare("SELECT l.id, l.name, l.note, (SELECT count(*) FROM list_items i WHERE i.list = l.id) FROM lists l ORDER BY l.name COLLATE NOCASE").map_err(db_err)?;
        let rows = st.query_map([], |r| Ok(List { id: r.get(0)?, name: r.get(1)?, note: r.get(2)?, papers: r.get::<_, i64>(3)? as usize })).map_err(db_err)?;
        Ok(rows.flatten().collect())
    }

    pub fn create_list(&self, name: &str) -> Result<i64> {
        let name = name.trim();
        if name.is_empty() {
            return Err(Error::Other(crate::t!("library.listName")));
        }
        let db = self.db();
        db.execute("INSERT INTO lists (name, created) VALUES (?1, ?2)", params![name, now()]).map_err(db_err)?;
        Ok(db.last_insert_rowid())
    }

    pub fn update_list(&self, id: i64, name: &str, note: &str) -> Result<()> {
        let name = name.trim();
        if name.is_empty() {
            return Err(Error::Other(crate::t!("library.listName")));
        }
        let db = self.db();
        db.execute("UPDATE lists SET name = ?2, note = ?3 WHERE id = ?1", params![id, name, note]).map_err(db_err)?;
        let mut st = db.prepare("SELECT paper FROM list_items WHERE list = ?1").map_err(db_err)?;
        let papers: Vec<i64> = st.query_map([id], |r| r.get(0)).map_err(db_err)?.flatten().collect();
        for p in papers {
            Self::touch(&db, p)?;
        }
        Ok(())
    }

    /// A list removed; its papers stay in the library.
    pub fn remove_list(&self, id: i64) -> Result<()> {
        let db = self.db();
        let mut st = db.prepare("SELECT paper FROM list_items WHERE list = ?1").map_err(db_err)?;
        let papers: Vec<i64> = st.query_map([id], |r| r.get(0)).map_err(db_err)?.flatten().collect();
        drop(st);
        db.execute("DELETE FROM lists WHERE id = ?1", [id]).map_err(db_err)?;
        for p in papers {
            Self::touch(&db, p)?;
        }
        Ok(())
    }

    /// Papers put at the end of a list (those in it already stay where they are).
    pub fn add_to_list(&self, list: i64, papers: &[i64]) -> Result<()> {
        let mut db = self.db();
        let tx = db.transaction().map_err(db_err)?;
        let mut last: f64 = tx.query_row("SELECT COALESCE(max(position), 0) FROM list_items WHERE list = ?1", [list], |r| r.get(0)).map_err(db_err)?;
        for p in papers {
            last += 1000.0;
            tx.execute("INSERT OR IGNORE INTO list_items (list, paper, position) VALUES (?1, ?2, ?3)", params![list, p, last]).map_err(db_err)?;
            Self::touch(&tx, *p)?;
        }
        tx.commit().map_err(db_err)?;
        Ok(())
    }

    pub fn remove_from_list(&self, list: i64, papers: &[i64]) -> Result<()> {
        let db = self.db();
        for p in papers {
            db.execute("DELETE FROM list_items WHERE list = ?1 AND paper = ?2", params![list, p]).map_err(db_err)?;
            Self::touch(&db, *p)?;
        }
        Ok(())
    }

    /// A list's papers in order, each with its note in the list.
    pub fn list_items(&self, list: i64) -> Result<Vec<ListItem>> {
        let db = self.db();
        let mut st = db.prepare("SELECT paper, note FROM list_items WHERE list = ?1 ORDER BY position").map_err(db_err)?;
        let rows = st.query_map([list], |r| Ok(ListItem { paper: r.get(0)?, note: r.get(1)? })).map_err(db_err)?;
        Ok(rows.flatten().collect())
    }

    /// A list's papers put in this order.
    pub fn order_list(&self, list: i64, papers: &[i64]) -> Result<()> {
        let mut db = self.db();
        let tx = db.transaction().map_err(db_err)?;
        for (i, p) in papers.iter().enumerate() {
            tx.execute("UPDATE list_items SET position = ?3 WHERE list = ?1 AND paper = ?2", params![list, p, (i as f64 + 1.0) * 1000.0]).map_err(db_err)?;
        }
        tx.commit().map_err(db_err)?;
        Ok(())
    }

    pub fn set_item_note(&self, list: i64, paper: i64, note: &str) -> Result<()> {
        self.db().execute("UPDATE list_items SET note = ?3 WHERE list = ?1 AND paper = ?2", params![list, paper, note]).map_err(db_err)?;
        Ok(())
    }

    /// The citation keys of papers, made once and kept, unique in the library.
    /// (Their letters after a key already taken are `key_suffix`'s.)
    pub fn cite_keys(&self, ids: &[i64]) -> Result<Vec<(String, Ref)>> {
        let papers = self.papers_by_id(ids)?;
        let db = self.db();
        let mut taken: HashSet<String> = {
            let mut st = db.prepare("SELECT cite_key FROM papers WHERE cite_key IS NOT NULL").map_err(db_err)?;
            let keys: HashSet<String> = st.query_map([], |r| r.get(0)).map_err(db_err)?.flatten().collect();
            keys
        };
        let mut out = Vec::new();
        for p in papers {
            let have: Option<String> = db.query_row("SELECT cite_key FROM papers WHERE id = ?1", [p.id], |r| r.get(0)).map_err(db_err)?;
            let key = match have {
                Some(k) => k,
                None => {
                    let base = library::cite_key(&p.reference);
                    let mut k = base.clone();
                    let mut n = 0usize;
                    while taken.contains(&k) {
                        k = format!("{base}{}", key_suffix(n));
                        n += 1;
                    }
                    taken.insert(k.clone());
                    db.execute("UPDATE papers SET cite_key = ?2 WHERE id = ?1", params![p.id, k]).map_err(db_err)?;
                    k
                }
            };
            out.push((key, p.reference));
        }
        Ok(out)
    }

    /// The papers whose search entries are out of date, taken off the list, with any taken before and not
    /// written (`written` was never told of them). A change made meanwhile marks its paper anew.
    pub fn take_dirty(&self) -> Result<Vec<i64>> {
        let mut db = self.db();
        let tx = db.transaction().map_err(db_err)?;
        tx.execute("INSERT OR IGNORE INTO doing (paper) SELECT paper FROM dirty", []).map_err(db_err)?;
        tx.execute("DELETE FROM dirty", []).map_err(db_err)?;
        let ids: Vec<i64> = {
            let mut st = tx.prepare("SELECT paper FROM doing").map_err(db_err)?;
            let rows = st.query_map([], |r| r.get(0)).map_err(db_err)?;
            rows.flatten().collect()
        };
        tx.commit().map_err(db_err)?;
        Ok(ids)
    }

    /// These papers' search entries are written: they are no longer waiting.
    pub fn written(&self, ids: &[i64]) -> Result<()> {
        let mut db = self.db();
        let tx = db.transaction().map_err(db_err)?;
        for id in ids {
            tx.execute("DELETE FROM doing WHERE paper = ?1", [id]).map_err(db_err)?;
        }
        tx.commit().map_err(db_err)
    }

    /// Every paper's search entry is out of date (the index is new).
    pub fn all_dirty(&self) -> Result<()> {
        self.db().execute("INSERT OR IGNORE INTO dirty (paper) SELECT id FROM papers", []).map_err(db_err)?;
        Ok(())
    }

    pub fn setting(&self, k: &str) -> Option<String> {
        self.db().query_row("SELECT v FROM settings WHERE k = ?1", [k], |r| r.get(0)).optional().ok().flatten()
    }

    pub fn set_setting(&self, k: &str, v: Option<&str>) -> Result<()> {
        let db = self.db();
        match v {
            Some(v) => db.execute("INSERT INTO settings (k, v) VALUES (?1, ?2) ON CONFLICT(k) DO UPDATE SET v = ?2", params![k, v]),
            None => db.execute("DELETE FROM settings WHERE k = ?1", [k]),
        }
        .map_err(db_err)?;
        Ok(())
    }
}

/// The letters put after a citation key already taken: a to z, then aa, ab and on, as a spreadsheet names its
/// columns, so the twenty-eighth paper of an author and year gets letters still, not the signs after `z`.
fn key_suffix(mut n: usize) -> String {
    let mut out = Vec::new();
    loop {
        out.push(b'a' + (n % 26) as u8);
        if n < 26 {
            break;
        }
        n = n / 26 - 1;
    }
    out.reverse();
    String::from_utf8(out).unwrap_or_default()
}

/// The fields of `b` that differ from `a`.
fn changed_fields(a: &Ref, b: &Ref) -> Vec<String> {
    let mut out = Vec::new();
    let mut f = |name: &str, x: bool| {
        if x {
            out.push(name.to_string());
        }
    };
    f("title", a.title != b.title);
    f("authors", a.authors != b.authors);
    f("year", a.year != b.year);
    f("venue", a.venue != b.venue);
    f("doi", a.doi != b.doi);
    f("abstract", a.abstract_ != b.abstract_);
    f("kind", a.kind != b.kind);
    f("volume", a.volume != b.volume);
    f("issue", a.issue != b.issue);
    f("pages", a.pages != b.pages);
    f("url", a.url != b.url);
    out
}

/// `found`'s values into `have`: those the user did not type, and with `replace` false only where
/// `have` has none.
fn fill_unedited(have: &mut Ref, found: &Ref, edited: &[String], replace: bool) {
    let keep = |f: &str| edited.iter().any(|e| e == f);
    macro_rules! opt {
        ($field:ident, $name:expr) => {
            if !keep($name) && found.$field.is_some() && (replace || have.$field.as_ref().is_none_or(|v| v.to_string().trim().is_empty())) {
                have.$field.clone_from(&found.$field);
            }
        };
    }
    opt!(title, "title");
    opt!(year, "year");
    opt!(venue, "venue");
    opt!(doi, "doi");
    opt!(abstract_, "abstract");
    opt!(kind, "kind");
    opt!(volume, "volume");
    opt!(issue, "issue");
    opt!(pages, "pages");
    opt!(url, "url");
    if !keep("authors") && !found.authors.is_empty() && (replace || have.authors.is_empty()) {
        have.authors.clone_from(&found.authors);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_two_files_give_different_papers_stays_with_the_first() {
        let r = Records::in_memory();
        let entry = |title: &str| BibEntry { key: "smith2020".into(), reference: Ref { title: Some(title.into()), authors: vec!["Smith, Ann".into()], year: Some(2020), ..Ref::default() } };
        r.import(&[entry("Made-up banks and their lending")], 0).unwrap();
        r.import(&[entry("An unrelated study of made-up funds")], 0).unwrap();
        let ids: Vec<i64> = r.papers().unwrap().iter().map(|p| p.id).collect();
        let mut keys: Vec<String> = r.cite_keys(&ids).unwrap().into_iter().map(|k| k.0).collect();
        keys.sort();
        assert_eq!(keys, ["smith2020", "smith2020a"]);
    }

    #[test]
    fn a_taken_keys_letters_run_past_z() {
        let got: Vec<String> = [0, 1, 25, 26, 27, 51, 52, 701, 702].iter().map(|&n| key_suffix(n)).collect();
        assert_eq!(got, ["a", "b", "z", "aa", "ab", "az", "ba", "zz", "aaa"]);
    }

    fn pdf(path: &str, title: &str, doi: Option<&str>) -> Pdf {
        Pdf { path: path.into(), size: 10, mtime: 1, title: Some(title.into()), authors: Some("Ann Smith; Bob Jones".into()), year: Some(2019), doi: doi.map(str::to_string), ..Default::default() }
    }

    const ROOT: &str = "/made-up/lit";

    #[test]
    fn a_pdf_is_a_copy_of_its_paper_and_two_copies_are_one_paper() {
        let r = Records::in_memory();
        let a = pdf("/made-up/lit/a.pdf", "Stress tests and bank lending decisions", Some("10.1000/made.1"));
        let b = pdf("/made-up/lit/old/a-wp.pdf", "Stress Tests and Bank Lending Decisions", None);
        let s = r.sync(&[a.clone(), b.clone()], &[ROOT.into()], |_| None).unwrap();
        assert_eq!((s.added, s.copies), (1, 2));
        let papers = r.papers().unwrap();
        assert_eq!(papers.len(), 1);
        assert_eq!(papers[0].copies.len(), 2);
        assert_eq!(papers[0].reference.authors, vec!["Smith, Ann".to_string(), "Jones, Bob".to_string()]);
        assert_eq!(papers[0].reference.doi.as_deref(), Some("10.1000/made.1"));
        assert!(!papers[0].doi_checked, "a DOI read from a PDF is not yet known to be the paper's");
        // Unchanged, nothing happens.
        let s = r.sync(&[a, b], &[ROOT.into()], |_| None).unwrap();
        assert_eq!((s.added, s.copies, s.gone), (0, 0, 0));
    }

    #[test]
    fn a_source_left_out_hides_its_papers_from_briefs_and_lookups_and_keeps_them() {
        let r = Records::in_memory();
        let other = "/made-up/elsewhere";
        let a = pdf("/made-up/lit/a.pdf", "Stress tests and bank lending decisions", None);
        let b = pdf("/made-up/elsewhere/b.pdf", "Deposit insurance and bank runs", None);
        let both = pdf("/made-up/elsewhere/c.pdf", "Leverage cycles and the anxious economy", None);
        let both_here = pdf("/made-up/lit/c-copy.pdf", "Leverage cycles and the anxious economy", None);
        r.sync(&[a, b, both, both_here], &[ROOT.into(), other.into()], |_| None).unwrap();
        let imported = r.add(&Ref { title: Some("A paper from BibTeX".into()), ..Default::default() }, "bibtex").unwrap();
        let id_of = |t: &str| r.papers().unwrap().into_iter().find(|p| p.reference.title.as_deref() == Some(t)).unwrap().id;
        assert!(r.left_out().unwrap().is_empty());
        assert_eq!(r.to_brief(1, 10).unwrap().len(), 3);
        r.set_source_on(other, false).unwrap();
        assert_eq!(r.sources_off(), [other]);
        // Only the paper whose every PDF is there is left out; one with a copy in the library stays.
        assert_eq!(r.left_out().unwrap(), HashSet::from([id_of("Deposit insurance and bank runs")]));
        assert_eq!(r.to_brief(1, 10).unwrap().len(), 2);
        assert_eq!(r.brief_count(1).unwrap(), (0, 2));
        assert!(!r.details_not_looked_up(10).unwrap().contains(&id_of("Deposit insurance and bank runs")));
        r.set_source_on(IMPORTED, false).unwrap();
        assert!(r.left_out().unwrap().contains(&imported));
        assert!(!r.details_not_looked_up(10).unwrap().contains(&imported));
        // Put back, everything is as it was, and the papers were never gone.
        r.set_source_on(other, true).unwrap();
        r.set_source_on(IMPORTED, true).unwrap();
        assert!(r.sources_off().is_empty());
        assert!(r.left_out().unwrap().is_empty());
        assert_eq!(r.papers().unwrap().len(), 4);
    }

    #[test]
    fn a_moved_pdf_keeps_its_paper_tags_and_note() {
        let r = Records::in_memory();
        let hash = |_: &Path| Some("abc".to_string());
        r.sync(&[pdf("/made-up/lit/a.pdf", "Short", None)], &[ROOT.into()], hash).unwrap();
        let id = r.papers().unwrap()[0].id;
        r.set_tags(id, &["liquidity".into()]).unwrap();
        r.set_note(id, "Read again for the instrument.").unwrap();
        // The file is moved: its old path no longer exists on disk, the new one has the same hash.
        let s = r.sync(&[pdf("/made-up/lit/moved/b.pdf", "Short", None)], &[ROOT.into()], hash).unwrap();
        assert_eq!((s.added, s.gone), (0, 1));
        let papers = r.papers().unwrap();
        assert_eq!(papers.len(), 1);
        assert_eq!(papers[0].id, id);
        assert_eq!(papers[0].tags, vec!["liquidity".to_string()]);
        assert_eq!(r.note(id).unwrap(), "Read again for the instrument.");
        assert_eq!(papers[0].copies[0].path, "/made-up/lit/moved/b.pdf");
    }

    #[test]
    fn a_doi_a_pdf_cites_does_not_join_two_papers() {
        let r = Records::in_memory();
        r.sync(&[pdf("/made-up/lit/a.pdf", "Stress tests and bank lending decisions", Some("10.1000/made.1"))], &[ROOT.into()], |_| None).unwrap();
        r.sync(&[pdf("/made-up/lit/b.pdf", "Mutual fund flows and the cross section of returns", Some("10.1000/made.1"))], &[ROOT.into()], |_| None).unwrap();
        let papers = r.papers().unwrap();
        assert_eq!(papers.len(), 2);
        assert_eq!(papers.iter().filter(|p| p.reference.doi.is_some()).count(), 1, "the DOI stays with one paper");
    }

    #[test]
    fn a_pdf_gone_leaves_its_paper_without_a_copy() {
        let r = Records::in_memory();
        r.sync(&[pdf("/made-up/lit/a.pdf", "Stress tests and bank lending decisions", None)], &[ROOT.into()], |_| None).unwrap();
        let s = r.sync(&[], &[ROOT.into()], |_| None).unwrap();
        assert_eq!(s.gone, 1);
        let p = &r.papers().unwrap()[0];
        assert!(p.copies.is_empty());
        r.remove(p.id).unwrap();
        assert!(r.papers().unwrap().is_empty());
    }

    #[test]
    fn a_paper_with_a_pdf_cannot_be_removed() {
        let r = Records::in_memory();
        r.sync(&[pdf("/made-up/lit/a.pdf", "Stress tests and bank lending decisions", None)], &[ROOT.into()], |_| None).unwrap();
        assert!(r.remove(r.papers().unwrap()[0].id).is_err());
    }

    #[test]
    fn bibtex_entries_join_the_papers_they_are_and_add_the_rest() {
        let r = Records::in_memory();
        r.sync(&[pdf("/made-up/lit/a.pdf", "Stress tests and bank lending decisions", None)], &[ROOT.into()], |_| None).unwrap();
        let (entries, skipped) = library::read_bibtex(
            "@article{smith2019, title={Stress Tests and Bank Lending Decisions}, author={Smith, Ann}, journal={Journal of Made-up Finance}, year={2019}, doi={10.1000/made.9}}\n@article{lee2020, title={Another made up paper about banks}, author={Lee, C.}, year={2020}}\n",
        );
        let out = r.import(&entries, skipped).unwrap();
        assert_eq!((out.added, out.matched), (1, 1));
        let papers = r.papers().unwrap();
        assert_eq!(papers.len(), 2);
        let a = papers.iter().find(|p| !p.copies.is_empty()).unwrap();
        assert_eq!(a.reference.venue.as_deref(), Some("Journal of Made-up Finance"), "filled where it had none");
        assert_eq!(a.reference.doi.as_deref(), Some("10.1000/made.9"));
        let b = papers.iter().find(|p| p.copies.is_empty()).unwrap();
        assert_eq!(b.source, "bibtex");
        // Its key is kept for export.
        let keys = r.cite_keys(&[b.id, a.id]).unwrap();
        assert_eq!(keys[0].0, "lee2020");
        assert_eq!(keys[1].0, "smith2019");
    }

    #[test]
    fn what_the_user_typed_is_never_replaced_by_a_lookup() {
        let r = Records::in_memory();
        r.sync(&[pdf("/made-up/lit/a.pdf", "stress tests bank lending dec", None)], &[ROOT.into()], |_| None).unwrap();
        let id = r.papers().unwrap()[0].id;
        let mut mine = r.paper(id).unwrap().unwrap().reference;
        mine.venue = Some("My own venue".into());
        r.edit(id, &mine).unwrap();
        let found = Ref { title: Some("Stress Tests and Bank Lending Decisions".into()), venue: Some("Journal of Made-up Finance".into()), doi: Some("10.1000/made.2".into()), year: Some(2020), ..Ref::default() };
        r.take_lookup(id, &found, "crossref").unwrap();
        let p = r.paper(id).unwrap().unwrap();
        assert_eq!(p.reference.title.as_deref(), Some("Stress Tests and Bank Lending Decisions"), "a PDF's title is replaced");
        assert_eq!(p.reference.venue.as_deref(), Some("My own venue"), "the user's is kept");
        assert_eq!(p.reference.year, Some(2020));
        assert!(p.doi_checked);
        assert_eq!(p.lookup.unwrap().outcome, "found");
    }

    #[test]
    fn lists_keep_their_order_and_merging_keeps_everything() {
        let r = Records::in_memory();
        let a = r.add(&Ref { title: Some("Paper one about made up banks".into()), ..Ref::default() }, "manual").unwrap();
        let b = r.add(&Ref { title: Some("Paper two about made up funds".into()), ..Ref::default() }, "manual").unwrap();
        let c = r.add(&Ref { title: Some("Paper two about made up funds again".into()), doi: Some("10.1000/made.3".into()), ..Ref::default() }, "manual").unwrap();
        let l = r.create_list("Reading for the seminar").unwrap();
        r.add_to_list(l, &[a, b]).unwrap();
        r.order_list(l, &[b, a]).unwrap();
        assert_eq!(r.list_items(l).unwrap().iter().map(|i| i.paper).collect::<Vec<_>>(), vec![b, a]);
        r.set_item_note(l, a, "start here").unwrap();
        r.set_tags(c, &["funds".into()]).unwrap();
        r.set_note(b, "mine").unwrap();
        r.set_note(c, "theirs").unwrap();
        let cited = r.cite_keys(&[c]).unwrap()[0].0.clone();
        r.merge(b, c).unwrap();
        assert_eq!(r.cite_keys(&[b]).unwrap()[0].0, cited, "the key the other was cited by is kept");
        let p = r.paper(b).unwrap().unwrap();
        assert_eq!(p.tags, vec!["funds".to_string()]);
        assert_eq!(p.reference.doi.as_deref(), Some("10.1000/made.3"));
        assert_eq!(r.note(b).unwrap(), "mine\n\ntheirs");
        assert!(r.paper(c).unwrap().is_none());
        assert_eq!(r.lists().unwrap()[0].papers, 2);
        r.remove_list(l).unwrap();
        assert_eq!(r.papers().unwrap().len(), 2, "a list's papers stay");
    }

    #[test]
    fn changes_mark_papers_for_the_index() {
        let r = Records::in_memory();
        let a = r.add(&Ref { title: Some("Paper one about made up banks".into()), ..Ref::default() }, "manual").unwrap();
        assert_eq!(r.take_dirty().unwrap(), vec![a]);
        // Taken and not written (frds closed, or the index failed): still waiting.
        assert_eq!(r.take_dirty().unwrap(), vec![a]);
        r.written(&[a]).unwrap();
        assert!(r.take_dirty().unwrap().is_empty());
        r.set_tags(a, &["x".into()]).unwrap();
        assert_eq!(r.take_dirty().unwrap(), vec![a]);
    }

    use std::time::Duration;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("frds-records-{name}-{}-{}", std::process::id(), now()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_damaged_or_newer_file_is_left_as_it_is_and_can_be_mended_from_a_backup() {
        let dir = scratch("mend");
        let file = dir.join("papers.sqlite");
        // A library with a paper, backed up today.
        let r = Records::open(&file).unwrap();
        r.add(&Ref { title: Some("Kept in the backup".into()), ..Default::default() }, "manual").unwrap();
        r.back_up(None).unwrap();
        r.back_up(None).unwrap();
        drop(r);
        assert_eq!(Records::backups(&file).len(), 1, "one a day");
        // Damaged: not opened, not changed.
        std::fs::write(&file, b"not a database at all, but the user's").unwrap();
        assert!(Records::open(&file).is_err());
        assert!(!Records::is_newer(&file));
        assert_eq!(std::fs::read(&file).unwrap(), b"not a database at all, but the user's");
        // The stand-in holds nothing; restored from the backup, the paper is back.
        let r = Records::stand_in();
        assert!(r.papers().unwrap().is_empty());
        std::fs::copy(&Records::backups(&file)[0].1, &file).unwrap();
        r.reopen(&file).unwrap();
        assert_eq!(r.papers().unwrap()[0].reference.title.as_deref(), Some("Kept in the backup"));
        drop(r);
        // Saved by a newer frds: not opened, not changed, said so.
        let db = Connection::open(&file).unwrap();
        db.execute_batch("PRAGMA user_version = 99").unwrap();
        drop(db);
        let before = std::fs::read(&file).unwrap();
        assert!(Records::open(&file).is_err());
        assert!(Records::is_newer(&file));
        assert_eq!(std::fs::read(&file).unwrap(), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn seven_daily_backups_are_kept_and_one_is_made_before_the_format_changes() {
        let dir = scratch("backups");
        let file = dir.join("papers.sqlite");
        std::fs::create_dir_all(dir.join("library-backups")).unwrap();
        for d in 1..=9 {
            std::fs::write(dir.join("library-backups").join(format!("papers-2020-01-0{d}.sqlite")), b"old").unwrap();
        }
        let r = Records::open(&file).unwrap();
        r.back_up(None).unwrap();
        let names: Vec<String> = Records::backups(&file).into_iter().map(|b| b.0).collect();
        assert_eq!(names.len(), 7, "{names:?}");
        assert!(names[0].starts_with("papers-20") && !names.contains(&"papers-2020-01-01".to_string()), "{names:?}");
        drop(r);
        // An older format: backed up as it was before it is brought up to date.
        let db = Connection::open(&file).unwrap();
        db.execute_batch("PRAGMA user_version = 0").unwrap();
        drop(db);
        if VERSION > 1 {
            let db = Connection::open(&file).unwrap();
            db.execute_batch(&format!("PRAGMA user_version = {}", VERSION - 1)).unwrap();
            drop(db);
            Records::open(&file).unwrap();
            assert!(dir.join("library-backups").join(format!("before-v{VERSION}.sqlite")).exists());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A library made before papers taken for the index were kept (no `doing` list) gains it when opened.
    #[test]
    fn a_library_from_before_keeps_papers_waiting_too() {
        let dir = scratch("before-doing");
        let file = dir.join("papers.sqlite");
        let r = Records::open(&file).unwrap();
        let a = r.add(&Ref { title: Some("Made before".into()), ..Default::default() }, "manual").unwrap();
        drop(r);
        let db = Connection::open(&file).unwrap();
        db.execute_batch("DROP TABLE doing").unwrap();
        drop(db);
        let r = Records::open(&file).unwrap();
        assert_eq!(r.take_dirty().unwrap(), vec![a]);
        assert_eq!(r.take_dirty().unwrap(), vec![a]);
        r.written(&[a]).unwrap();
        assert!(r.take_dirty().unwrap().is_empty());
        drop(r);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_backup_that_fails_leaves_the_one_before() {
        let dir = scratch("backup-fails");
        let file = dir.join("papers.sqlite");
        let r = Records::open(&file).unwrap();
        r.add(&Ref { title: Some("Backed up".into()), ..Default::default() }, "manual").unwrap();
        r.back_up(None).unwrap();
        let (_, kept) = Records::backups(&file).remove(0);
        let before = std::fs::read(&kept).unwrap();
        // The records' file damaged under them: the backup fails, the one before is as it was.
        drop(r);
        std::fs::write(&file, b"damaged").unwrap();
        let broken = Records { db: Mutex::new(Connection::open(&file).unwrap()), file: Mutex::new(Some(file.clone())) };
        assert!(broken.back_up(Some(Duration::ZERO)).is_err());
        assert_eq!(std::fs::read(&kept).unwrap(), before);
        assert_eq!(Records::backups(&file).len(), 1, "nothing half-made is listed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_paper_lacking_its_details_never_looked_up_is_found_to_look_up_once() {
        let r = Records::in_memory();
        r.sync(&[pdf("/made-up/lit/a.pdf", "Branch closures and lending", Some("10.1111/made.up.1")), pdf("/made-up/lit/b.pdf", "No DOI here", None)], &[ROOT.into()], |_| None).unwrap();
        let ids = r.details_not_looked_up(10).unwrap();
        assert_eq!(ids.len(), 2, "both lack a journal");
        r.db().execute("UPDATE papers SET venue = 'Journal of Made-Up Finance', year = 2001 WHERE doi IS NOT NULL", []).unwrap();
        assert_eq!(r.details_not_looked_up(10).unwrap().len(), 1, "a paper with its DOI, journal and year is not");
        let left = r.details_not_looked_up(10).unwrap()[0];
        r.db().execute("INSERT INTO lookups (paper, at, outcome, source, candidate) VALUES (?1, 0, 'notFound', NULL, NULL)", [left]).unwrap();
        assert!(r.details_not_looked_up(10).unwrap().is_empty(), "a paper looked up once is not looked up again");
    }

    #[test]
    fn a_brief_is_kept_with_the_paper_and_written_again_at_a_new_version() {
        use frds_pro_literature::brief::{Brief, BRIEF_VERSION as V};
        let r = Records::in_memory();
        r.sync(&[pdf("/made-up/lit/a.pdf", "Branch closures and lending", None)], &[ROOT.into()], |_| None).unwrap();
        let id = r.papers().unwrap()[0].id;
        assert_eq!(r.to_brief(V, 10).unwrap(), vec![(id, "/made-up/lit/a.pdf".to_string())]);
        assert_eq!(r.brief_count(V).unwrap(), (0, 1));
        // An earlier distillation is not a brief, and is written again.
        r.db().execute("INSERT INTO distilled (paper, version, model, at, body) VALUES (?1, 1, 'm', 0, '{\"kind\":\"empirical\"}')", [id]).unwrap();
        assert_eq!(r.brief(id).unwrap(), None);
        assert_eq!(r.to_brief(V, 10).unwrap().len(), 1);
        let d = Brief { tldr: "Closures cut lending.".into(), model: "m".into(), ..Brief::default() };
        r.set_brief(id, V, &d).unwrap();
        assert_eq!(r.brief(id).unwrap(), Some((V, d.clone())));
        assert_eq!(r.all_briefs().unwrap().get(&id), Some(&d));
        assert!(r.to_brief(V, 10).unwrap().is_empty());
        assert_eq!(r.brief_count(V).unwrap(), (1, 1));
        assert_eq!(r.to_brief(V + 1, 10).unwrap().len(), 1, "a new version asks again");
        // Every brief written again (the instructions changed): kept until its new one is written.
        r.db().execute("UPDATE distilled SET at = 0", []).unwrap();
        r.brief_again().unwrap();
        assert_eq!(r.to_brief(V, 10).unwrap().len(), 1);
        assert_eq!(r.brief_count(V).unwrap(), (0, 1));
        assert_eq!(r.brief(id).unwrap(), Some((V, d.clone())), "still shown");
        r.set_brief(id, V, &d).unwrap();
        assert!(r.to_brief(V, 10).unwrap().is_empty());
        assert_eq!(r.brief_count(V).unwrap(), (1, 1));
    }

    #[test]
    fn a_title_guessed_from_a_pdf_gives_way_to_the_one_printed_but_not_to_a_lookup_or_the_user() {
        use frds_pro_literature::brief::Printed;
        let r = Records::in_memory();
        r.sync(&[pdf("/made-up/lit/a.pdf", "NBER WORKING PAPER SERIES", None), pdf("/made-up/lit/b.pdf", "Journal of Made-Up Studies", None)], &[ROOT.into()], |_| None).unwrap();
        let ids: Vec<i64> = r.papers().unwrap().iter().map(|p| p.id).collect();
        let printed = Printed { title: "Branch Closures and Small Business Lending".into(), authors: vec!["Ann Smith".into(), "Bob Jones".into()], year: 2017, journal: "Journal of Made-Up Finance".into() };
        assert!(r.take_printed(ids[0], &printed).unwrap());
        let p = r.papers().unwrap().into_iter().find(|p| p.id == ids[0]).unwrap();
        assert_eq!(p.reference.title.as_deref(), Some("Branch Closures and Small Business Lending"));
        assert_eq!(p.reference.authors, vec!["Smith, Ann", "Jones, Bob"]);
        assert_eq!((p.reference.year, p.reference.venue.as_deref()), (Some(2017), Some("Journal of Made-Up Finance")));
        assert!(!r.take_printed(ids[0], &printed).unwrap(), "nothing changes the second time");
        // The user's own title stays.
        let mut mine = p.reference.clone();
        mine.title = Some("My title".into());
        r.edit(ids[0], &mine).unwrap();
        r.take_printed(ids[0], &Printed { title: "Another Printed Title".into(), ..printed.clone() }).unwrap();
        assert_eq!(r.papers().unwrap().into_iter().find(|p| p.id == ids[0]).unwrap().reference.title.as_deref(), Some("My title"));
        // A paper a lookup found is left as found.
        r.take_lookup(ids[1], &Ref { title: Some("Found Title".into()), ..Ref::default() }, "phds.io").unwrap();
        assert!(!r.take_printed(ids[1], &printed).unwrap());
    }
}
