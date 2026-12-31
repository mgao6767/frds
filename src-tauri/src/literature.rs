//! frds Pro's Literature in the app: the PDFs in a project's literature
//! folders read in the background by the engine in `pro/literature`, what
//! each says about its data kept until the PDF changes, and the papers that
//! use the database a dataset comes from.
//!
//! Results are kept in their own small database by path, size and time
//! modified (and the engine's version), not in the index, so rebuilding the
//! index does not read every paper again. Papers are read one after another
//! on one thread, in well under a tenth of a second each.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use frds_pro_literature::{Analysis, Findings, Use};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::store::Pdf;

/// The role a literature folder has in the library.
pub const ROLE: &str = "literature";

/// What reading one PDF came to.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Read {
    pub analysis: Option<Analysis>,
    pub error: Option<String>,
}

/// Results kept, by the PDF's path.
pub struct Kept {
    db: Mutex<Connection>,
    /// Papers' rows for the list, by path, with the size, time modified and model they were made for: so a
    /// folder of thousands of PDFs is not read back from the database and parsed each time the page asks.
    rows: Mutex<std::collections::HashMap<String, KeptRow>>,
}

/// A paper's row with the size, time modified and model it was made for.
type KeptRow = (i64, i64, Option<String>, PaperRow);

fn db_err(e: rusqlite::Error) -> Error {
    Error::Other(format!("literature: {e}"))
}

impl Kept {
    pub fn open(file: &Path) -> Result<Kept> {
        if let Some(dir) = file.parent() {
            crate::own::create_dir_all(dir)?;
        }
        Self::init(Connection::open(crate::own::check(file)?).map_err(db_err)?)
    }

    #[cfg(test)]
    pub fn in_memory() -> Kept {
        Self::init(Connection::open_in_memory().unwrap()).unwrap()
    }

    fn init(db: Connection) -> Result<Kept> {
        db.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA journal_size_limit = 67108864;
             CREATE TABLE IF NOT EXISTS read (path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime INTEGER NOT NULL, version INTEGER NOT NULL, json TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS checked (path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime INTEGER NOT NULL, version INTEGER NOT NULL, model TEXT NOT NULL, json TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS choice (k TEXT PRIMARY KEY, v TEXT NOT NULL);",
        )
        .map_err(db_err)?;
        Ok(Kept { db: Mutex::new(db), rows: Mutex::default() })
    }

    /// What was read from a PDF, whether or not it has changed since.
    pub fn get(&self, path: &str) -> Option<Read> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let json: Option<String> = db.query_row("SELECT json FROM read WHERE path = ?1", [path], |r| r.get(0)).optional().ok().flatten();
        json.and_then(|j| serde_json::from_str(&j).ok())
    }

    /// Whether a PDF needs reading: never read, changed, or read by an older engine. What a newer
    /// frds read stands: going back to an older one (a second copy, a build) does not read every
    /// paper again, nor the newer one after it.
    pub fn stale(&self, pdf: &Pdf) -> bool {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let kept: Option<(i64, i64, i64)> =
            db.query_row("SELECT size, mtime, version FROM read WHERE path = ?1", [&pdf.path], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).optional().ok().flatten();
        !kept.is_some_and(|(size, mtime, version)| size == pdf.size && mtime == pdf.mtime && version >= frds_pro_literature::VERSION as i64)
    }

    /// The findings a model checked, while the PDF, the engine and the model are the same as when it did.
    pub fn checked(&self, pdf: &Pdf, model: &str) -> Option<Findings> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let json: Option<String> = db
            .query_row(
                "SELECT json FROM checked WHERE path = ?1 AND size = ?2 AND mtime = ?3 AND version >= ?4 AND model = ?5",
                params![pdf.path, pdf.size, pdf.mtime, checked_version(), model],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten();
        json.and_then(|j| serde_json::from_str(&j).ok())
    }

    /// A paper's row made before, while the PDF and the model are the same; its file's details as now.
    pub fn row_kept(&self, pdf: &Pdf, model: Option<&str>) -> Option<PaperRow> {
        let rows = self.rows.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (size, mtime, m, row) = rows.get(&pdf.path)?;
        if (*size, *mtime, m.as_deref()) != (pdf.size, pdf.mtime, model) {
            return None;
        }
        let mut row = row.clone();
        (row.title, row.year, row.cloud) = (pdf.title.clone(), pdf.year, pdf.cloud);
        Some(row)
    }

    /// Keep a paper's row, once it is read.
    pub fn keep_row(&self, pdf: &Pdf, model: Option<&str>, row: &PaperRow) {
        if !row.pending {
            self.rows.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(pdf.path.clone(), (pdf.size, pdf.mtime, model.map(str::to_string), row.clone()));
        }
    }

    /// Let go of the rows kept (a project closed).
    /// Every paper is to be read again (the library's search was made anew and needs their text).
    pub fn forget_reads(&self) {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = db.execute("DELETE FROM read", []);
        drop(db);
        self.forget_rows();
    }

    pub fn forget_rows(&self) {
        *self.rows.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Default::default();
    }

    pub fn put_checked(&self, pdf: &Pdf, model: &str, f: &Findings) -> Result<()> {
        self.rows.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&pdf.path);
        let json = serde_json::to_string(f).map_err(|e| Error::Other(e.to_string()))?;
        self.db
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .execute(
                "INSERT OR REPLACE INTO checked (path, size, mtime, version, model, json) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![pdf.path, pdf.size, pdf.mtime, checked_version(), model, json],
            )
            .map_err(db_err)?;
        Ok(())
    }

    /// The model the user chose, if any (stage 2).
    pub fn choice(&self) -> Option<ModelChoice> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let v: Option<String> = db.query_row("SELECT v FROM choice WHERE k = 'model'", [], |r| r.get(0)).optional().ok().flatten();
        v.and_then(|v| serde_json::from_str(&v).ok())
    }

    pub fn set_choice(&self, c: Option<&ModelChoice>) -> Result<()> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match c {
            Some(c) => db.execute("INSERT OR REPLACE INTO choice (k, v) VALUES ('model', ?1)", [serde_json::to_string(c).unwrap()]),
            None => db.execute("DELETE FROM choice WHERE k = 'model'", []),
        }
        .map_err(db_err)?;
        Ok(())
    }

    pub fn put(&self, pdf: &Pdf, read: &Read) -> Result<()> {
        self.rows.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&pdf.path);
        let json = serde_json::to_string(read).map_err(|e| Error::Other(e.to_string()))?;
        self.db
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .execute(
                "INSERT OR REPLACE INTO read (path, size, mtime, version, json) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![pdf.path, pdf.size, pdf.mtime, frds_pro_literature::VERSION as i64, json],
            )
            .map_err(db_err)?;
        Ok(())
    }
}

/// What a model's check was made with: the engine and the questions.
/// The reader's version a model's checks stand on. Not the reader's own: a better reading of the
/// text (footnotes, tables, paragraphs told apart) leaves what a model checked standing, rather than
/// have a model on this computer check every paper again for hours. Raise it when it should not.
const CHECKED_READER: i64 = 7;

fn checked_version() -> i64 {
    CHECKED_READER * 1000 + frds_pro_literature::model::MODEL_VERSION as i64
}

/// The model the user chose for checking what the rules found (stage 2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ModelChoice {
    /// A GGUF file on this computer, run by llama.cpp's server.
    Local { path: String },
    /// A hosted OpenAI-compatible model, with the user's key (kept in the keychain).
    #[serde(rename = "openai")]
    OpenAi { endpoint: String, model: String },
    /// Anthropic's, with the user's key.
    Anthropic { model: String },
}

/// Ask a model to check one paper's databases: its text read again for the excerpt, the question asked.
/// An answer that is unusable changes nothing; a provider that cannot answer at all is an error.
pub fn check_one(provider: &dyn crate::model::Provider, path: &Path, rules: &Findings) -> Result<Findings> {
    use frds_pro_literature::model as m;
    let mut f = rules.clone();
    let named = m::named(rules);
    if named.is_empty() {
        f.model = Some(provider.id());
        return Ok(f);
    }
    let bytes = std::fs::read(path)?;
    let pages = frds_pro_literature::text::read_pdf(&bytes, frds_pro_literature::MOST_PAGES).map_err(Error::Other)?;
    let ex = m::excerpts(&frds_pro_literature::structure::structure(&pages));
    // An answer cut short changes nothing, as an answer that does not parse; the paper is not
    // asked again.
    let own = |r: Result<String>| match r {
        Err(Error::Paper(m)) if m == crate::model::CUT_SHORT => Ok(String::new()),
        r => r,
    };
    let check = match provider.style() {
        m::Style::Chat => own(provider.ask(&m::check_question(&ex, &named), 1500))?,
        // An extraction model fills in a template; its answer is put in the chat answer's shape.
        m::Style::Template => {
            let answer = own(provider.ask_template(&m::check_template(&ex, &named), 800))?;
            m::from_template(rules, &ex, Some(&answer)).unwrap_or_default()
        }
    };
    #[cfg(test)]
    if std::env::var("FRDS_LIT_SHOW_ANSWERS").is_ok_and(|v| path.to_string_lossy().contains(&v)) {
        eprintln!("named: {named:?}
check: {check}");
    }
    m::apply(&mut f, &ex, Some(&check), &provider.id());
    Ok(f)
}

fn key(p: &str) -> String {
    p.replace('\\', "/").trim_end_matches('/').to_lowercase()
}

/// A path is in a folder (or a folder inside it).
pub fn under(path: &str, folder: &str) -> bool {
    key(path).starts_with(&format!("{}/", key(folder)))
}

/// Two spellings of one folder (`\\` or `/`, a trailing slash, letter case).
pub fn same_folder(a: &str, b: &str) -> bool {
    key(a) == key(b)
}

/// The PDFs in the literature folders (and the folders inside them).
pub fn in_folders(pdfs: Vec<Pdf>, folders: &[String]) -> Vec<Pdf> {
    let roots: Vec<String> = folders.iter().map(|f| format!("{}/", key(f))).collect();
    let mut v: Vec<Pdf> = pdfs.into_iter().filter(|p| roots.iter().any(|r| key(&p.path).starts_with(r))).collect();
    v.sort_by(|a, b| a.path.cmp(&b.path));
    v
}

/// The PDFs to read: stale ones on this computer. A cloud-only PDF is read only when asked.
pub fn to_read(pdfs: &[Pdf], kept: &Kept) -> Vec<Pdf> {
    pdfs.iter().filter(|p| !p.cloud && kept.stale(p)).cloned().collect()
}

/// Read one PDF; a failure is kept as the paper's error, not lost.
#[cfg(test)]
pub fn read_one(path: &Path) -> Read {
    read_with_text(path).0
}

/// Read one PDF, and its text (for the library's search).
pub fn read_with_text(path: &Path) -> (Read, String) {
    match std::fs::read(path) {
        Err(e) => (Read { analysis: None, error: Some(e.to_string()) }, String::new()),
        // A PDF damaged so that reading it panics is one that cannot be read, not the end of reading the rest.
        Ok(bytes) => match std::panic::catch_unwind(|| frds_pro_literature::text::read_pdf(&bytes, frds_pro_literature::MOST_PAGES).and_then(frds_pro_literature::analyse_with_text)) {
            Ok(Ok((a, text))) => (Read { analysis: Some(a), error: None }, text),
            Ok(Err(e)) => (Read { analysis: None, error: Some(e) }, String::new()),
            Err(_) => (Read { analysis: None, error: Some("the PDF is damaged".into()) }, String::new()),
        },
    }
}

/// Told of a PDF read, with its text.
pub type OnRead = Box<dyn Fn(&Pdf, &Read, String) + Send + Sync>;

/// Reading in the background, one pass at a time; asked again while reading, it passes again.
#[derive(Default)]
pub struct Reader {
    pub kept: OnceLock<Kept>,
    running: AtomicBool,
    again: AtomicBool,
    /// (read, to read) in this pass.
    pub progress: Mutex<Option<(usize, usize)>>,
    /// The model checking what the rules found, with its id, when one is set up (stage 2).
    pub model: Mutex<Option<(String, std::sync::Arc<dyn crate::model::Provider>)>>,
    /// (checked, to check) in the model's pass.
    pub model_progress: Mutex<Option<(usize, usize)>>,
    /// Why the model could not check papers, the last time it could not.
    pub model_error: Mutex<Option<String>>,
    /// The app's local data, where the model's runtime is kept.
    pub local: OnceLock<PathBuf>,
    /// A model or its runtime being downloaded: what, how much, of how much.
    pub download: Mutex<Option<(String, u64, u64)>>,
    /// Told whenever what the page shows changes (a paper read or checked, a pass begun or ended, the model
    /// set or failing), so the window asks again then and only then.
    pub on_change: OnceLock<Box<dyn Fn() + Send + Sync>>,
    /// Told of each PDF read, with its text: the library's search takes it.
    pub on_read: OnceLock<OnRead>,
}

/// Papers a model fails on in a row before its pass stops (a server that died, a key that ran out).
const MOST_FAILURES: usize = 3;

impl Reader {
    pub fn changed(&self) {
        if let Some(f) = self.on_change.get() {
            f();
        }
    }

    pub fn kept(&self) -> Result<&Kept> {
        self.kept.get().ok_or_else(|| Error::Other("literature: not ready".into()))
    }

    /// Start a pass unless one is running; if one is, it passes once more when through.
    /// `list` gives the PDFs to consider each pass; `tell` hears each paper read.
    pub fn kick(
        self: &std::sync::Arc<Self>,
        resources: Option<PathBuf>,
        list: impl Fn() -> Vec<Pdf> + Send + 'static,
        tell: impl Fn(usize, usize, &str) + Send + 'static,
    ) {
        if self.running.swap(true, Ordering::SeqCst) {
            self.again.store(true, Ordering::SeqCst);
            return;
        }
        let me = self.clone();
        std::thread::spawn(move || {
            loop {
                me.again.store(false, Ordering::SeqCst);
                // A panic in one pass ends that pass; papers are read again at the next.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| me.pass(resources.clone(), &list, &tell)));
                if !me.again.load(Ordering::SeqCst) {
                    break;
                }
            }
            *me.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            me.running.store(false, Ordering::SeqCst);
            me.changed();
            // Asked between the last check and now.
            if me.again.swap(false, Ordering::SeqCst) {
                me.kick(resources, list, tell);
            }
        });
    }

    fn pass(&self, _resources: Option<PathBuf>, list: &dyn Fn() -> Vec<Pdf>, tell: &dyn Fn(usize, usize, &str)) -> Result<()> {
        let kept = self.kept()?;
        let pdfs = list();
        let todo = to_read(&pdfs, kept);
        if !todo.is_empty() {
            let total = todo.len();
            for (i, pdf) in todo.iter().enumerate() {
                *self.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((i, total));
                // A folder taken off the list mid-pass stops the rest.
                if self.again.load(Ordering::SeqCst) {
                    return Ok(());
                }
                let (read, text) = read_with_text(Path::new(&pdf.path));
                kept.put(pdf, &read)?;
                if let Some(f) = self.on_read.get() {
                    f(pdf, &read, text);
                }
                tell(i + 1, total, &pdf.path);
                self.changed();
            }
            *self.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
        self.model_pass(&pdfs, tell)
    }

    /// After the rules, the model checks the papers it has not checked (stage 2).
    fn model_pass(&self, pdfs: &[Pdf], tell: &dyn Fn(usize, usize, &str)) -> Result<()> {
        let Some((id, provider)) = self.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone() else { return Ok(()) };
        let kept = self.kept()?;
        let todo: Vec<(&Pdf, Findings)> = pdfs
            .iter()
            .filter(|p| !p.cloud && !kept.stale(p) && kept.checked(p, &id).is_none())
            .filter_map(|p| kept.get(&p.path).and_then(|r| r.analysis).and_then(|a| a.findings).map(|f| (p, f)))
            .collect();
        if todo.is_empty() {
            return Ok(());
        }
        let total = todo.len();
        let mut failures = 0;
        for (i, (pdf, rules)) in todo.iter().enumerate() {
            *self.model_progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((i, total));
            // Asked to pass again, or the model changed: stop here; the next pass takes over.
            if self.again.load(Ordering::SeqCst) || self.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().is_none_or(|m| m.0 != id) {
                break;
            }
            match check_one(provider.as_ref(), Path::new(&pdf.path), rules) {
                Ok(f) => {
                    failures = 0;
                    *self.model_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                    kept.put_checked(pdf, &id, &f)?;
                }
                Err(e) => {
                    failures += 1;
                    *self.model_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e.to_string());
                }
            }
            tell(i + 1, total, &pdf.path);
            self.changed();
            if failures >= MOST_FAILURES {
                break;
            }
        }
        *self.model_progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.changed();
        Ok(())
    }

    /// Use this model from now on (or none): papers are checked again by it.
    pub fn set_model(&self, m: Option<std::sync::Arc<dyn crate::model::Provider>>) {
        *self.model_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = m.map(|p| (p.id(), p));
        self.again.store(true, Ordering::SeqCst);
        self.changed();
    }

    /// The findings to show for a paper: the model's check of them when it has one for the current model.
    pub fn served(&self, pdf: &Pdf, rules: Option<Findings>) -> Option<Findings> {
        let id = self.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|m| m.0.clone());
        id.and_then(|id| self.kept().ok()?.checked(pdf, &id)).or(rules)
    }

    pub fn reading(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }
}

/// A database a paper uses, for the list.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NamedDb {
    pub id: String,
    pub name: String,
    pub family: String,
}

/// A paper in the list.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PaperRow {
    pub path: String,
    pub title: Option<String>,
    pub year: Option<i64>,
    pub cloud: bool,
    /// Not read yet (or changed since).
    pub pending: bool,
    pub scanned: bool,
    pub pages: Option<u32>,
    pub error: Option<String>,
    pub databases: Vec<NamedDb>,
    pub frequency: Option<String>,
    pub size: Option<String>,
    pub confidence: Option<frds_pro_literature::Confidence>,
    pub data_title: Option<String>,
    /// A model checked these findings (stage 2).
    pub checked: bool,
    /// What the model changed: `db:<id>`.
    pub model_changed: Vec<String>,
}

/// The databases the model took out, as `db:<id>`.
pub fn model_changed(f: &Findings) -> Vec<String> {
    f.databases.iter().filter(|d| d.by_model).map(|d| format!("db:{}", d.id)).collect()
}

/// A paper's reading with the findings to show in it (the model's check of them, when there is one).
pub fn with_findings(read: Option<Read>, f: Option<Findings>) -> Option<Read> {
    let mut read = read?;
    if let (Some(a), Some(f)) = (read.analysis.as_mut(), f) {
        a.findings = Some(f);
    }
    Some(read)
}

/// The databases a paper uses: what is shown of it. Those it only mentions are left out.
pub fn used_only(mut f: Findings) -> Findings {
    f.databases.retain(|d| d.use_ == Use::Used);
    f
}

pub fn row(pdf: &Pdf, read: Option<&Read>, stale: bool) -> PaperRow {
    let analysis = read.and_then(|r| r.analysis.as_ref());
    let all = analysis.and_then(|a| a.findings.clone());
    let changed = all.as_ref().map(model_changed).unwrap_or_default();
    let findings = all.map(used_only);
    PaperRow {
        path: pdf.path.clone(),
        title: pdf.title.clone(),
        year: pdf.year,
        cloud: pdf.cloud,
        pending: stale,
        scanned: analysis.is_some_and(|a| a.scanned),
        pages: analysis.map(|a| a.pages),
        error: read.and_then(|r| r.error.clone()),
        databases: findings
            .as_ref()
            .map(|f| f.databases.iter().map(|d| NamedDb { id: d.id.clone(), name: d.name.clone(), family: d.family.clone() }).collect())
            .unwrap_or_default(),
        frequency: findings.as_ref().and_then(|f| f.frequency.as_ref()).map(|v| v.label.clone()),
        // A size's label says it whole ("45,210 firm-year observations"); its value is the number alone.
        size: findings.as_ref().and_then(|f| f.sizes.first()).map(|v| v.label.clone()),
        confidence: findings.as_ref().map(|f| f.confidence),
        data_title: findings.as_ref().and_then(|f| f.data_title.clone()),
        checked: findings.as_ref().is_some_and(|f| f.model.is_some()),
        model_changed: changed,
    }
}

/// A paper with everything found in it, each finding with where it was said.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PaperDetail {
    pub row: PaperRow,
    /// The databases it uses (with those the model took out, marked), and the rest found.
    pub findings: Option<Findings>,
}

/// A paper using a dataset's database.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UsingPaper {
    pub path: String,
    pub title: Option<String>,
    pub year: Option<i64>,
    pub database: String,
    pub page: Option<u32>,
    pub sentence: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Counted {
    pub id: String,
    pub label: String,
    pub papers: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ColumnPapers {
    pub column: String,
    pub papers: Vec<String>,
}

/// What the literature says about a dataset's databases.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetLit {
    pub identities: Vec<frds_pro_literature::datasets::Identity>,
    pub papers: Vec<UsingPaper>,
    /// Sample filters those papers apply, most used first.
    pub filters: Vec<Counted>,
    /// The dataset's columns that those papers name in defining variables.
    pub columns: Vec<ColumnPapers>,
    /// Papers in the literature folders, and those not read yet.
    pub total: usize,
    pub pending: usize,
}

/// Papers that use a dataset's databases. `papers` are (pdf, findings).
pub fn for_dataset(path: &str, columns: &[String], papers: &[(Pdf, Option<Findings>)]) -> DatasetLit {
    let identities = frds_pro_literature::datasets::identify(path, columns);
    let ids: HashSet<&str> = identities.iter().map(|i| i.database.as_str()).collect();
    let mut using = Vec::new();
    let mut filters: BTreeMap<String, (String, usize)> = BTreeMap::new();
    let mut by_column: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let cols: std::collections::HashMap<String, &String> = columns.iter().map(|c| (c.to_lowercase(), c)).collect();
    for (pdf, f) in papers {
        let Some(f) = f else { continue };
        let Some(d) = f.databases.iter().find(|d| d.use_ == Use::Used && ids.contains(d.id.as_str())) else { continue };
        let first = d.evidence.first();
        using.push(UsingPaper {
            path: pdf.path.clone(),
            title: pdf.title.clone(),
            year: pdf.year,
            database: d.id.clone(),
            page: first.map(|e| e.page),
            sentence: first.map(|e| e.sentence.clone()),
        });
        for x in &f.filters {
            filters.entry(x.id.clone()).or_insert((x.label.clone(), 0)).1 += 1;
        }
        let mut named = HashSet::new();
        for v in f.variables.iter().filter(|v| ids.contains(v.database.as_str())) {
            if let Some(c) = cols.get(&v.mnemonic.to_lowercase()) {
                if named.insert(c.to_string()) {
                    by_column.entry(c.to_string()).or_default().push(pdf.path.clone());
                }
            }
        }
    }
    using.sort_by(|a, b| b.year.cmp(&a.year).then(a.path.cmp(&b.path)));
    let mut filters: Vec<Counted> = filters.into_iter().map(|(id, (label, papers))| Counted { id, label, papers }).collect();
    filters.sort_by(|a, b| b.papers.cmp(&a.papers).then(a.label.cmp(&b.label)));
    let mut columns: Vec<ColumnPapers> = by_column.into_iter().map(|(column, papers)| ColumnPapers { column, papers }).collect();
    columns.sort_by(|a, b| b.papers.len().cmp(&a.papers.len()).then(a.column.cmp(&b.column)));
    DatasetLit { identities, papers: using, filters, columns, total: papers.len(), pending: papers.iter().filter(|p| p.1.is_none()).count() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pdf(path: &str, size: i64, mtime: i64) -> Pdf {
        Pdf { path: path.into(), size, mtime, ..Default::default() }
    }

    #[test]
    fn stale_until_read_and_again_when_changed() {
        let kept = Kept::in_memory();
        let a = pdf("C:/lit/a.pdf", 10, 100);
        assert!(kept.stale(&a));
        kept.put(&a, &Read { analysis: None, error: Some("x".into()) }).unwrap();
        assert!(!kept.stale(&a));
        assert_eq!(kept.get(&a.path).unwrap().error.as_deref(), Some("x"));
        assert!(kept.stale(&pdf("C:/lit/a.pdf", 11, 100)), "a changed size");
        assert!(kept.stale(&pdf("C:/lit/a.pdf", 10, 101)), "a changed time");
        // Read by an older engine: again; by a newer one (another copy of frds): it stands.
        let v = frds_pro_literature::VERSION as i64;
        for (version, stale) in [(v - 1, true), (v + 1, false)] {
            kept.db.lock().unwrap().execute("UPDATE read SET version = ?1 WHERE path = ?2", params![version, a.path]).unwrap();
            assert_eq!(kept.stale(&a), stale, "read by version {version}");
        }
        // Cloud-only PDFs wait to be asked for.
        let mut c = pdf("C:/lit/c.pdf", 1, 1);
        c.cloud = true;
        assert!(to_read(&[a.clone(), c, pdf("C:/lit/b.pdf", 1, 1)], &kept).iter().map(|p| p.path.as_str()).eq(["C:/lit/b.pdf"]));
    }

    #[test]
    fn only_papers_in_literature_folders_and_below() {
        let all = vec![pdf("C:\\P\\Lit\\a.pdf", 1, 1), pdf("C:\\P\\Lit\\old\\b.pdf", 1, 1), pdf("C:\\P\\Literature2\\c.pdf", 1, 1), pdf("C:\\P\\d.pdf", 1, 1)];
        let got: Vec<String> = in_folders(all, &["c:/p/lit/".into()]).into_iter().map(|p| p.path).collect();
        assert_eq!(got, ["C:\\P\\Lit\\a.pdf", "C:\\P\\Lit\\old\\b.pdf"]);
    }

    fn findings(json: serde_json::Value) -> Findings {
        serde_json::from_value(json).unwrap()
    }

    fn ev() -> serde_json::Value {
        serde_json::json!({ "page": 3, "sentence": "We obtain returns from CRSP." })
    }

    #[test]
    fn mentions_left_out_and_datasets_matched() {
        let f = findings(serde_json::json!({
            "databases": [
                { "id": "crsp", "name": "CRSP", "family": "returns", "use": "used", "evidence": [ev()] },
                { "id": "compustat", "name": "Compustat", "family": "accounting", "use": "mentioned", "evidence": [ev()] },
            ],
            "frequency": null, "sizes": [],
            "filters": [{ "id": "financials", "label": "Financial firms excluded", "value": null, "evidence": ev() }],
            "variables": [{ "mnemonic": "RET", "database": "crsp", "evidence": ev() }],
            "confidence": "section", "dataTitle": "Data"
        }));
        let r = row(&pdf("a.pdf", 1, 1), Some(&Read { analysis: Some(Analysis { scanned: false, pages: 30, findings: Some(f.clone()), card: None }), error: None }), false);
        assert_eq!(r.databases.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(), ["crsp"]);

        let papers = vec![(pdf("a.pdf", 1, 1), Some(f)), (pdf("b.pdf", 1, 1), None)];
        let lit = for_dataset("D:/wrds/crsp/sasdata/a_stock/msf.sas7bdat", &["PERMNO".into(), "DATE".into(), "RET".into()], &papers);
        assert_eq!(lit.identities[0].database, "crsp");
        assert_eq!(lit.papers.len(), 1);
        assert_eq!(lit.papers[0].page, Some(3));
        assert_eq!(lit.filters[0].papers, 1);
        assert_eq!(lit.columns[0].column, "RET");
        assert_eq!((lit.total, lit.pending), (2, 1));
    }

    /// How long reading a literature folder takes: up to 200 PDFs under `FRDS_LIT_BENCH`, read
    /// and kept as the app does, then the pass after it, which finds nothing to read. Read only;
    /// prints counts and timings.
    #[test]
    #[ignore]
    fn bench_reading() {
        let Some(dir) = std::env::var_os("FRDS_LIT_BENCH") else { return };
        let mut files = Vec::new();
        let mut stack = vec![PathBuf::from(dir)];
        while let Some(d) = stack.pop() {
            for e in crate::cloud::read_dir(&d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("pdf")) && !crate::cloud::is_online_only(&p) {
                    files.push(p);
                }
            }
        }
        files.sort();
        files.truncate(200);
        let pdfs: Vec<Pdf> = files
            .iter()
            .filter_map(|p| {
                let m = std::fs::metadata(p).ok()?;
                let mtime = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs() as i64;
                Some(Pdf { path: p.to_string_lossy().into_owned(), size: m.len() as i64, mtime, ..Default::default() })
            })
            .collect();
        let kept = Kept::in_memory();
        let start = std::time::Instant::now();
        let mut each = Vec::new();
        let (mut scanned, mut failed) = (0, 0);
        for pdf in to_read(&pdfs, &kept) {
            let t = std::time::Instant::now();
            let read = read_one(Path::new(&pdf.path));
            each.push(t.elapsed().as_secs_f64());
            scanned += usize::from(read.analysis.as_ref().is_some_and(|a| a.scanned));
            failed += usize::from(read.error.is_some());
            kept.put(&pdf, &read).unwrap();
        }
        let total = start.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let again = to_read(&pdfs, &kept).len();
        let check = t.elapsed().as_secs_f64();
        each.sort_by(f64::total_cmp);
        println!(
            "{} PDFs read in {total:.1} s: median {:.2} s, slowest {:.2} s; {scanned} scans, {failed} unreadable; the next pass found {again} to read in {:.3} s",
            each.len(),
            each.get(each.len() / 2).unwrap_or(&0.0),
            each.last().unwrap_or(&0.0),
            check
        );
        assert_eq!(again, 0);
    }

    struct Fake(&'static str, bool);
    impl crate::model::Provider for Fake {
        fn id(&self) -> String {
            self.0.into()
        }
        fn ask(&self, _: &frds_pro_literature::model::Question, _: u32) -> Result<String> {
            if self.1 {
                Ok("{}".into())
            } else {
                Err(Error::Other("the model could not be reached".into()))
            }
        }
    }

    fn some_findings() -> Findings {
        serde_json::from_value(serde_json::json!({
            "databases": [{ "id": "crsp", "name": "CRSP", "family": "market", "use": "used", "evidence": [] }],
            "frequency": null, "sizes": [], "filters": [], "variables": [], "confidence": "section", "dataTitle": null
        }))
        .unwrap()
    }

    #[test]
    fn checks_kept_by_model_and_the_choice() {
        let kept = Kept::in_memory();
        let a = pdf("C:/lit/a.pdf", 10, 100);
        let mut f = some_findings();
        f.databases[0].use_ = Use::Mentioned;
        f.databases[0].by_model = true;
        kept.put_checked(&a, "m1", &f).unwrap();
        assert_eq!(kept.checked(&a, "m1").unwrap().databases[0].use_, Use::Mentioned);
        assert!(kept.checked(&a, "m2").is_none(), "another model's check is not this one's");
        assert!(kept.checked(&pdf("C:/lit/a.pdf", 11, 100), "m1").is_none(), "a changed PDF is checked again");
        assert_eq!(model_changed(&f), ["db:crsp"]);

        assert!(kept.choice().is_none());
        let c = ModelChoice::OpenAi { endpoint: "https://x/v1".into(), model: "m".into() };
        kept.set_choice(Some(&c)).unwrap();
        assert_eq!(kept.choice(), Some(c));
        let json = kept.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).query_row("SELECT v FROM choice", [], |r| r.get::<_, String>(0)).unwrap();
        assert!(!json.contains("key"), "no key is kept with the choice: {json}");
        kept.set_choice(None).unwrap();
        assert!(kept.choice().is_none());
    }

    #[test]
    fn served_findings_are_the_current_models() {
        let r = Reader::default();
        let _ = r.kept.set(Kept::in_memory());
        let a = pdf("C:/lit/a.pdf", 10, 100);
        let mut f = some_findings();
        f.model = Some("m1".into());
        r.kept().unwrap().put_checked(&a, "m1", &f).unwrap();
        assert!(r.served(&a, Some(some_findings())).unwrap().model.is_none(), "no model: the rules' findings");
        r.set_model(Some(std::sync::Arc::new(Fake("m1", true))));
        assert_eq!(r.served(&a, Some(some_findings())).unwrap().model.as_deref(), Some("m1"));
        r.set_model(Some(std::sync::Arc::new(Fake("m2", true))));
        assert!(r.served(&a, Some(some_findings())).unwrap().model.is_none(), "another model's check is not shown as this one's");
    }

    #[test]
    fn a_failing_model_leaves_the_rules_and_stops() {
        let r = Reader::default();
        let _ = r.kept.set(Kept::in_memory());
        let kept = r.kept().unwrap();
        // Papers read by the rules (files that are not there: the model's pass fails on each).
        let papers: Vec<Pdf> = (0..5).map(|i| pdf(&format!("C:/no-such-folder/{i}.pdf"), 1, 1)).collect();
        for p in &papers {
            kept.put(p, &Read { analysis: Some(Analysis { scanned: false, pages: 1, findings: Some(some_findings()), card: None }), error: None }).unwrap();
        }
        r.set_model(Some(std::sync::Arc::new(Fake("m", false))));
        r.again.store(false, Ordering::SeqCst);
        let told = std::sync::Mutex::new(0);
        r.model_pass(&papers, &|_, _, _| *told.lock().unwrap_or_else(std::sync::PoisonError::into_inner) += 1).unwrap();
        assert_eq!(*told.lock().unwrap_or_else(std::sync::PoisonError::into_inner), MOST_FAILURES, "it stops after {MOST_FAILURES} failures in a row");
        assert!(r.model_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some());
        assert!(papers.iter().all(|p| kept.checked(p, "m").is_none()));
        assert_eq!(r.served(&papers[0], Some(some_findings())).unwrap().databases[0].use_, Use::Used);
    }

    /// Literature with a model, measured through the app's own path: the rules, then `check_one` with llama.cpp's
    /// server on a model file, scored against labels like the engine's audit (file, databases used).
    /// `FRDS_LIT_AUDIT=<folder of PDFs>`, `FRDS_LIT_LABELS=<labels.tsv>`, `FRDS_LIT_MODEL=<gguf>`,
    /// `FRDS_LIT_RUNTIME=<llama-server>`. Read only; prints scores and seconds a paper only.
    #[test]
    #[ignore]
    fn audit_with_model() {
        let (Some(dir), Some(labels), Some(model), Some(runtime)) =
            (std::env::var_os("FRDS_LIT_AUDIT"), std::env::var_os("FRDS_LIT_LABELS"), std::env::var_os("FRDS_LIT_MODEL"), std::env::var_os("FRDS_LIT_RUNTIME"))
        else {
            return;
        };
        let provider = crate::model::Local::new(Path::new(&runtime), Path::new(&model));
        let mut truth = std::collections::HashMap::new();
        for l in std::fs::read_to_string(labels).unwrap().lines().skip(1).filter(|l| !l.trim().is_empty()) {
            let f: Vec<&str> = l.split('\t').collect();
            let dbs: HashSet<String> = f.get(1).unwrap_or(&"").split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
            truth.insert(f[0].trim().to_string(), dbs);
        }
        let (mut tp, mut fp, mut fneg, mut failed) = (0, 0, 0, 0);
        let mut times = Vec::new();
        for e in walkdir::WalkDir::new(dir).into_iter().flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let Some(want) = truth.get(&name) else { continue };
            if crate::cloud::is_online_only(e.path()) {
                continue;
            }
            let Some(rules) = read_one(e.path()).analysis.and_then(|a| a.findings) else { continue };
            let t = std::time::Instant::now();
            let f = match check_one(&provider, e.path(), &rules) {
                Ok(f) => f,
                Err(_) => {
                    failed += 1;
                    rules
                }
            };
            times.push(t.elapsed().as_secs_f64());
            let got: HashSet<String> = f.databases.iter().filter(|d| d.use_ == Use::Used).map(|d| d.id.clone()).collect();
            if let Ok(out) = std::env::var("FRDS_LIT_MODEL_OUT") {
                use std::io::Write;
                let mut g: Vec<&String> = got.iter().collect();
                g.sort();
                let line = serde_json::json!({ "paper": name, "used": g });
                let _ = writeln!(std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap(), "{line}");
            }
            tp += got.intersection(want).count();
            fp += got.difference(want).count();
            fneg += want.difference(&got).count();
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{} papers: databases used precision {:.2}, recall {:.2} ({tp} right, {fp} extra, {fneg} missed); {failed} failed; seconds a paper: median {:.1}",
            times.len(),
            tp as f64 / (tp + fp).max(1) as f64,
            tp as f64 / (tp + fneg).max(1) as f64,
            times.get(times.len() / 2).unwrap_or(&0.0)
        );
    }

    /// A file that is not a PDF is kept as the paper's error.
    #[test]
    fn a_file_that_is_not_a_pdf_is_an_error() {
        let dir = std::env::temp_dir().join(format!("frds-lit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("not.pdf");
        std::fs::write(&p, b"not a pdf").unwrap();
        let r = read_one(&p);
        assert!(r.analysis.is_none() && r.error.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
