//! A project as it was at a moment (a mark), and what has changed since: the scripts, data and
//! outputs an AI agent (or anyone) changed, added or removed, and the outputs now out of date.
//!
//! A mark is taken in two parts. At once: each file's size and time, each dataset's columns as the index read them,
//! the outputs out of date then, and copies of the smaller scripts and text files; the mark is in use from then on.
//! Then, quietly, one dataset at a time on a worker of its own, as Settings ask: a print of each dataset without its
//! text (`prints`), and copies of datasets. A dataset changed before its turn is said to have changed and is not read.
//! Closing frds partway leaves the mark in use; the rest is done when the project is next open. What a changed
//! dataset's print says of it now is worked out on the same worker and kept beside the mark, never while a page waits.
//!
//! One mark per project, in frds's own folder (`marks/<project>/<taken>`, `current` naming the one in use).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::files::Kind;
use crate::own;
use crate::prints::{ColumnShift, Level, Pace, Print, RowShift, Since};
use crate::store::{Index, Scope};

/// Copies of scripts and other text files are kept up to this size each.
const TEXT_MOST: u64 = 2 << 20;

/// What a mark reads and keeps, from Settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    pub level: Level,
    /// Datasets larger than this are not read (bytes; 0 for any size).
    pub largest: u64,
    pub pace: Pace,
    pub copies: bool,
    /// Copies of datasets up to this size each, and this much in all, with the scripts' (bytes).
    pub copy_most: u64,
    pub room: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options { level: Level::Off, largest: 2 << 30, pace: Pace { gentle: true }, copies: false, copy_most: 256 << 20, room: 1 << 30 }
    }
}

/// A file as it was at the mark.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Marked {
    pub path: String,
    pub size: u64,
    pub mtime: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<u64>,
    /// A dataset's columns as (name, type), when they could be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub columns: Option<Vec<(String, String)>>,
    /// The copy kept, by its file name in the mark's `kept` folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept: Option<String>,
    /// Why no copy was kept: `large`, `cloud`, `moving`, `room`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_kept: Option<String>,
    /// A dataset's print, without its text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub print: Option<Print>,
    /// Why a dataset has no print: `large`, `cloud`, `moving`, `format`, `stopped`, `failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_read: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct Mark {
    /// When it was taken, ms since the epoch.
    pub taken: i64,
    /// Who it was taken for: an agent's name, or empty when the person took it.
    pub why: String,
    pub folders: Vec<String>,
    pub files: Vec<Marked>,
    /// The outputs out of date at the mark.
    pub stale: Vec<String>,
    /// What the copies take, in bytes.
    pub kept_bytes: u64,
    /// Datasets still to be read or copied, on the worker.
    #[serde(default)]
    pub pending: bool,
}

/// One change since the mark.
#[derive(Debug, Clone, Serialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct Change {
    pub path: String,
    /// `scripts`, `data` or `other`.
    pub group: &'static str,
    /// `added`, `removed`, `changed` or `stale` (out of date since the mark).
    pub what: &'static str,
    /// When it last changed, ms (for a removed file, when the mark was taken).
    pub time: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lines: Option<(usize, usize)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rows: Option<(Option<u64>, Option<u64>)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub columns_added: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub columns_dropped: Vec<String>,
    /// Columns whose type changed, as (name, before, after).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub columns_retyped: Vec<(String, String, String)>,
    /// Columns whose summary changed: missing values, distinct values, min, max, mean.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub columns_changed: Vec<ColumnShift>,
    /// Rows added, dropped and changed, about.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_shift: Option<RowShift>,
    /// The dataset is being read, to say how it changed.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub counting: bool,
    /// Why a changed dataset was not read at the mark.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub not_read: Option<String>,
    /// The copy kept at the mark, to compare with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub not_kept: Option<String>,
    /// For an output out of date: the file newer than it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub because: Option<String>,
    /// `because` did not change itself but may be out of date: the output is made from it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub upstream: bool,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct Changes {
    pub taken: i64,
    pub why: String,
    pub kept_bytes: u64,
    pub changes: Vec<Change>,
    /// Datasets read so far and in all, while the mark's are being read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reading: Option<(usize, usize)>,
    /// Datasets the mark has a print of.
    pub printed: usize,
    /// Outputs that were out of date already when the mark was taken, which are not among the changes.
    #[serde(skip)]
    pub already_stale: usize,
}

/// Work for the worker, for a project's mark (by its time, so work for a mark since replaced is dropped).
#[derive(Debug, Clone, PartialEq, Eq)]
enum Work {
    /// Read and copy the mark's datasets.
    Fill { project: i64, taken: i64 },
    /// Work out what a changed dataset's print says of it now.
    Since { project: i64, taken: i64, path: String },
}

type OnChange = Arc<dyn Fn(i64) + Send + Sync>;

/// What a changed dataset's print said of it, by its path, kept beside the mark with the file's size and time.
type SinceKept = HashMap<String, (u64, i64, Since)>;

/// Every project's mark, in `dir`.
pub struct Marks {
    dir: PathBuf,
    /// Projects being marked now.
    busy: Mutex<HashSet<i64>>,
    options: RwLock<Options>,
    queue: Mutex<VecDeque<Work>>,
    wake: Condvar,
    /// The work being done, so it can be stopped.
    running: Mutex<Option<Work>>,
    stop_running: AtomicBool,
    /// Datasets read and in all, by project, while a mark's are being read.
    progress: Mutex<HashMap<i64, (usize, usize)>>,
    on_change: RwLock<Option<OnChange>>,
    /// Held while a mark is read, changed and written again, so the worker, Stop and an agent connecting never write
    /// over each other.
    writing: Mutex<()>,
}

fn mtime_ms(m: &std::fs::Metadata) -> i64 {
    m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_millis() as i64).unwrap_or(0)
}

pub fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

fn group(path: &Path) -> &'static str {
    match crate::files::kind_of_name(path) {
        Kind::Code => "scripts",
        Kind::Data => "data",
        _ => "other",
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A dataset's rows and columns as the index read them when it read the file as it is now, else its header (never
/// one only in the cloud). Rows are not counted here: that is reading the whole file, left to the worker.
fn shape(index: &Index, path: &Path, indexed_mtime: Option<i64>, mtime: i64) -> (Option<u64>, Option<Vec<(String, String)>>) {
    let cols = |m: &crate::meta::DataMeta| m.variables.iter().map(|v| (v.name.clone(), v.dtype.clone())).collect::<Vec<_>>();
    if indexed_mtime == Some(mtime) {
        if let Ok(Some((m, None))) = index.dataset(path) {
            return (m.rows, Some(cols(&m)));
        }
    }
    if crate::cloud::is_online_only(path) {
        return (None, None);
    }
    match crate::engine::offline_connection().ok().and_then(|c| crate::meta::read(path, &c).ok()) {
        Some(m) => (m.rows, Some(cols(&m))),
        None => (None, None),
    }
}

/// The project's files as the index lists them (none in bulk folders), with the time the index read each.
fn listed(index: &Index, scope: &Scope) -> Result<Vec<(String, i64)>> {
    Ok(index.role_files(scope)?.into_iter().filter(|f| !f.bulk && f.kind != "dir").map(|f| (f.path, f.mtime)).collect())
}

fn unchanged(f: &Marked) -> bool {
    std::fs::metadata(&f.path).is_ok_and(|m| m.len() == f.size && mtime_ms(&m) == f.mtime)
}

fn json<T: Serialize>(v: &T) -> Result<Vec<u8>> {
    serde_json::to_vec(v).map_err(|e| Error::Other(e.to_string()))
}

impl Marks {
    /// Every project's marks in `dir`; folders left by a mark cut short (frds closed partway) are removed.
    pub fn new(dir: PathBuf) -> Marks {
        let marks = Marks {
            dir,
            busy: Mutex::default(),
            options: RwLock::default(),
            queue: Mutex::default(),
            wake: Condvar::new(),
            running: Mutex::default(),
            stop_running: AtomicBool::new(false),
            progress: Mutex::default(),
            on_change: RwLock::default(),
            writing: Mutex::default(),
        };
        if let Ok(projects) = std::fs::read_dir(&marks.dir) {
            for p in projects.flatten() {
                let Some(id) = p.file_name().to_str().and_then(|n| n.parse::<i64>().ok()) else { continue };
                marks.tidy(id);
            }
        }
        marks
    }

    /// Remove a project's mark folders other than the one in use.
    fn tidy(&self, project: i64) {
        let Some(at) = self.current(project) else { return };
        if let Ok(all) = std::fs::read_dir(self.folder(project)) {
            for e in all.flatten() {
                if e.path().is_dir() && e.path() != at {
                    let _ = own::remove_dir_all(e.path());
                }
            }
        }
    }

    /// Start the worker (once), calling `on_change` with a project whenever more is known of its mark.
    pub fn start(self: &Arc<Self>, on_change: OnChange) {
        *self.on_change.write().unwrap_or_else(PoisonError::into_inner) = Some(on_change);
        let me = self.clone();
        std::thread::Builder::new()
            .name("marks".into())
            .spawn(move || {
                crate::stats::background_priority();
                loop {
                    let work = {
                        let mut q = lock(&me.queue);
                        loop {
                            if let Some(w) = q.pop_front() {
                                break w;
                            }
                            q = me.wake.wait(q).unwrap_or_else(PoisonError::into_inner);
                        }
                    };
                    me.run(work);
                }
            })
            .ok();
    }

    /// Whether datasets are being read or counted now, or wait to be.
    #[cfg_attr(target_os = "macos", allow(dead_code))] // closing the window is the system's on macOS
    pub fn working(&self) -> bool {
        lock(&self.running).is_some() || !lock(&self.queue).is_empty()
    }

    pub fn set_options(&self, o: Options) {
        let before = std::mem::replace(&mut *self.options.write().unwrap_or_else(PoisonError::into_inner), o);
        // Reading turned off, or slower: the dataset being read stops now (and is read again later, or not).
        if o.level == Level::Off && before.level != Level::Off || o.pace != before.pace {
            self.stop_running.store(true, Ordering::Relaxed);
        }
    }

    fn options(&self) -> Options {
        *self.options.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn changed(&self, project: i64) {
        if let Some(f) = self.on_change.read().unwrap_or_else(PoisonError::into_inner).clone() {
            f(project);
        }
    }

    fn enqueue(&self, w: Work) {
        if *lock(&self.running) == Some(w.clone()) {
            return;
        }
        let mut q = lock(&self.queue);
        if !q.contains(&w) {
            // Counting what changed goes before reading the mark's own datasets: it is what the person is looking at.
            if matches!(w, Work::Since { .. }) {
                q.push_front(w);
            } else {
                q.push_back(w);
            }
            self.wake.notify_one();
        }
    }

    /// Drop a project's work, and stop what is being done for it.
    fn drop_work(&self, project: i64) {
        let of = |w: &Work| matches!(w, Work::Fill { project: p, .. } | Work::Since { project: p, .. } if *p == project);
        lock(&self.queue).retain(|w| !of(w));
        if lock(&self.running).as_ref().is_some_and(of) {
            self.stop_running.store(true, Ordering::Relaxed);
        }
        lock(&self.progress).remove(&project);
    }

    /// A project's marks: each in a folder of its own, `current` naming the one in use.
    fn folder(&self, project: i64) -> PathBuf {
        self.dir.join(project.to_string())
    }

    /// The folder of the mark in use.
    fn current(&self, project: i64) -> Option<PathBuf> {
        let name = std::fs::read_to_string(self.folder(project).join("current")).ok()?;
        let name = name.trim();
        (!name.is_empty() && name.chars().all(|c| c.is_ascii_digit())).then(|| self.folder(project).join(name))
    }

    pub fn get(&self, project: i64) -> Option<Mark> {
        let text = std::fs::read(self.current(project)?.join("mark.json")).ok()?;
        serde_json::from_slice(&text).ok()
    }

    pub fn busy(&self, project: i64) -> bool {
        lock(&self.busy).contains(&project)
    }

    /// Forget a project's mark (the project was removed).
    pub fn forget(&self, project: i64) {
        self.drop_work(project);
        let f = self.folder(project);
        if f.exists() {
            let _ = own::remove_dir_all(f);
        }
    }

    /// The mark kept, said to be taken now (for `why`): when nothing has changed since it, its copies are still the
    /// project as it is, and need not be made again.
    pub fn touch(&self, project: i64, why: &str) -> Result<()> {
        let _writing = lock(&self.writing);
        let (Some(at), Some(mut mark)) = (self.current(project), self.get(project)) else { return Ok(()) };
        mark.taken = now_ms();
        mark.why = why.to_string();
        own::write(at.join("mark.json"), json(&mark)?)?;
        Ok(())
    }

    /// Stop reading the mark's datasets: those not read yet are left as they are (`stopped`).
    pub fn stop_reading(&self, project: i64) -> Result<()> {
        self.drop_work(project);
        let _writing = lock(&self.writing);
        let (Some(at), Some(mut mark)) = (self.current(project), self.get(project)) else { return Ok(()) };
        if !mark.pending {
            return Ok(());
        }
        for f in mark.files.iter_mut().filter(|f| group(Path::new(&f.path)) == "data" && f.print.is_none() && f.not_read.is_none()) {
            f.not_read = Some("stopped".into());
        }
        mark.pending = false;
        own::write(at.join("mark.json"), json(&mark)?)?;
        self.changed(project);
        Ok(())
    }

    /// Take a mark of the project now, replacing the last: the quick part at once, its datasets on the worker.
    /// Returns None when one is being taken already.
    pub fn take(&self, project: i64, index: &Index, scope: &Scope, folders: &[String], why: &str) -> Result<Option<Mark>> {
        if !lock(&self.busy).insert(project) {
            return Ok(None);
        }
        self.drop_work(project);
        // Whatever happens, the project is no longer being marked.
        let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.take_now(project, index, scope, folders, why)));
        lock(&self.busy).remove(&project);
        let mark = done.unwrap_or_else(|p| std::panic::resume_unwind(p))?;
        if mark.pending {
            self.enqueue(Work::Fill { project, taken: mark.taken });
        }
        self.changed(project);
        Ok(Some(mark))
    }

    fn take_now(&self, project: i64, index: &Index, scope: &Scope, folders: &[String], why: &str) -> Result<Mark> {
        let o = self.options();
        let taken = now_ms();
        let home = self.folder(project);
        let at = home.join(taken.to_string());
        if at.exists() {
            own::remove_dir_all(&at)?;
        }
        let kept_dir = at.join("kept");
        own::create_dir_all(&kept_dir)?;
        // Every file's size and time first, at once: an agent may be changing files while the rest is read.
        let mut files = Vec::new();
        let mut indexed = Vec::new();
        for (path, when) in listed(index, scope)? {
            let Ok(m) = std::fs::metadata(&path) else { continue };
            if m.is_file() {
                files.push(Marked { mtime: mtime_ms(&m), size: m.len(), path, rows: None, columns: None, kept: None, not_kept: None, print: None, not_read: None });
                indexed.push(when);
            }
        }
        // Each dataset's rows and columns as the index has them: nothing read whole here.
        for (f, when) in files.iter_mut().zip(indexed) {
            if group(Path::new(&f.path)) == "data" {
                (f.rows, f.columns) = shape(index, Path::new(&f.path), Some(when), f.mtime);
            }
        }
        // Copies of scripts and text, smallest first, until the room is used: an agent's first edit may come at once.
        let mut order: Vec<usize> = (0..files.len()).collect();
        order.sort_by_key(|&i| files[i].size);
        let mut used = 0u64;
        for i in order {
            let p = PathBuf::from(&files[i].path);
            if !matches!(crate::files::kind_of_name(&p), Kind::Code | Kind::Text) {
                continue;
            }
            match keep(&mut files[i], i, &kept_dir, TEXT_MOST, o.room, used) {
                Some(n) => used += n,
                None => continue,
            }
        }
        let pending = (o.level != Level::Off || o.copies) && files.iter().any(|f| group(Path::new(&f.path)) == "data");
        let stale = index.graph(scope)?.stale.into_iter().map(|s| s.path).collect();
        let mark = Mark { taken, why: why.to_string(), folders: folders.to_vec(), files, stale, kept_bytes: used, pending };
        own::write(at.join("mark.json"), json(&mark)?)?;
        // In use from now; the name is put in place whole.
        own::write(home.join("current"), taken.to_string())?;
        // The marks before it go; one whose copy is open (in a Compare tab) goes the next time.
        self.tidy(project);
        Ok(mark)
    }

    /// Run a piece of work, on the worker.
    fn run(&self, work: Work) {
        self.stop_running.store(false, Ordering::Relaxed);
        *lock(&self.running) = Some(work.clone());
        let project = match &work {
            Work::Fill { project, .. } | Work::Since { project, .. } => *project,
        };
        // A panic over one dataset ends that piece of work, not the worker, and nothing is left shown as running.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &work {
            Work::Fill { project, taken } => {
                let _ = self.fill(*project, *taken);
            }
            Work::Since { project, taken, path } => {
                let _ = self.count(*project, *taken, path);
            }
        }));
        *lock(&self.running) = None;
        self.changed(project);
    }

    /// Work waiting or being done.
    #[cfg(test)]
    fn settle(&self) {
        loop {
            let Some(w) = lock(&self.queue).pop_front() else { return };
            self.run(w);
        }
    }

    /// The mark in use, if it is the one taken at `taken`.
    fn mark_at(&self, project: i64, taken: i64) -> Option<(PathBuf, Mark)> {
        let at = self.current(project)?;
        (at.file_name()?.to_str()? == taken.to_string()).then_some(())?;
        let mark = serde_json::from_slice::<Mark>(&std::fs::read(at.join("mark.json")).ok()?).ok()?;
        Some((at, mark))
    }

    fn job<'a>(&'a self, o: &Options, level: Level, stop: &'a dyn Fn() -> bool) -> crate::prints::Job<'a> {
        crate::prints::Job { level, pace: o.pace, stop, work: &self.dir }
    }

    /// Read the mark's datasets one at a time, smallest first, each written to the mark once read.
    fn fill(&self, project: i64, taken: i64) -> Result<()> {
        let Some((at, mut mark)) = self.mark_at(project, taken) else { return Ok(()) };
        if !mark.pending {
            return Ok(());
        }
        let data: Vec<usize> = {
            let mut d: Vec<usize> = (0..mark.files.len()).filter(|&i| group(Path::new(&mark.files[i].path)) == "data").collect();
            d.sort_by_key(|&i| mark.files[i].size);
            d
        };
        let stop = || self.stop_running.load(Ordering::Relaxed);
        for (n, &i) in data.iter().enumerate() {
            lock(&self.progress).insert(project, (n, data.len()));
            if n > 0 {
                self.changed(project);
            }
            let o = self.options();
            if stop() {
                return Ok(());
            }
            let f = &mut mark.files[i];
            let p = PathBuf::from(&f.path);
            let read_it = o.level != Level::Off && f.print.is_none() && f.not_read.is_none();
            let copy_it = o.copies && f.kept.is_none() && f.not_kept.is_none();
            if !read_it && !copy_it {
                continue;
            }
            let why_not = if !unchanged(f) {
                Some("moving")
            } else if crate::cloud::is_online_only(&p) {
                Some("cloud")
            } else {
                None
            };
            if let Some(w) = why_not {
                if read_it {
                    f.not_read = Some(w.into());
                }
                if copy_it {
                    f.not_kept = Some(w.into());
                }
            } else {
                if read_it {
                    let too_large = o.largest > 0 && f.size > o.largest;
                    match crate::prints::readable(&p, f.size) {
                        _ if too_large => f.not_read = Some("large".into()),
                        Err(w) => f.not_read = Some(w.into()),
                        Ok(()) => {
                            let expected = f.rows.unwrap_or(f.size / 32).max(1);
                            match crate::prints::take(&p, &at.join("prints"), &i.to_string(), expected, &self.job(&o, o.level, &stop)) {
                                Ok(print) if unchanged(f) => f.print = Some(print),
                                Ok(_) => f.not_read = Some("moving".into()),
                                // Stopped: read again when the project is next open.
                                Err(_) if stop() => return Ok(()),
                                Err(_) => f.not_read = Some("failed".into()),
                            }
                            if let Some(print) = &f.print {
                                f.rows = Some(print.rows);
                            }
                        }
                    }
                }
                if copy_it {
                    let used = mark.kept_bytes;
                    if let Some(n) = keep(&mut mark.files[i], i, &at.join("kept"), o.copy_most, o.room, used) {
                        mark.kept_bytes += n;
                    }
                }
            }
            // Written into the mark as it is now (Stop or an agent connecting may have changed it meanwhile).
            if !self.save(project, taken, |m| {
                m.files[i] = mark.files[i].clone();
                m.kept_bytes = mark.kept_bytes;
            })? {
                return Ok(());
            }
        }
        lock(&self.progress).remove(&project);
        self.save(project, taken, |m| m.pending = false)?;
        Ok(())
    }

    /// Change the mark taken at `taken` as it is on disk, while it is still in use with its datasets being read: false
    /// when it is not (replaced, or Stop said).
    fn save(&self, project: i64, taken: i64, f: impl FnOnce(&mut Mark)) -> Result<bool> {
        let _writing = lock(&self.writing);
        let Some((at, mut m)) = self.mark_at(project, taken) else { return Ok(false) };
        if !m.pending {
            return Ok(false);
        }
        f(&mut m);
        own::write(at.join("mark.json"), json(&m)?)?;
        Ok(true)
    }

    /// Work out what a changed dataset's print says of it now, kept beside the mark.
    fn count(&self, project: i64, taken: i64, path: &str) -> Result<()> {
        let Some((at, mark)) = self.mark_at(project, taken) else { return Ok(()) };
        let Some(print) = mark.files.iter().find(|f| f.path == path).and_then(|f| f.print.clone()) else { return Ok(()) };
        let p = Path::new(path);
        let Ok(m) = std::fs::metadata(p) else { return Ok(()) };
        if crate::cloud::is_online_only(p) {
            return Ok(());
        }
        let o = self.options();
        let stop = || self.stop_running.load(Ordering::Relaxed);
        let since = crate::prints::since(p, &print, &at.join("prints"), &self.job(&o, Level::Rows, &stop))?;
        // Changed again while it was read: worked out again when next asked.
        if std::fs::metadata(p).is_ok_and(|n| n.len() != m.len() || mtime_ms(&n) != mtime_ms(&m)) {
            return Ok(());
        }
        let mut all = read_since(&at);
        all.insert(path.to_string(), (m.len(), mtime_ms(&m), since));
        if self.mark_at(project, taken).is_some() {
            own::write(at.join("since.json"), json(&all)?)?;
        }
        Ok(())
    }

    /// What has changed in the project since its mark; None without a mark. `count`: work out, on the worker, what
    /// each changed dataset's print says of it (else only what is known already is said).
    /// The files of the project written again with what they held at its mark: see `taken_back`.
    pub fn taken_back(&self, project: i64) -> HashMap<String, i64> {
        match (self.current(project), self.get(project)) {
            (Some(at), Some(mark)) => taken_back(&mark, &at.join("kept")),
            _ => HashMap::new(),
        }
    }

    pub fn changes(&self, project: i64, index: &Index, scope: &Scope, count: bool) -> Result<Option<Changes>> {
        let (Some(at), Some(mark)) = (self.current(project), self.get(project)) else { return Ok(None) };
        let mut ch = changes_since(&mark, &at.join("kept"), index, scope)?;
        // Work is asked for by the name the mark is kept under, which a mark said again (`touch`) no longer has as
        // its time: asked for by that time, none of it would be done, and the page would ask without end.
        let named = at.file_name().and_then(|n| n.to_str()).and_then(|n| n.parse::<i64>().ok()).unwrap_or(mark.taken);
        // A mark whose datasets are still to be read (frds was closed partway): read them now.
        if mark.pending && count {
            self.enqueue(Work::Fill { project, taken: named });
        }
        let known = read_since(&at);
        for c in ch.changes.iter_mut().filter(|c| c.what == "changed" && c.group == "data") {
            let Some(f) = mark.files.iter().find(|f| f.path == c.path) else { continue };
            c.not_read = f.not_read.clone();
            let Some(print) = &f.print else { continue };
            let Ok(m) = std::fs::metadata(&c.path) else { continue };
            match known.get(&c.path) {
                Some((size, mtime, s)) if *size == m.len() && *mtime == mtime_ms(&m) => {
                    c.columns_changed = s.columns.clone();
                    c.row_shift = s.rows.clone();
                    c.rows = Some((c.rows.and_then(|r| r.0).or(Some(print.rows)), Some(s.rows_now)));
                }
                _ if count && !crate::cloud::is_online_only(Path::new(&c.path)) => {
                    c.counting = true;
                    self.enqueue(Work::Since { project, taken: named, path: c.path.clone() });
                }
                _ => {}
            }
            if c.rows.is_none_or(|r| r.0.is_none()) {
                c.rows = Some((Some(print.rows), c.rows.and_then(|r| r.1)));
            }
        }
        ch.reading = mark.pending.then(|| lock(&self.progress).get(&project).copied().unwrap_or((0, mark.files.iter().filter(|f| group(Path::new(&f.path)) == "data").count())));
        ch.printed = mark.files.iter().filter(|f| f.print.is_some()).count();
        Ok(Some(ch))
    }
}

/// Keep a copy of a file in `kept_dir` under its own name if it is small enough and there is room: the bytes kept, or
/// None (and why not, in `f.not_kept`).
fn keep(f: &mut Marked, i: usize, kept_dir: &Path, most: u64, room: u64, used: u64) -> Option<u64> {
    let p = PathBuf::from(&f.path);
    if f.size > most {
        f.not_kept = Some("large".into());
        return None;
    }
    if used + f.size > room {
        f.not_kept = Some("room".into());
        return None;
    }
    if crate::cloud::is_online_only(&p) {
        f.not_kept = Some("cloud".into());
        return None;
    }
    // Under its own name, so a comparison with it reads as the file's two versions.
    let file_name = p.file_name()?;
    let to = kept_dir.join(i.to_string()).join(file_name);
    if own::create_dir_all(kept_dir.join(i.to_string())).is_err() || own::copy_in_as_it_was(&p, &to).is_err() {
        return None;
    }
    // Changed while it was copied: the copy is not what was there, so it is not kept.
    if unchanged(f) {
        f.kept = Some(format!("{i}/{}", file_name.to_string_lossy()));
        Some(f.size)
    } else {
        let _ = own::remove_file(&to);
        f.not_kept = Some("moving".into());
        None
    }
}

fn read_since(at: &Path) -> SinceKept {
    std::fs::read(at.join("since.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Whether two files hold the same bytes.
fn same_bytes(a: &Path, b: &Path) -> bool {
    matches!((std::fs::read(a), std::fs::read(b)), (Ok(x), Ok(y)) if x == y)
}

fn lines(before: &Path, now: &Path) -> Option<(usize, usize)> {
    let a = std::fs::read(before).ok()?;
    let b = std::fs::read(now).ok()?;
    let (mut a, mut b) = (String::from_utf8_lossy(&a).into_owned(), String::from_utf8_lossy(&b).into_owned());
    // A notebook's code is compared, not its JSON: run again, its outputs and counts change and its code does not.
    if now.extension().is_some_and(|e| e.eq_ignore_ascii_case("ipynb")) {
        if let (Some(x), Some(y)) = (crate::links::notebook_cells(&a), crate::links::notebook_cells(&b)) {
            (a, b) = (x, y);
        }
    }
    let diff = similar::TextDiff::from_lines(&a, &b);
    let (mut added, mut removed) = (0, 0);
    for c in diff.iter_all_changes() {
        match c.tag() {
            similar::ChangeTag::Insert => added += 1,
            similar::ChangeTag::Delete => removed += 1,
            similar::ChangeTag::Equal => {}
        }
    }
    Some((added, removed))
}

/// The files written again with what they held at the mark (an edit taken back), whatever their time now says:
/// by `path_key`, the time each had at the mark, in seconds. Only files a copy was kept of can be told.
pub fn taken_back(mark: &Mark, kept_dir: &Path) -> HashMap<String, i64> {
    let mut same = HashMap::new();
    for f in &mark.files {
        let (Some(k), Ok(m)) = (&f.kept, std::fs::metadata(&f.path)) else { continue };
        if m.len() == f.size && mtime_ms(&m) != f.mtime && same_bytes(&kept_dir.join(k), Path::new(&f.path)) {
            same.insert(crate::store::path_key_of(&f.path), f.mtime / 1000);
        }
    }
    same
}

/// What changed between a mark and the files now: sizes, times, columns and lines, nothing read whole.
pub fn changes_since(mark: &Mark, kept_dir: &Path, index: &Index, scope: &Scope) -> Result<Changes> {
    let now: HashMap<String, i64> = listed(index, scope)?.into_iter().collect();
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    // Files whose time changed but whose contents are as at the mark.
    let same = taken_back(mark, kept_dir);
    for f in &mark.files {
        seen.insert(f.path.clone());
        let p = Path::new(&f.path);
        let g = group(p);
        let kept = f.kept.as_ref().map(|k| kept_dir.join(k).to_string_lossy().into_owned());
        let Ok(m) = std::fs::metadata(p) else {
            out.push(Change { path: f.path.clone(), group: g, what: "removed", time: mark.taken, kept, not_kept: f.not_kept.clone(), ..Default::default() });
            continue;
        };
        let mtime = mtime_ms(&m);
        if m.len() == f.size && mtime == f.mtime {
            continue;
        }
        // Written again with what it held at the mark (an edit taken back): not a change, whatever its time says.
        if same.contains_key(&crate::store::path_key_of(&f.path)) {
            continue;
        }
        let mut c = Change { path: f.path.clone(), group: g, what: "changed", time: mtime, kept: kept.clone(), not_kept: f.not_kept.clone(), ..Default::default() };
        if g == "data" {
            let (rows, cols) = shape(index, p, now.get(&f.path).copied(), mtime);
            if rows.is_some() || f.rows.is_some() {
                c.rows = Some((f.rows, rows));
            }
            if let (Some(before), Some(after)) = (&f.columns, &cols) {
                let was: HashMap<&str, &str> = before.iter().map(|(n, t)| (n.as_str(), t.as_str())).collect();
                let is: HashMap<&str, &str> = after.iter().map(|(n, t)| (n.as_str(), t.as_str())).collect();
                c.columns_added = after.iter().filter(|(n, _)| !was.contains_key(n.as_str())).map(|(n, _)| n.clone()).collect();
                c.columns_dropped = before.iter().filter(|(n, _)| !is.contains_key(n.as_str())).map(|(n, _)| n.clone()).collect();
                c.columns_retyped = after
                    .iter()
                    .filter_map(|(n, t)| was.get(n.as_str()).filter(|w| **w != t.as_str()).map(|w| (n.clone(), w.to_string(), t.clone())))
                    .collect();
            }
        } else if let Some(k) = &kept {
            c.lines = lines(Path::new(k), p);
        }
        out.push(c);
    }
    for path in now.keys() {
        if seen.contains(path) {
            continue;
        }
        let p = Path::new(path);
        let Ok(m) = std::fs::metadata(p) else { continue };
        if !m.is_file() {
            continue;
        }
        let g = group(p);
        let mtime = mtime_ms(&m);
        let mut c = Change { path: path.clone(), group: g, what: "added", time: mtime, ..Default::default() };
        if g == "data" {
            let (rows, cols) = shape(index, p, now.get(path).copied(), mtime);
            c.rows = rows.map(|r| (None, Some(r)));
            c.columns_added = cols.unwrap_or_default().into_iter().map(|(n, _)| n).collect();
        }
        out.push(c);
    }
    let was_stale: HashSet<&str> = mark.stale.iter().map(String::as_str).collect();
    // An output is not out of date for a file that only looks newer (its contents as at the mark).
    let stale: Vec<_> = index.graph_as(scope, &same)?.stale.into_iter().filter(|s| !was_stale.contains(s.path.as_str())).collect();
    let already = mark.stale.len();
    for s in stale {
        {
            let time = std::fs::metadata(&s.because).map(|m| mtime_ms(&m)).unwrap_or(0);
            out.push(Change { path: s.path.clone(), group: "stale", what: "stale", time, because: Some(s.because), upstream: s.upstream, ..Default::default() });
        }
    }
    out.sort_by(|a, b| b.time.cmp(&a.time).then_with(|| a.path.cmp(&b.path)));
    Ok(Changes { taken: mark.taken, why: mark.why.clone(), kept_bytes: mark.kept_bytes, changes: out, reading: None, printed: 0, already_stale: already })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::{indexed, rescan, write};

    /// A made-up project: raw data, a script cleaning it, the clean data and a table made from it.
    fn project() -> (tempfile::TempDir, tempfile::TempDir, Index, Scope, Vec<String>) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(root, "data/raw.csv", b"id,x\n1,10\n2,20\n3,30\n");
        write(root, "code/clean.py", b"import pandas as pd\nd = pd.read_csv('data/raw.csv')\nd.to_csv('data/clean.csv')\n");
        write(root, "data/clean.csv", b"id,x\n1,10\n2,20\n3,30\n");
        write(root, "code/table.py", b"import pandas as pd\nd = pd.read_csv('data/clean.csv')\nd.to_csv('out/table.csv')\n");
        write(root, "out/table.csv", b"id,x\n1,10\n");
        let (index, scope) = indexed(&[root]);
        let folders = vec![root.to_string_lossy().into_owned()];
        let own = tempfile::tempdir().unwrap();
        own::claim(own.path());
        (dir, own, index, scope, folders)
    }

    fn marks(own: &Path, level: Level, copies: bool) -> Marks {
        let m = Marks::new(own.join("marks"));
        m.set_options(Options { level, copies, pace: Pace { gentle: false }, ..Default::default() });
        m
    }

    /// Wait so that a file written next has a later time than the mark's.
    fn later() {
        std::thread::sleep(std::time::Duration::from_millis(30));
    }

    #[test]
    fn nothing_changed_right_after_a_mark() {
        let (_dir, own, index, scope, folders) = project();
        let marks = marks(own.path(), Level::Off, false);
        assert!(marks.changes(1, &index, &scope, true).unwrap().is_none(), "no mark yet");
        let mark = marks.take(1, &index, &scope, &folders, "Claude Code").unwrap().unwrap();
        assert_eq!(mark.why, "Claude Code");
        assert_eq!(mark.files.len(), 5);
        assert!(!mark.pending, "datasets are not read unless asked to");
        let data = |f: &&Marked| f.path.ends_with(".csv");
        assert!(mark.files.iter().filter(|f| !data(f)).all(|f| f.kept.is_some()), "every small script kept: {:?}", mark.files);
        assert!(mark.files.iter().filter(data).all(|f| f.kept.is_none() && f.print.is_none()), "{:?}", mark.files);
        let ch = marks.changes(1, &index, &scope, true).unwrap().unwrap();
        assert!(ch.changes.is_empty(), "{:?}", ch.changes);
        assert!(ch.kept_bytes > 0);
    }

    #[test]
    fn a_script_and_its_data_changed_a_file_added_and_one_removed() {
        let (dir, own, index, scope, folders) = project();
        let root = dir.path();
        let marks = marks(own.path(), Level::Rows, false);
        marks.take(7, &index, &scope, &folders, "").unwrap();
        marks.settle();
        later();
        write(root, "code/clean.py", b"import pandas as pd\nd = pd.read_csv('data/raw.csv')\nd = d[d.x > 10]\nd.to_csv('data/clean.csv')\n");
        write(root, "data/clean.csv", b"id,x,y\n2,20,1\n3,30,1\n");
        write(root, "code/extra.do", b"use data/clean.csv\n");
        std::fs::remove_file(root.join("out/table.csv")).unwrap();
        rescan(&index, &scope);
        let first = marks.changes(7, &index, &scope, true).unwrap().unwrap();
        assert!(first.changes.iter().any(|c| c.path.ends_with("clean.csv") && c.counting), "counted on the worker, not while the page waits");
        marks.settle();
        let ch = marks.changes(7, &index, &scope, true).unwrap().unwrap();
        let find = |end: &str| ch.changes.iter().find(|c| c.path.replace('\\', "/").ends_with(end) && c.group != "stale").unwrap_or_else(|| panic!("{end} in {:?}", ch.changes));
        let script = find("code/clean.py");
        assert_eq!((script.group, script.what, script.lines), ("scripts", "changed", Some((1, 0))));
        let kept = Path::new(script.kept.as_ref().expect("a copy to compare with"));
        assert_eq!(kept.file_name().unwrap(), "clean.py", "under its own name");
        assert!(std::fs::read_to_string(kept).unwrap().lines().count() == 3, "as it was at the mark");
        let data = find("data/clean.csv");
        assert_eq!((data.group, data.what, data.counting), ("data", "changed", false));
        assert_eq!(data.columns_added, vec!["y".to_string()]);
        assert_eq!(data.rows, Some((Some(3), Some(2))), "a CSV file's rows counted");
        assert_eq!(find("code/extra.do").what, "added");
        assert_eq!(find("out/table.csv").what, "removed");
        assert!(!ch.changes.iter().any(|c| c.path.ends_with("raw.csv")), "raw data did not change");
    }

    #[test]
    fn a_notebook_run_again_is_told_from_one_whose_code_changed() {
        let (dir, own, index, scope, folders) = project();
        let root = dir.path();
        let nb = |code: &str, count: u32, out: &str| {
            format!(r#"{{"cells":[{{"cell_type":"code","execution_count":{count},"source":["{code}"],"outputs":[{{"output_type":"stream","text":["{out}\n"]}}]}}]}}"#).into_bytes()
        };
        write(root, "code/run.ipynb", &nb("print(1)", 1, "1"));
        write(root, "code/edit.ipynb", &nb("print(1)", 1, "1"));
        rescan(&index, &scope);
        let marks = marks(own.path(), Level::Rows, false);
        marks.take(7, &index, &scope, &folders, "").unwrap();
        marks.settle();
        later();
        write(root, "code/run.ipynb", &nb("print(1)", 2, "1 again"));
        write(root, "code/edit.ipynb", &nb("print(2)", 2, "2"));
        rescan(&index, &scope);
        marks.settle();
        let ch = marks.changes(7, &index, &scope, true).unwrap().unwrap();
        let find = |end: &str| ch.changes.iter().find(|c| c.path.replace('\\', "/").ends_with(end) && c.group != "stale").unwrap_or_else(|| panic!("{end} in {:?}", ch.changes));
        assert_eq!(find("code/run.ipynb").lines, Some((0, 0)), "outputs only: no line of code");
        assert_eq!(find("code/edit.ipynb").lines, Some((1, 1)), "a line of code, not of JSON");
    }

    #[test]
    fn an_output_out_of_date_since_the_mark() {
        let (dir, own, index, scope, folders) = project();
        // Made in order, hours ago: the table after everything it is made from, so the script changed now is newer.
        let ago = |h: u64| std::time::SystemTime::now() - std::time::Duration::from_secs(h * 3600);
        for (f, h) in [("data/raw.csv", 3), ("code/clean.py", 3), ("data/clean.csv", 2), ("code/table.py", 2), ("out/table.csv", 1)] {
            std::fs::File::options().write(true).open(dir.path().join(f)).unwrap().set_modified(ago(h)).unwrap();
        }
        rescan(&index, &scope);
        let marks = marks(own.path(), Level::Off, false);
        marks.take(2, &index, &scope, &folders, "").unwrap();
        later();
        write(dir.path(), "code/table.py", b"import pandas as pd\nd = pd.read_csv('data/clean.csv')\nd.head().to_csv('out/table.csv')\n");
        rescan(&index, &scope);
        let ch = marks.changes(2, &index, &scope, true).unwrap().unwrap();
        let stale = ch.changes.iter().find(|c| c.what == "stale").unwrap_or_else(|| panic!("{:?}", ch.changes));
        assert!(stale.path.replace('\\', "/").ends_with("out/table.csv"));
        assert!(stale.because.as_ref().unwrap().replace('\\', "/").ends_with("code/table.py"));
    }

    #[test]
    fn an_edit_taken_back_is_not_a_change_nor_what_it_made_out_of_date() {
        let (dir, own, index, scope, folders) = project();
        let ago = |h: u64| std::time::SystemTime::now() - std::time::Duration::from_secs(h * 3600);
        for (f, h) in [("data/raw.csv", 5), ("code/clean.py", 5), ("data/clean.csv", 4), ("code/table.py", 4), ("out/table.csv", 3)] {
            std::fs::File::options().write(true).open(dir.path().join(f)).unwrap().set_modified(ago(h)).unwrap();
        }
        rescan(&index, &scope);
        let marks = marks(own.path(), Level::Off, false);
        marks.take(11, &index, &scope, &folders, "").unwrap();
        later();
        // The script written again with the same words: newer, but as it was.
        let script = std::fs::read(dir.path().join("code/clean.py")).unwrap();
        write(dir.path(), "code/clean.py", &script);
        rescan(&index, &scope);
        let ch = marks.changes(11, &index, &scope, true).unwrap().unwrap();
        assert!(ch.changes.is_empty(), "{:?}", ch.changes);
        // The project's health agrees: by its time alone the script makes its outputs out of date, but not as it was.
        assert!(!index.graph(&scope).unwrap().stale.is_empty());
        assert!(index.graph_as(&scope, &marks.taken_back(11)).unwrap().stale.is_empty());
        // Changed in earnest, it does again.
        later();
        write(dir.path(), "code/clean.py", b"import pandas as pd\nd = pd.read_csv('data/raw.csv')\nd.to_csv('data/clean.csv')\n# more\n");
        assert!(marks.taken_back(11).is_empty());
    }

    #[test]
    fn a_mark_said_again_keeps_its_copies_and_a_copy_held_open_does_not_stop_the_next() {
        let (_dir, own, index, scope, folders) = project();
        let marks = marks(own.path(), Level::Off, false);
        let first = marks.take(4, &index, &scope, &folders, "Claude Code").unwrap().unwrap();
        later();
        marks.touch(4, "Codex").unwrap();
        let again = marks.get(4).unwrap();
        assert_eq!(again.why, "Codex");
        assert!(again.taken > first.taken);
        assert_eq!(again.files, first.files, "the same copies");
        // A copy open elsewhere (a Compare tab) while the next mark is taken.
        let ch = marks.changes(4, &index, &scope, true).unwrap().unwrap();
        assert!(ch.changes.is_empty());
        let kept = marks.current(4).unwrap().join("kept").join(first.files.iter().find_map(|f| f.kept.clone()).unwrap());
        let held = std::fs::File::open(&kept).unwrap();
        later();
        marks.take(4, &index, &scope, &folders, "").unwrap().unwrap();
        assert_eq!(marks.get(4).unwrap().why, "", "the new mark is in use");
        drop(held);
    }

    #[test]
    fn a_new_mark_replaces_the_last_and_a_removed_project_forgets_it() {
        let (dir, own, index, scope, folders) = project();
        let marks = marks(own.path(), Level::Off, false);
        marks.take(3, &index, &scope, &folders, "").unwrap();
        later();
        write(dir.path(), "code/table.py", b"# changed\n");
        rescan(&index, &scope);
        assert!(!marks.changes(3, &index, &scope, true).unwrap().unwrap().changes.is_empty());
        marks.take(3, &index, &scope, &folders, "Codex").unwrap();
        let ch = marks.changes(3, &index, &scope, true).unwrap().unwrap();
        assert_eq!(ch.why, "Codex");
        assert!(ch.changes.is_empty(), "the output out of date already at the new mark is not new: {:?}", ch.changes);
        let dirs = std::fs::read_dir(own.path().join("marks").join("3")).unwrap().flatten().filter(|e| e.path().is_dir()).count();
        assert_eq!(dirs, 1, "the mark before is gone");
        marks.forget(3);
        assert!(marks.get(3).is_none());
    }

    fn panel(rows: &[(u32, u32, String)]) -> Vec<u8> {
        let mut out = String::from("id,year,x\n");
        for (id, year, x) in rows {
            out.push_str(&format!("{id},{year},{x}\n"));
        }
        out.into_bytes()
    }

    fn a_panel() -> Vec<(u32, u32, String)> {
        (1..=100).flat_map(|id| [2020, 2021].map(|y| (id, y, format!("{}.5", id * 10 + y % 10)))).collect()
    }

    #[test]
    fn a_datasets_rows_added_dropped_and_changed_counted_without_a_copy() {
        let (dir, own, index, scope, folders) = project();
        let before = a_panel();
        write(dir.path(), "data/panel.csv", &panel(&before));
        rescan(&index, &scope);
        let marks = marks(own.path(), Level::Rows, false);
        let mark = marks.take(5, &index, &scope, &folders, "Codex").unwrap().unwrap();
        assert!(mark.pending, "the datasets are read after");
        marks.settle();
        let mark = marks.get(5).unwrap();
        assert!(!mark.pending);
        let at_mark = mark.files.iter().find(|f| f.path.ends_with("panel.csv")).unwrap();
        assert!(at_mark.kept.is_none(), "no copy of a dataset unless asked for");
        let print = at_mark.print.as_ref().expect("a print");
        assert_eq!(print.rows, 200);
        assert!(print.key_filter.as_ref().is_some_and(|k| k.columns.iter().map(|c| c.0.as_str()).eq(["id", "year"])), "{print:?}");
        let x = print.columns.iter().find(|c| c.name == "x").unwrap();
        assert!(x.min.is_some() && x.mean.is_some());
        later();
        // Firms 1 to 5 dropped (10 rows), 7 values changed, 3 rows added.
        let mut now: Vec<(u32, u32, String)> = before.iter().filter(|r| r.0 > 5).cloned().collect();
        for r in now.iter_mut().filter(|r| r.1 == 2020).take(7) {
            r.2 = "0.25".into();
        }
        now.extend([(101, 2020, "1.5".into()), (102, 2020, "2.5".into()), (101, 2021, "3.5".into())]);
        write(dir.path(), "data/panel.csv", &panel(&now));
        rescan(&index, &scope);
        marks.changes(5, &index, &scope, true).unwrap();
        marks.settle();
        let ch = marks.changes(5, &index, &scope, true).unwrap().unwrap();
        let c = ch.changes.iter().find(|c| c.path.ends_with("panel.csv")).unwrap();
        assert_eq!(c.rows, Some((Some(200), Some(193))));
        let r = c.row_shift.as_ref().expect("rows counted");
        let near = |a: u64, b: u64| a.abs_diff(b) <= 2;
        assert!(near(r.added, 3) && near(r.dropped, 10) && r.changed.is_some_and(|n| near(n, 7)) && r.repeated.is_none(), "{r:?}");
        assert_eq!(r.key, vec!["id".to_string(), "year".to_string()]);
        let id = c.columns_changed.iter().find(|s| s.name == "id").expect("id's max changed");
        assert_eq!(id.max, Some((Some("100".into()), Some("102".into()))));
        assert!(c.columns_changed.iter().any(|s| s.name == "x" && s.mean.is_some()));
        assert!(c.kept.is_none());
    }

    #[test]
    fn a_mark_said_again_still_has_its_datasets_counted() {
        let (dir, own, index, scope, folders) = project();
        let before = a_panel();
        write(dir.path(), "data/panel.csv", &panel(&before));
        rescan(&index, &scope);
        let marks = marks(own.path(), Level::Rows, false);
        marks.take(9, &index, &scope, &folders, "").unwrap();
        marks.settle();
        later();
        marks.touch(9, "Codex").unwrap();
        later();
        write(dir.path(), "data/panel.csv", &panel(&before[..150]));
        rescan(&index, &scope);
        marks.changes(9, &index, &scope, true).unwrap();
        marks.settle();
        let ch = marks.changes(9, &index, &scope, true).unwrap().unwrap();
        let c = ch.changes.iter().find(|c| c.path.ends_with("panel.csv")).unwrap();
        assert!(!c.counting && c.row_shift.is_some(), "counted, not asked for again");
    }

    #[test]
    fn rows_repeated_by_a_bad_merge_are_said_to_be() {
        let (dir, own, index, scope, folders) = project();
        let before = a_panel();
        write(dir.path(), "data/panel.csv", &panel(&before));
        rescan(&index, &scope);
        let marks = marks(own.path(), Level::Rows, false);
        marks.take(8, &index, &scope, &folders, "").unwrap();
        marks.settle();
        later();
        let twice: Vec<_> = before.iter().chain(before.iter()).cloned().collect();
        write(dir.path(), "data/panel.csv", &panel(&twice));
        rescan(&index, &scope);
        marks.changes(8, &index, &scope, true).unwrap();
        marks.settle();
        let ch = marks.changes(8, &index, &scope, true).unwrap().unwrap();
        let r = ch.changes.iter().find(|c| c.path.ends_with("panel.csv")).and_then(|c| c.row_shift.clone()).expect("rows counted");
        // About: the distinct keys are estimated, a percent or so off.
        assert!(r.added.abs_diff(200) <= 6 && r.dropped <= 6, "{r:?}");
        assert!(r.repeated.is_some_and(|n| n.abs_diff(200) <= 6), "{r:?}");
    }

    #[test]
    fn a_dataset_changed_before_its_turn_and_reading_stopped_partway_then_resumed() {
        let (dir, own, index, scope, folders) = project();
        write(dir.path(), "data/panel.csv", &panel(&a_panel()));
        rescan(&index, &scope);
        let marks = marks(own.path(), Level::Columns, false);
        let mark = marks.take(9, &index, &scope, &folders, "").unwrap().unwrap();
        // The agent writes the panel before the worker gets to it.
        later();
        write(dir.path(), "data/panel.csv", &panel(&a_panel()[..50]));
        // frds closed before anything was read: a new start reads what is left, and the panel is said to have moved.
        drop(marks);
        let again = self::marks(own.path(), Level::Columns, false);
        let ch = again.changes(9, &index, &scope, true).unwrap().unwrap();
        assert!(ch.reading.is_some(), "still to read");
        again.settle();
        let m = again.get(9).unwrap();
        assert!(!m.pending && m.taken == mark.taken);
        let panel = m.files.iter().find(|f| f.path.ends_with("panel.csv")).unwrap();
        assert_eq!((panel.print.is_none(), panel.not_read.as_deref()), (true, Some("moving")));
        assert!(m.files.iter().filter(|f| f.path.ends_with("raw.csv")).all(|f| f.print.is_some()));
        // Stopped by the person: what is left is left.
        let m2 = again.take(9, &index, &scope, &folders, "").unwrap().unwrap();
        assert!(m2.pending);
        again.stop_reading(9).unwrap();
        again.settle();
        let m2 = again.get(9).unwrap();
        assert!(!m2.pending && m2.files.iter().any(|f| f.not_read.as_deref() == Some("stopped")));
    }

    #[test]
    fn leftover_folders_of_a_mark_cut_short_are_removed() {
        let (_dir, own, index, scope, folders) = project();
        let marks = marks(own.path(), Level::Off, false);
        marks.take(10, &index, &scope, &folders, "").unwrap();
        let stray = own.path().join("marks").join("10").join("123");
        own::create_dir_all(&stray).unwrap();
        let _ = Marks::new(own.path().join("marks"));
        assert!(!stray.exists());
        assert!(marks.get(10).is_some());
    }

    #[test]
    fn copies_of_datasets_only_when_asked_for() {
        let (_dir, own, index, scope, folders) = project();
        let marks = marks(own.path(), Level::Off, true);
        marks.take(6, &index, &scope, &folders, "").unwrap();
        marks.settle();
        let mark = marks.get(6).unwrap();
        assert!(mark.files.iter().all(|f| f.kept.is_some()), "{:?}", mark.files);
    }
}
