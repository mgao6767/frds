//! Background indexing: a single worker scans folders one job at a time.
//!
//! Jobs come from opening a project, the Rescan command, the folder watcher
//! and the periodic rescan. A folder already waiting is not queued twice.

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use notify_debouncer_mini::notify::event::{AccessKind, AccessMode};
use notify_debouncer_mini::notify::{self, EventHandler, EventKind, RecommendedWatcher, RecursiveMode, Watcher, WatcherKind};
use notify_debouncer_mini::{new_debouncer_opt, Config as DebounceConfig, DebounceEventResult, Debouncer};
use serde::Serialize;

use crate::settings::Store as SettingsStore;
use crate::store::{Index, Scope, Summary};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub folder: String,
    pub done: u64,
    pub total: u64,
    /// Folders still waiting after this one.
    pub queued: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Done {
    pub summary: Summary,
    /// Files that changed on disk, when a scan came from the watcher.
    pub changed: Vec<String>,
}

/// Where the indexer reports to: the app window, or a test.
pub trait Report: Send + Sync + 'static {
    fn progress(&self, p: Progress);
    fn done(&self, d: Done);
    /// What scripts read and write is worked out, while a scan still reads the folder's other files.
    fn linked(&self, _summary: Summary) {}
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<(i64, PathBuf, Vec<String>)>,
    waiting: HashSet<i64>,
}

pub struct Indexer {
    index: Arc<Index>,
    settings: Arc<SettingsStore>,
    scope: Mutex<Scope>,
    queue: Mutex<Queue>,
    wake: Condvar,
    paused: AtomicBool,
    busy: AtomicBool,
    watchers: Mutex<Vec<Debouncer<ChangesOnly>>>,
    /// Folders of other projects watched as well, as (folder, its project folder's root, the
    /// folder watched within it): literature folders, whose new PDFs are read wherever they are.
    extra: Mutex<Vec<(i64, PathBuf, PathBuf)>>,
    note_of: Box<dyn Fn(&str) -> String + Send + Sync>,
}

impl Indexer {
    pub fn start(
        index: Arc<Index>,
        settings: Arc<SettingsStore>,
        note_of: Box<dyn Fn(&str) -> String + Send + Sync>,
        report: Arc<dyn Report>,
    ) -> Arc<Indexer> {
        let me = Arc::new(Indexer {
            index,
            settings,
            scope: Mutex::new(Scope::default()),
            queue: Mutex::new(Queue::default()),
            wake: Condvar::new(),
            paused: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            watchers: Mutex::new(Vec::new()),
            extra: Mutex::new(Vec::new()),
            note_of,
        });
        let worker = me.clone();
        let r = report.clone();
        std::thread::spawn(move || worker.run(r));
        let timer = me.clone();
        std::thread::spawn(move || timer.periodic());
        me
    }

    pub fn scope(&self) -> Scope {
        self.scope.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// Switch to another project's folders: watch them and scan them.
    pub fn set_scope(self: &Arc<Self>, scope: Scope) {
        *self.scope.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = scope.clone();
        {
            let mut q = self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let extra = self.extra.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            q.jobs.retain(|j| scope.folders.iter().any(|f| f.0 == j.0) || extra.iter().any(|f| f.0 == j.0));
            q.waiting = q.jobs.iter().map(|j| j.0).collect();
        }
        self.rewatch();
        self.rescan();
    }

    /// New path variables for the current project; nothing needs rescanning,
    /// since they are applied when links are looked up.
    pub fn set_vars(&self, vars: Vec<(String, String)>) {
        self.scope.lock().unwrap_or_else(std::sync::PoisonError::into_inner).vars = vars;
    }

    /// Queue every folder of the current project.
    pub fn rescan(&self) {
        for (id, path) in self.scope().folders {
            self.enqueue(id, path, Vec::new());
        }
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::SeqCst);
        self.wake.notify_all();
    }

    fn enqueue(&self, id: i64, path: PathBuf, changed: Vec<String>) {
        let mut q = self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if q.waiting.insert(id) {
            q.jobs.push_back((id, path, changed));
        } else if let Some(job) = q.jobs.iter_mut().find(|j| j.0 == id) {
            job.2.extend(changed);
        }
        self.wake.notify_all();
    }

    /// Watch folders of other projects too (literature folders). They are not scanned now: a
    /// project of its own may be large, and frds starts first (`scan_folder`, once it has settled,
    /// for one with a new PDF).
    pub fn set_extra(self: &Arc<Self>, extra: Vec<(i64, PathBuf, PathBuf)>) {
        let same = *self.extra.lock().unwrap_or_else(std::sync::PoisonError::into_inner) == extra;
        if same {
            return;
        }
        *self.extra.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = extra;
        self.rewatch();
    }

    /// The other projects' folders watched: (folder, its root, the folder watched within it).
    pub fn extra(&self) -> Vec<(i64, PathBuf, PathBuf)> {
        self.extra.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// Scan a folder, after what is queued.
    pub fn scan_folder(&self, id: i64, root: PathBuf) {
        self.enqueue(id, root, Vec::new());
    }

    /// Nothing being scanned and nothing waiting.
    pub fn idle(&self) -> bool {
        !self.busy.load(Ordering::SeqCst) && self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).jobs.is_empty()
    }

    /// Watch the current folders, or stop watching if that is turned off.
    pub fn rewatch(self: &Arc<Self>) {
        let mut watchers = self.watchers.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        watchers.clear();
        if !self.settings.get().watch_folders {
            return;
        }
        for (id, root) in self.scope().folders {
            let me = Arc::downgrade(self);
            let watched = root.clone();
            let config = DebounceConfig::default().with_timeout(Duration::from_millis(800));
            let debouncer = new_debouncer_opt::<_, ChangesOnly>(config, move |res: DebounceEventResult| {
                let (Ok(events), Some(me)) = (res, me.upgrade()) else { return };
                let settings = me.settings.get();
                let changed: Vec<String> = events
                    .iter()
                    .filter(|e| !ignored(&watched, &e.path, &settings))
                    .map(|e| e.path.to_string_lossy().into_owned())
                    .collect();
                if !changed.is_empty() {
                    me.enqueue(id, watched.clone(), changed);
                }
            });
            if let Ok(mut d) = debouncer {
                if d.watcher().watch(&root, RecursiveMode::Recursive).is_ok() {
                    watchers.push(d);
                }
            }
        }
        // Other projects' literature folders: a change scans the project folder it is in.
        let scope = self.scope();
        for (id, root, within) in self.extra.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone() {
            if scope.folders.iter().any(|f| f.0 == id) {
                continue;
            }
            let me = Arc::downgrade(self);
            let watched = root.clone();
            let config = DebounceConfig::default().with_timeout(Duration::from_millis(800));
            let debouncer = new_debouncer_opt::<_, ChangesOnly>(config, move |res: DebounceEventResult| {
                let (Ok(events), Some(me)) = (res, me.upgrade()) else { return };
                let settings = me.settings.get();
                let changed: Vec<String> = events.iter().filter(|e| !ignored(&watched, &e.path, &settings)).map(|e| e.path.to_string_lossy().into_owned()).collect();
                if !changed.is_empty() {
                    me.enqueue(id, watched.clone(), changed);
                }
            });
            if let Ok(mut d) = debouncer {
                if d.watcher().watch(&within, RecursiveMode::Recursive).is_ok() {
                    watchers.push(d);
                }
            }
        }
    }

    fn run(self: Arc<Self>, report: Arc<dyn Report>) {
        loop {
            let job = {
                let mut q = self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                loop {
                    if !self.paused.load(Ordering::SeqCst) {
                        if let Some(job) = q.jobs.pop_front() {
                            q.waiting.remove(&job.0);
                            // Busy from the moment it is taken: never neither queued nor busy.
                            self.busy.store(true, Ordering::SeqCst);
                            break job;
                        }
                    }
                    q = self.wake.wait(q).unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            };
            self.busy.store(true, Ordering::SeqCst);
            let (id, path, mut changed) = job;
            let folder = path.to_string_lossy().into_owned();
            let settings = self.settings.get();
            let queued = self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).jobs.len();
            let r = report.clone();
            let f = folder.clone();
            let index = self.index.clone();
            let linked_report = report.clone();
            let scope_now = self.scope();
            // A panic in one folder's scan (a file no reader expected) ends that scan, not the indexer.
            let scanned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = self.index.scan_with(
                    (id, &path),
                    &settings,
                    &*self.note_of,
                    |done, total| r.progress(Progress { folder: f.clone(), done, total, queued }),
                    &mut || {
                        if let Ok(summary) = index.summary(&scope_now) {
                            linked_report.linked(summary);
                        }
                    },
                );
            }));
            if scanned.is_err() {
                eprintln!("the scan of {folder} stopped on an error");
            }
            self.busy.store(false, Ordering::SeqCst);
            // With nothing more to scan, the log the scans wrote is folded back into the index.
            if self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).jobs.is_empty() {
                self.index.checkpoint();
            }
            changed.sort();
            changed.dedup();
            let scope = self.scope();
            if let Ok(summary) = self.index.summary(&scope) {
                report.done(Done { summary, changed });
            }
        }
    }

    fn periodic(self: Arc<Self>) {
        let mut last = Instant::now();
        loop {
            std::thread::sleep(Duration::from_secs(30));
            let minutes = self.settings.get().rescan_minutes;
            if minutes > 0 && last.elapsed() >= Duration::from_secs(minutes as u64 * 60) {
                last = Instant::now();
                self.rescan();
            }
        }
    }
}

/// Changes the index does not care about: hidden and skipped folders.
fn ignored(root: &Path, path: &Path, settings: &crate::settings::Settings) -> bool {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components().any(|c| settings.skips(&c.as_os_str().to_string_lossy()))
}

/// Whether a watcher event means something on disk changed. On Linux the
/// watcher also reports files and folders being opened and read, and a scan
/// opens all of them, so each scan would set off the next.
fn is_change(kind: &EventKind) -> bool {
    !matches!(kind, EventKind::Access(a) if *a != AccessKind::Close(AccessMode::Write))
}

/// The system's file watcher, passing on only changes (see `is_change`).
pub struct ChangesOnly(RecommendedWatcher);

impl Watcher for ChangesOnly {
    fn new<F: EventHandler>(mut handler: F, config: notify::Config) -> notify::Result<Self> {
        let only_changes = move |e: notify::Result<notify::Event>| {
            if e.as_ref().map_or(true, |e| is_change(&e.kind)) {
                handler.handle_event(e);
            }
        };
        RecommendedWatcher::new(only_changes, config).map(Self)
    }

    fn watch(&mut self, path: &Path, mode: RecursiveMode) -> notify::Result<()> {
        self.0.watch(path, mode)
    }

    fn unwatch(&mut self, path: &Path) -> notify::Result<()> {
        self.0.unwatch(path)
    }

    fn kind() -> WatcherKind {
        RecommendedWatcher::kind()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    struct ToChannel(Mutex<mpsc::Sender<Done>>);
    impl Report for ToChannel {
        fn progress(&self, _: Progress) {}
        fn done(&self, d: Done) {
            let _ = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).send(d);
        }
    }

    #[test]
    fn opening_or_reading_a_file_is_not_a_change() {
        use notify::event::{CreateKind, ModifyKind};
        assert!(!is_change(&EventKind::Access(AccessKind::Open(AccessMode::Any))));
        assert!(!is_change(&EventKind::Access(AccessKind::Read)));
        assert!(!is_change(&EventKind::Access(AccessKind::Close(AccessMode::Read))));
        assert!(is_change(&EventKind::Access(AccessKind::Close(AccessMode::Write))));
        assert!(is_change(&EventKind::Create(CreateKind::File)));
        assert!(is_change(&EventKind::Modify(ModifyKind::Any)));
    }

    #[test]
    fn scans_watches_and_pauses() {
        let dir = tempfile::tempdir().unwrap();
        let root = crate::files::strip_verbatim(dir.path().canonicalize().unwrap());
        std::fs::write(root.join("a.csv"), "x\n1\n").unwrap();
        let data = tempfile::tempdir().unwrap();
        let index = Arc::new(Index::in_memory());
        let settings = Arc::new(SettingsStore::open(&data.path().join("settings.json")));
        let (tx, rx) = mpsc::channel();
        let ix = Indexer::start(index.clone(), settings, Box::new(|_| String::new()), Arc::new(ToChannel(Mutex::new(tx))));
        let scope = index.scope(&[root.to_string_lossy().into_owned()]).unwrap();
        ix.set_scope(scope);
        let d = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(d.summary.datasets, 1);

        // A new file is noticed by the watcher. macOS may first tell of the folder's making, late,
        // and a scan for that says nothing of b.csv: the word of b.csv is waited for.
        std::fs::write(root.join("b.csv"), "y\n2\n").unwrap();
        let until = std::time::Instant::now() + Duration::from_secs(10);
        let d = loop {
            let d = rx.recv_timeout(until.saturating_duration_since(std::time::Instant::now())).expect("b.csv noticed");
            if d.changed.iter().any(|p| p.ends_with("b.csv")) {
                break d;
            }
        };
        assert_eq!(d.summary.datasets, 2);

        // Nothing runs while paused; the queued scan runs on resume. A scan the watcher began
        // just before the pause finishes first: wait for it, and set aside what it says, which comes
        // a moment after it is no longer busy.
        ix.set_paused(true);
        while ix.busy.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        while rx.recv_timeout(Duration::from_secs(1)).is_ok() {}
        ix.rescan();
        assert!(rx.recv_timeout(Duration::from_millis(800)).is_err());
        ix.set_paused(false);
        assert!(rx.recv_timeout(Duration::from_secs(10)).is_ok());
    }

    #[test]
    fn a_folder_of_another_project_watched_as_well_notices_a_new_file() {
        let (open, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let open = crate::files::strip_verbatim(open.path().canonicalize().unwrap());
        let other = crate::files::strip_verbatim(other.path().canonicalize().unwrap());
        let papers = other.join("papers");
        std::fs::create_dir_all(&papers).unwrap();
        std::fs::write(open.join("a.csv"), "x\n1\n").unwrap();
        let data = tempfile::tempdir().unwrap();
        let index = Arc::new(Index::in_memory());
        let settings = Arc::new(SettingsStore::open(&data.path().join("settings.json")));
        let (tx, rx) = mpsc::channel();
        let ix = Indexer::start(index.clone(), settings, Box::new(|_| String::new()), Arc::new(ToChannel(Mutex::new(tx))));
        ix.set_scope(index.scope(&[open.to_string_lossy().into_owned()]).unwrap());
        rx.recv_timeout(Duration::from_secs(10)).unwrap();
        // The other project's folder, watched for its literature folder within it, is not scanned
        // as it is watched: frds starts first.
        let theirs = index.scope(&[other.to_string_lossy().into_owned()]).unwrap();
        let (id, root) = theirs.folders[0].clone();
        ix.set_extra(vec![(id, root, papers.clone())]);
        assert!(rx.recv_timeout(Duration::from_millis(1500)).is_err(), "nothing scanned as it starts");
        assert!(ix.idle());
        // A file put in it is noticed, though its project is not the one open.
        std::fs::write(papers.join("b.csv"), "y\n2\n").unwrap();
        let d = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(d.changed.iter().any(|p| p.ends_with("b.csv")), "{:?}", d.changed);
        assert_eq!(index.summary(&theirs).unwrap().datasets, 1, "and indexed");
    }
}
