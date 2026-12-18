//! What a project's Git repositories say, read only: what changed since the
//! last commit (the side bar's badges, the viewer's marks, the lineage
//! graph's), and for frds Pro's Compare, a file's history, its versions,
//! tags and recent commits, and what changed since one of them.
//!
//! Nothing under `.git` is written: repositories are opened with isolated
//! options (no system or user configuration, no hooks, no programs run),
//! whoever owns them, and only read. A file only in the cloud (OneDrive,
//! Dropbox, iCloud) is never read here: that would download it.
//!
//! A repository found above a project folder counts only when it tracks files
//! under that folder, so a stray `git init` in a home folder does not mark a
//! whole project untracked; what is reported is limited to the project.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gix::bstr::ByteSlice;
use gix::ObjectId;
use serde::Serialize;

use crate::error::{Error, Result};

/// A version read at most.
const MOST_BYTES: u64 = 64 * 1024 * 1024;
/// The largest untracked file read to tell whether it is a renamed one.
const RENAME_BYTES: u64 = 8 * 1024 * 1024;
/// How long one page of history may take.
const HISTORY_BUDGET: Duration = Duration::from_secs(2);
/// How long a status is good for.
const STATUS_FRESH: Duration = Duration::from_secs(1);

fn err(e: impl std::fmt::Display) -> Error {
    Error::Other(e.to_string())
}

/// A path as compared: `/` for separators, lower case (Windows and macOS file systems ignore case).
fn key(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/").trim_end_matches('/').to_lowercase()
}

fn under(path: &str, dir: &str) -> bool {
    path == dir || path.starts_with(&format!("{dir}/"))
}

/// Whether a file is only in the cloud, so reading it would download it.
/// Whether any of a repository's packs (where most of its history is kept) is only in the cloud.
fn packs_in_cloud(git_dir: &Path) -> bool {
    std::fs::read_dir(git_dir.join("objects").join("pack"))
        .is_ok_and(|d| d.flatten().any(|e| e.metadata().is_ok_and(|m| crate::cloud::entry_online_only(&e.path(), &m))))
}

fn cloud_only(p: &Path) -> bool {
    #[cfg(test)]
    if tests::forced_cloud(p) {
        return true;
    }
    crate::cloud::is_online_only(p)
}

/// A status worked out, when, and for which folders and files.
type Fresh = (Instant, String, Arc<HashMap<String, Status>>);

/// The repositories of a project, opened once.
#[derive(Default)]
pub struct Repos {
    /// By work tree.
    open: Mutex<HashMap<String, gix::ThreadSafeRepository>>,
    /// Folders looked up, and the work tree found for each (None: no repository).
    found: Mutex<HashMap<String, Option<String>>>,
    status: Mutex<Option<Fresh>>,
}

/// One repository, opened for this thread.
pub struct Repo {
    pub work: PathBuf,
    pub repo: gix::Repository,
}

impl Repo {
    /// A path inside the work tree, relative to it with `/`; None outside it.
    pub fn rel(&self, path: &Path) -> Option<String> {
        // Part by part, so a letter whose lower case is longer (İ) cannot shift where the rest starts.
        let parts = |p: &Path| p.to_string_lossy().replace('\\', "/").split('/').filter(|x| !x.is_empty()).map(str::to_string).collect::<Vec<_>>();
        let (w, p) = (parts(&self.work), parts(path));
        if p.len() < w.len() || !w.iter().zip(&p).all(|(a, b)| a.to_lowercase() == b.to_lowercase()) {
            return None;
        }
        Some(p[w.len()..].join("/"))
    }

    fn full(&self, rel: &str) -> PathBuf {
        rel.split('/').fold(self.work.clone(), |p, part| p.join(part))
    }
}

fn open(dir: &Path) -> Option<gix::ThreadSafeRepository> {
    gix::ThreadSafeRepository::discover_opts(dir, Default::default(), |_, _| gix::open::Options::isolated().with_trust(gix::sec::Trust::Full)).ok()
}

impl Repos {
    /// The repository a file or folder is in, if one counts for the project.
    pub fn for_path(&self, path: &Path, folders: &[String]) -> Option<Repo> {
        let dir = if path.is_dir() { path.to_path_buf() } else { path.parent()?.to_path_buf() };
        let dk = key(&dir);
        let work = {
            let cached = self.found.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&dk).cloned();
            match cached {
                Some(w) => w?,
                None => {
                    let w = self.discover(&dir, folders);
                    self.found.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(dk, w.clone());
                    w?
                }
            }
        };
        let ts = self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&work)?.clone();
        let mut repo = ts.to_thread_local();
        // Trees and commits read again and again (a history walk) come from memory.
        repo.object_cache_size_if_unset(16 * 1024 * 1024);
        Some(Repo { work: repo.workdir()?.to_path_buf(), repo })
    }

    fn discover(&self, dir: &Path, folders: &[String]) -> Option<String> {
        let ts = open(dir)?;
        let work = ts.work_dir()?.to_path_buf();
        let wk = key(&work);
        // A repository whose own records are only in the cloud is left alone: reading them would download them.
        let git_dir = ts.git_dir().to_path_buf();
        if cloud_only(&git_dir.join("HEAD")) || cloud_only(&git_dir.join("index")) || packs_in_cloud(&git_dir) {
            return None;
        }
        // Above the project folder this is in, the repository must track files under that folder.
        if let Some(f) = folders.iter().map(|f| key(Path::new(f))).find(|f| under(&key(dir), f)) {
            if under(&f, &wk) && f != wk {
                let prefix = format!("{}/", &f[wk.len() + 1..]);
                let repo = ts.to_thread_local();
                let index = repo.index_or_empty().ok()?;
                let tracks = index.entries().iter().any(|e| e.path(&index).to_str_lossy().to_lowercase().starts_with(&prefix));
                if !tracks {
                    return None;
                }
            }
        }
        self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entry(wk.clone()).or_insert(ts);
        Some(wk)
    }

    /// The repositories of the project: its folders' and those inside them
    /// (a paper's Overleaf clone in `paper/`), found from where its files are; each once.
    pub fn of_project(&self, folders: &[String], files: &[String]) -> Vec<Repo> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let mut dirs: Vec<PathBuf> = folders.iter().map(PathBuf::from).collect();
        let mut seen_dirs = HashSet::new();
        for f in files {
            if let Some(d) = Path::new(f).parent() {
                if seen_dirs.insert(key(d)) {
                    dirs.push(d.to_path_buf());
                }
            }
        }
        for d in dirs {
            if let Some(r) = self.for_path(&d, folders) {
                if seen.insert(key(&r.work)) {
                    out.push(r);
                }
            }
        }
        out
    }

    /// Whether a file's own repository (the innermost one it is in) is this one.
    fn owns(&self, repo: &Repo, path: &Path, folders: &[String]) -> bool {
        self.for_path(path, folders).is_some_and(|r| key(&r.work) == key(&repo.work))
    }

    /// Forget what was found, so a new `git init` or a removed repository is seen.
    pub fn forget(&self) {
        self.found.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
        *self.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Let go of every repository opened (their object caches with them), as when a project is closed.
    pub fn close_all(&self) {
        self.forget();
        self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }
}

// --- Commits and history -----------------------------------------------------

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Commit {
    pub id: String,
    pub short: String,
    /// Milliseconds since the Unix epoch.
    pub time: i64,
    pub author: String,
    pub summary: String,
    /// The file's path in this commit, relative to the work tree (another name before a rename).
    pub path: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct History {
    pub commits: Vec<Commit>,
    /// Where the next page starts, if there is more.
    pub next: Option<String>,
}

fn commit_info(c: &gix::Commit<'_>, path: &str) -> Result<Commit> {
    let id = c.id;
    let author = c.author().map_err(err)?;
    let time = c.time().map_err(err)?.seconds * 1000;
    let summary = c.message().map_err(err)?.summary().to_string();
    Ok(Commit { id: id.to_string(), short: id.to_hex_with_len(7).to_string(), time, author: author.name.to_string(), summary, path: path.to_string() })
}

/// The blob a path has in a commit's tree.
fn entry(repo: &gix::Repository, commit: ObjectId, path: &str) -> Result<Option<ObjectId>> {
    let tree = repo.find_commit(commit).map_err(err)?.tree().map_err(err)?;
    Ok(tree.lookup_entry_by_path(path).map_err(err)?.filter(|e| e.mode().is_blob()).map(|e| e.object_id()))
}

/// Every blob of a tree, by path.
fn blobs(repo: &gix::Repository, tree: ObjectId) -> Result<HashMap<String, ObjectId>> {
    let tree = repo.find_tree(tree).map_err(err)?;
    let mut rec = gix::traverse::tree::Recorder::default();
    tree.traverse().breadthfirst(&mut rec).map_err(err)?;
    Ok(rec.records.into_iter().filter(|r| r.mode.is_blob()).map(|r| (r.filepath.to_string(), r.oid)).collect())
}

fn tree_of(repo: &gix::Repository, commit: ObjectId) -> Result<ObjectId> {
    Ok(repo.find_commit(commit).map_err(err)?.tree_id().map_err(err)?.detach())
}

fn data(repo: &gix::Repository, id: ObjectId) -> Result<Vec<u8>> {
    let header = repo.find_header(id).map_err(err)?;
    if header.size() > MOST_BYTES {
        return Err(Error::Other(crate::t!("compare.tooLarge", name = id.to_hex_with_len(7))));
    }
    Ok(repo.find_blob(id).map_err(err)?.data.clone())
}

fn ext(p: &str) -> String {
    p.rsplit_once('.').map(|(_, e)| e.to_lowercase()).unwrap_or_default()
}

/// Text as compared for being the same: line endings aside.
fn same_text(a: &[u8], b: &[u8]) -> bool {
    a == b || a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n")
}

fn alike(a: &[u8], b: &[u8]) -> f32 {
    let (a, b) = (String::from_utf8_lossy(a), String::from_utf8_lossy(b));
    similar::TextDiff::from_lines(a.as_ref(), b.as_ref()).ratio()
}

/// The path a file had in a commit's parent, when this commit renamed it: a
/// blob of the parent gone from this commit, the same or mostly the same.
fn renamed_from(repo: &gix::Repository, commit: ObjectId, parent: ObjectId, path: &str, now: ObjectId) -> Result<Option<String>> {
    let (here, there) = (blobs(repo, tree_of(repo, commit)?)?, blobs(repo, tree_of(repo, parent)?)?);
    let gone: Vec<(&String, &ObjectId)> = there.iter().filter(|(p, _)| !here.contains_key(*p)).collect();
    if let Some((p, _)) = gone.iter().find(|(_, id)| **id == now) {
        return Ok(Some((*p).clone()));
    }
    let mine = data(repo, now)?;
    let mut best: Option<(f32, String)> = None;
    for (p, id) in gone.into_iter().filter(|(p, _)| ext(p) == ext(path)).take(50) {
        let r = alike(&data(repo, *id)?, &mine);
        if r >= 0.5 && best.as_ref().is_none_or(|b| r > b.0) {
            best = Some((r, p.clone()));
        }
    }
    Ok(best.map(|b| b.1))
}

/// The commits that changed a file, newest first, from HEAD or from where the
/// last page stopped (`after`), following renames along the first parents.
pub fn history(repo: &Repo, rel: &str, after: Option<&str>, limit: usize) -> Result<History> {
    let r = &repo.repo;
    let (start, mut path) = match after.and_then(|a| a.split_once(':')) {
        Some((id, p)) => (ObjectId::from_hex(id.as_bytes()).map_err(err)?, p.to_string()),
        None => match r.head_id() {
            Ok(id) => (id.detach(), rel.to_string()),
            Err(_) => return Ok(History { commits: Vec::new(), next: None }),
        },
    };
    let until = Instant::now() + HISTORY_BUDGET;
    let mut out = Vec::new();
    let walk = r.rev_walk([start]).first_parent_only().all().map_err(err)?;
    // The parent's entry, worked out for one commit, is the next commit's own.
    // (Once the walk goes on under an older name after a rename, it is worked out again.)
    let mut known: Option<(ObjectId, String, Option<ObjectId>)> = None;
    for info in walk {
        let id = info.map_err(err)?.id;
        if out.len() >= limit || Instant::now() > until {
            return Ok(History { commits: out, next: Some(format!("{id}:{path}")) });
        }
        let c = r.find_commit(id).map_err(err)?;
        let here = match known.take() {
            Some((k, p, e)) if k == id && p == path => e,
            _ => entry(r, id, &path)?,
        };
        let Some(here) = here else { break };
        let parent = c.parent_ids().next().map(|p| p.detach());
        let there = match parent {
            Some(p) => entry(r, p, &path)?,
            None => None,
        };
        if let Some(p) = parent {
            known = Some((p, path.clone(), there));
        }
        if there == Some(here) {
            continue;
        }
        out.push(commit_info(&c, &path)?);
        if there.is_none() {
            // Added here, or renamed from another path.
            match parent.map(|p| renamed_from(r, id, p, &path, here)).transpose()?.flatten() {
                Some(old) => path = old,
                None => break,
            }
        }
    }
    Ok(History { commits: out, next: None })
}

/// A repository's latest commits, newest first, along first parents from HEAD (the Timeline).
pub fn recent_commits(repo: &Repo, limit: usize) -> Result<Vec<Commit>> {
    let r = &repo.repo;
    let Ok(head) = r.head_id() else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for info in r.rev_walk([head.detach()]).first_parent_only().all().map_err(err)? {
        if out.len() >= limit {
            break;
        }
        let c = r.find_commit(info.map_err(err)?.id).map_err(err)?;
        out.push(commit_info(&c, "")?);
    }
    Ok(out)
}

/// A file's history as Compare offers it.
#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct FileHistory {
    /// The file is in a repository of the project (tracked or not).
    pub in_repo: bool,
    /// The file on disk differs from its last commit.
    pub uncommitted: bool,
    pub commits: Vec<Commit>,
    pub next: Option<String>,
}

/// A page of a file's history, and (on the first page) whether it changed since its last commit.
pub fn file_history(repos: &Repos, path: &Path, after: Option<&str>, folders: &[String]) -> FileHistory {
    let Some(repo) = repos.for_path(path, folders) else { return FileHistory::default() };
    let Some(rel) = repo.rel(path) else { return FileHistory::default() };
    let h = history(&repo, &rel, after, 50).unwrap_or(History { commits: Vec::new(), next: None });
    let uncommitted = after.is_none()
        && !h.commits.is_empty()
        && !cloud_only(path)
        && std::fs::read(path).ok().zip(blob(&repo, &rel, "HEAD").ok()).is_some_and(|(now, then)| !same_text(&now, &then));
    FileHistory { in_repo: true, uncommitted, commits: h.commits, next: h.next }
}

/// A repository of the project, with its tags and recent commits.
#[derive(Debug, Clone, Serialize)]
pub struct RepoRefs {
    /// Its work tree.
    pub work: String,
    pub name: String,
    pub refs: Refs,
}

pub fn project_refs(repos: &Repos, folders: &[String], files: &[String]) -> Vec<RepoRefs> {
    repos
        .of_project(folders, files)
        .into_iter()
        .filter_map(|r| {
            let refs = refs(&r).ok()?;
            let name = r.work.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| r.work.to_string_lossy().into_owned());
            Some(RepoRefs { work: r.work.to_string_lossy().into_owned(), name, refs })
        })
        .collect()
}

/// The commit a revision names (`HEAD`, a hash, a tag).
pub fn resolve(repo: &Repo, rev: &str) -> Result<ObjectId> {
    let id = repo.repo.rev_parse_single(rev).map_err(err)?;
    Ok(id.object().map_err(err)?.peel_to_commit().map_err(err)?.id)
}

/// A file's bytes in a commit, by its path then.
pub fn blob(repo: &Repo, rel: &str, rev: &str) -> Result<Vec<u8>> {
    let c = resolve(repo, rev)?;
    let id = entry(&repo.repo, c, rel)?.ok_or_else(|| Error::Other(format!("{rel} is not in {rev}")))?;
    data(&repo.repo, id)
}

pub fn commit(repo: &Repo, rev: &str, path: &str) -> Result<Commit> {
    let id = resolve(repo, rev)?;
    commit_info(&repo.repo.find_commit(id).map_err(err)?, path)
}

// --- Status -----------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Modified,
    Added,
    Untracked,
}

/// A tracked file's content now, as Git would name it: None when it is gone,
/// or unknown (only in the cloud: taken as unchanged by the caller).
enum Now {
    Same,
    Changed(Vec<u8>),
    Gone,
}

fn mtime(m: &std::fs::Metadata) -> (u32, u32) {
    m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| (d.as_secs() as u32, d.subsec_nanos())).unwrap_or((0, 0))
}

/// A tracked file on disk against the version the index records: by its size
/// and time first, and only when those differ (and it is on the device) by its bytes.
fn worktree(repo: &gix::Repository, e: &gix::index::Entry, full: &Path) -> Now {
    let Ok(m) = std::fs::metadata(full) else { return Now::Gone };
    if cloud_only(full) {
        return Now::Same;
    }
    let (s, n) = mtime(&m);
    if m.len() == e.stat.size as u64 && s == e.stat.mtime.secs && (n == e.stat.mtime.nsecs || e.stat.mtime.nsecs == 0) {
        return Now::Same;
    }
    if m.len() > MOST_BYTES {
        return Now::Changed(Vec::new());
    }
    let Ok(bytes) = std::fs::read(full) else { return Now::Same };
    match repo.find_blob(e.id) {
        Ok(b) if same_text(&b.data, &bytes) => Now::Same,
        _ => Now::Changed(bytes),
    }
}

/// What changed since the last commit in the files of the project's
/// folders: `files` are the files the project's index lists (the untracked
/// ones among them are those Git neither tracks nor ignores). By lower-cased full path.
pub fn status(repos: &Repos, folders: &[String], files: &[String]) -> Arc<HashMap<String, Status>> {
    let stamp = format!("{folders:?}{}", files.len());
    if let Some((at, s, m)) = repos.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
        if at.elapsed() < STATUS_FRESH && *s == stamp {
            return m.clone();
        }
    }
    let mut out = HashMap::new();
    let scope: Vec<String> = folders.iter().map(|f| key(Path::new(f))).collect();
    for repo in repos.of_project(folders, files) {
        let _ = repo_status(repos, &repo, folders, &scope, files, &mut out);
    }
    let m = Arc::new(out);
    *repos.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((Instant::now(), stamp, m.clone()));
    m
}

fn repo_status(repos: &Repos, repo: &Repo, folders: &[String], scope: &[String], files: &[String], out: &mut HashMap<String, Status>) -> Result<()> {
    let r = &repo.repo;
    let index = r.index_or_empty().map_err(err)?;
    let head = match r.head_id() {
        Ok(id) => blobs(r, tree_of(r, id.detach())?)?,
        Err(_) => HashMap::new(),
    };
    let wk = key(&repo.work);
    let mut tracked = HashSet::new();
    for e in index.entries() {
        if e.stage_raw() != 0 || !(e.mode == gix::index::entry::Mode::FILE || e.mode == gix::index::entry::Mode::FILE_EXECUTABLE) {
            continue;
        }
        let rel = e.path(&index).to_str_lossy().to_string();
        let full = repo.full(&rel);
        let fk = key(&full);
        tracked.insert(fk.clone());
        if !scope.iter().any(|f| under(&fk, f)) {
            continue;
        }
        let staged = match head.get(&rel) {
            None => Some(Status::Added),
            Some(id) if *id != e.id => Some(Status::Modified),
            _ => None,
        };
        let changed = matches!(worktree(r, e, &full), Now::Changed(_));
        if let Some(s) = staged.or(changed.then_some(Status::Modified)) {
            if full.exists() {
                out.insert(fk, s);
            }
        }
    }
    let mut excludes = r.excludes(&index, None, gix::worktree::stack::state::ignore::Source::WorktreeThenIdMappingIfNotSkipped).map_err(err)?;
    for f in files {
        let fk = key(Path::new(f));
        if tracked.contains(&fk) || !under(&fk, &wk) || !scope.iter().any(|s| under(&fk, s)) {
            continue;
        }
        let Some(rel) = repo.rel(Path::new(f)) else { continue };
        // A file of a repository inside this one is that repository's to tell.
        if !repos.owns(repo, Path::new(f), folders) {
            continue;
        }
        let ignored = excludes.at_path(&rel, Some(gix::index::entry::Mode::FILE)).map(|p| p.is_excluded()).unwrap_or(false);
        if !ignored {
            out.insert(fk, Status::Untracked);
        }
    }
    Ok(())
}

// --- Changed lines ------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LineKind {
    Added,
    Changed,
    Deleted,
}

/// Lines `[from, to)` added or changed (1-based); a deletion falls before line `from` (`to == from`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LineChange {
    pub kind: LineKind,
    pub from: usize,
    pub to: usize,
}

fn lines(bytes: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(bytes).replace("\r\n", "\n");
    let mut v: Vec<String> = text.split('\n').map(str::to_string).collect();
    if text.ends_with('\n') {
        v.pop();
    }
    v
}

/// The lines of a file changed since the last commit, as the viewer shows it.
pub fn line_changes(repo: &Repo, path: &Path) -> Vec<LineChange> {
    let Some(rel) = repo.rel(path) else { return Vec::new() };
    if cloud_only(path) || std::fs::metadata(path).map(|m| m.len() > MOST_BYTES).unwrap_or(true) {
        return Vec::new();
    }
    let Ok(old) = blob(repo, &rel, "HEAD") else { return Vec::new() };
    let Ok(new) = std::fs::read(path) else { return Vec::new() };
    if same_text(&old, &new) {
        return Vec::new();
    }
    // A notebook is shown as its code, so its lines are those of its code.
    let (old, new) = if rel.to_lowercase().ends_with(".ipynb") {
        let code = |b: &[u8]| crate::links::notebook_code(&String::from_utf8_lossy(b)).into_bytes();
        (code(&old), code(&new))
    } else {
        (old, new)
    };
    let (a, b) = (lines(&old), lines(&new));
    let ops = similar::capture_diff_slices_deadline(similar::Algorithm::Myers, &a, &b, Some(Instant::now() + Duration::from_secs(1)));
    let mut out = Vec::new();
    for op in ops {
        match op {
            similar::DiffOp::Equal { .. } => {}
            similar::DiffOp::Insert { new_index, new_len, .. } => out.push(LineChange { kind: LineKind::Added, from: new_index + 1, to: new_index + 1 + new_len }),
            // Lines deleted at the end are marked on the last line.
            similar::DiffOp::Delete { new_index, .. } => {
                let at = (new_index + 1).min(b.len().max(1));
                out.push(LineChange { kind: LineKind::Deleted, from: at, to: at })
            }
            similar::DiffOp::Replace { new_index, new_len, .. } => out.push(LineChange { kind: LineKind::Changed, from: new_index + 1, to: new_index + 1 + new_len }),
        }
    }
    out
}

// --- Refs and changes since ----------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct RefInfo {
    pub name: String,
    pub commit: Commit,
}

#[derive(Debug, Clone, Serialize)]
pub struct Refs {
    pub tags: Vec<RefInfo>,
    pub recent: Vec<Commit>,
}

/// Every tag, newest first, and the last 50 commits of HEAD.
pub fn refs(repo: &Repo) -> Result<Refs> {
    let r = &repo.repo;
    let mut tags = Vec::new();
    if let Ok(platform) = r.references() {
        if let Ok(iter) = platform.tags() {
            for mut t in iter.flatten() {
                let name = t.name().shorten().to_string();
                if let Ok(id) = t.peel_to_id() {
                    if let Ok(c) = id.object().and_then(|o| o.peel_to_commit()) {
                        if let Ok(info) = commit_info(&c, "") {
                            tags.push(RefInfo { name, commit: info });
                        }
                    }
                }
            }
        }
    }
    tags.sort_by_key(|t| std::cmp::Reverse(t.commit.time));
    let mut recent = Vec::new();
    if let Ok(head) = r.head_id() {
        for info in r.rev_walk([head.detach()]).first_parent_only().all().map_err(err)?.take(50) {
            let c = r.find_commit(info.map_err(err)?.id).map_err(err)?;
            recent.push(commit_info(&c, "")?);
        }
    }
    Ok(Refs { tags, recent })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ChangeKind {
    Added,
    Modified,
    Deleted,
    Renamed,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Change {
    /// The full path now (for a deleted file, where it was).
    pub path: String,
    pub kind: ChangeKind,
    /// For a rename, the full path it had in the commit.
    pub from: Option<String>,
}

/// The files of the project's folders that differ between a commit and now:
/// added (untracked ones too, not ignored ones), modified, deleted, renamed.
pub fn changes_since(repos: &Repos, repo: &Repo, rev: &str, folders: &[String], files: &[String]) -> Result<Vec<Change>> {
    let r = &repo.repo;
    let scope: Vec<String> = folders.iter().map(|f| key(Path::new(f))).collect();
    let in_scope = |rel: &str| scope.iter().any(|f| under(&key(&repo.full(rel)), f));
    let old: HashMap<String, ObjectId> = blobs(r, tree_of(r, resolve(repo, rev)?)?)?.into_iter().filter(|(p, _)| in_scope(p)).collect();
    let index = r.index_or_empty().map_err(err)?;
    // Each tracked file now: its id when it is as the index records, else its bytes.
    let mut now: HashMap<String, Option<Vec<u8>>> = HashMap::new();
    let mut untracked: HashSet<String> = HashSet::new();
    let mut ids: HashMap<String, ObjectId> = HashMap::new();
    for e in index.entries() {
        if e.stage_raw() != 0 || !(e.mode == gix::index::entry::Mode::FILE || e.mode == gix::index::entry::Mode::FILE_EXECUTABLE) {
            continue;
        }
        let rel = e.path(&index).to_str_lossy().to_string();
        if !in_scope(&rel) {
            continue;
        }
        match worktree(r, e, &repo.full(&rel)) {
            Now::Gone => continue,
            Now::Same => {
                ids.insert(rel.clone(), e.id);
                now.insert(rel, None);
            }
            Now::Changed(b) => {
                now.insert(rel, Some(b));
            }
        }
    }
    let mut excludes = r.excludes(&index, None, gix::worktree::stack::state::ignore::Source::WorktreeThenIdMappingIfNotSkipped).map_err(err)?;
    for f in files {
        let Some(rel) = repo.rel(Path::new(f)) else { continue };
        if now.contains_key(&rel) || index.entry_by_path(rel.as_bytes().as_bstr()).is_some() || !in_scope(&rel) {
            continue;
        }
        if excludes.at_path(&rel, Some(gix::index::entry::Mode::FILE)).map(|p| p.is_excluded()).unwrap_or(false) || !repos.owns(repo, Path::new(f), folders) {
            continue;
        }
        // Not read now: an untracked file is added whatever it holds; its bytes are read only to pair a rename.
        untracked.insert(rel.clone());
        now.insert(rel, None);
    }
    let differs = |rel: &str, id: &ObjectId| -> bool {
        match (ids.get(rel), now.get(rel)) {
            (Some(n), _) if n == id => false,
            (_, Some(Some(bytes))) => r.find_blob(*id).map(|b| !same_text(&b.data, bytes)).unwrap_or(true),
            _ => r.find_blob(*id).ok().zip(ids.get(rel).and_then(|n| r.find_blob(*n).ok())).map(|(a, b)| !same_text(&a.data, &b.data)).unwrap_or(true),
        }
    };
    let mut added: Vec<String> = now.keys().filter(|p| !old.contains_key(*p)).cloned().collect();
    let mut deleted: Vec<String> = old.keys().filter(|p| !now.contains_key(*p)).cloned().collect();
    let mut out = Vec::new();
    for (p, id) in &old {
        if now.contains_key(p) && differs(p, id) {
            out.push(Change { path: repo.full(p).to_string_lossy().into_owned(), kind: ChangeKind::Modified, from: None });
        }
    }
    // Renames: a deleted file's content added under another name, the same or mostly the same.
    if added.len() * deleted.len() <= 10_000 {
        let bytes_now = |p: &str| -> Option<Vec<u8>> {
            if untracked.contains(p) {
                // Read only when it could be a rename: a file of the device, not too large.
                let full = repo.full(p);
                let small = std::fs::metadata(&full).is_ok_and(|m| m.len() <= RENAME_BYTES);
                return (small && !cloud_only(&full)).then(|| std::fs::read(&full).ok()).flatten();
            }
            match now.get(p)? {
                Some(b) => Some(b.clone()),
                None => r.find_blob(*ids.get(p)?).ok().map(|b| b.data.clone()),
            }
        };
        let mut i = 0;
        while i < deleted.len() {
            let d = deleted[i].clone();
            let was = r.find_blob(old[&d]).map(|b| b.data.clone()).unwrap_or_default();
            let best = added
                .iter()
                .filter(|a| ext(a) == ext(&d))
                .filter_map(|a| bytes_now(a).map(|b| (a.clone(), if same_text(&b, &was) { 1.0 } else { alike(&was, &b) })))
                .filter(|(_, r)| *r >= 0.5)
                .max_by(|x, y| x.1.total_cmp(&y.1));
            if let Some((a, _)) = best {
                out.push(Change { path: repo.full(&a).to_string_lossy().into_owned(), kind: ChangeKind::Renamed, from: Some(repo.full(&d).to_string_lossy().into_owned()) });
                added.retain(|x| *x != a);
                deleted.remove(i);
            } else {
                i += 1;
            }
        }
    }
    out.extend(added.into_iter().map(|p| Change { path: repo.full(&p).to_string_lossy().into_owned(), kind: ChangeKind::Added, from: None }));
    out.extend(deleted.into_iter().map(|p| Change { path: repo.full(&p).to_string_lossy().into_owned(), kind: ChangeKind::Deleted, from: None }));
    out.sort_by_key(|c| c.path.to_lowercase());
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::process::Command;

    thread_local! {
        static CLOUD: std::cell::RefCell<HashSet<String>> = Default::default();
    }

    pub(crate) fn forced_cloud(p: &Path) -> bool {
        CLOUD.with(|c| c.borrow().contains(&key(p)))
    }

    /// A repository made with the `git` program, or None (with why) where there is none.
    pub(crate) struct Fixture {
        pub dir: PathBuf,
    }

    impl Fixture {
        pub(crate) fn new(name: &str) -> Option<Fixture> {
            if Command::new("git").arg("--version").output().is_err() {
                eprintln!("skipped: no git program to make test repositories with");
                return None;
            }
            let dir = std::env::temp_dir().join(format!("frds-git-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let f = Fixture { dir: std::fs::canonicalize(&dir).map(crate::files::strip_verbatim).unwrap_or(dir) };
            f.git(&["init", "-q", "-b", "main"]);
            f.git(&["config", "user.name", "Test"]);
            f.git(&["config", "user.email", "test@example.com"]);
            f.git(&["config", "core.autocrlf", "false"]);
            // A commit can start git's upkeep in the background, which adds
            // and removes files under .git while a test looks at them.
            f.git(&["config", "maintenance.auto", "false"]);
            f.git(&["config", "gc.auto", "0"]);
            Some(f)
        }

        pub(crate) fn git(&self, args: &[&str]) {
            let out = Command::new("git").args(args).current_dir(&self.dir).env("GIT_COMMITTER_DATE", "2026-01-01T00:00:00").output().unwrap();
            assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        }

        pub(crate) fn write(&self, rel: &str, text: &[u8]) {
            let p = self.dir.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        }

        pub(crate) fn commit(&self, msg: &str) {
            self.git(&["add", "-A"]);
            self.git(&["commit", "-q", "-m", msg]);
        }

        pub(crate) fn path(&self, rel: &str) -> PathBuf {
            self.dir.join(rel)
        }

        pub(crate) fn folders(&self) -> Vec<String> {
            vec![self.dir.to_string_lossy().into_owned()]
        }

        /// Every file under `.git`: its bytes' hash and modified time.
        pub(crate) fn snapshot(&self) -> BTreeMap<String, (u64, std::time::SystemTime)> {
            fn walk(d: &Path, out: &mut BTreeMap<String, (u64, std::time::SystemTime)>) {
                for e in std::fs::read_dir(d).unwrap().flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        walk(&p, out);
                    } else {
                        use std::hash::{Hash, Hasher};
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        std::fs::read(&p).unwrap().hash(&mut h);
                        out.insert(p.to_string_lossy().into_owned(), (h.finish(), e.metadata().unwrap().modified().unwrap()));
                    }
                }
            }
            let mut out = BTreeMap::new();
            walk(&self.dir.join(".git"), &mut out);
            out
        }

        pub(crate) fn files(&self) -> Vec<String> {
            fn walk(d: &Path, out: &mut Vec<String>) {
                for e in std::fs::read_dir(d).unwrap().flatten() {
                    let p = e.path();
                    if p.file_name().is_some_and(|n| n == ".git") {
                        continue;
                    }
                    if p.is_dir() {
                        walk(&p, out);
                    } else {
                        out.push(p.to_string_lossy().into_owned());
                    }
                }
            }
            let mut out = Vec::new();
            walk(&self.dir, &mut out);
            out
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn summaries(h: &History) -> Vec<(String, String)> {
        h.commits.iter().map(|c| (c.summary.clone(), c.path.clone())).collect()
    }

    #[test]
    fn history_lists_changing_commits_newest_first_and_follows_a_rename() {
        let Some(f) = Fixture::new("history") else { return };
        f.write("code/a.do", b"one\n");
        f.write("other.txt", b"x\n");
        f.commit("c1 add a");
        f.write("other.txt", b"y\n");
        f.commit("c2 other only");
        f.write("code/a.do", b"one\ntwo\n");
        f.commit("c3 change a");
        f.git(&["mv", "code/a.do", "code/clean.do"]);
        f.commit("c4 rename");
        f.write("code/clean.do", b"one\ntwo\nthree\n");
        f.commit("c5 change clean");
        let before = f.snapshot();
        let repos = Repos::default();
        let repo = repos.for_path(&f.path("code/clean.do"), &f.folders()).unwrap();
        let h = history(&repo, "code/clean.do", None, 50).unwrap();
        assert_eq!(
            summaries(&h),
            [
                ("c5 change clean".into(), "code/clean.do".into()),
                ("c4 rename".into(), "code/clean.do".into()),
                ("c3 change a".into(), "code/a.do".into()),
                ("c1 add a".into(), "code/a.do".into()),
            ]
        );
        assert!(h.next.is_none());
        // Pages go on where they stopped.
        let first = history(&repo, "code/clean.do", None, 2).unwrap();
        assert_eq!(first.commits.len(), 2);
        let rest = history(&repo, "code/clean.do", first.next.as_deref(), 50).unwrap();
        assert_eq!(summaries(&rest)[0].0, "c3 change a");
        // Each version's bytes, by its path then.
        assert_eq!(blob(&repo, "code/a.do", &h.commits[2].id).unwrap(), b"one\ntwo\n");
        assert_eq!(blob(&repo, "code/clean.do", "HEAD").unwrap(), b"one\ntwo\nthree\n");
        // An untracked file has no history.
        f.write("code/new.do", b"x\n");
        assert!(history(&repo, "code/new.do", None, 50).unwrap().commits.is_empty());
        // The repository's latest commits, whatever they changed (the Timeline).
        let recent: Vec<String> = recent_commits(&repo, 3).unwrap().into_iter().map(|c| c.summary).collect();
        assert_eq!(recent, ["c5 change clean", "c4 rename", "c3 change a"]);
        assert_eq!(before, f.snapshot(), "nothing under .git changed");
    }

    #[test]
    fn repo_above_project_only_if_tracking_it() {
        let Some(f) = Fixture::new("above") else { return };
        f.write("tracked/a.do", b"x\n");
        f.commit("c1");
        f.write("untracked/b.do", b"y\n");
        let repos = Repos::default();
        let project = |d: &str| vec![f.path(d).to_string_lossy().into_owned()];
        assert!(repos.for_path(&f.path("tracked/a.do"), &project("tracked")).is_some());
        assert!(repos.for_path(&f.path("untracked/b.do"), &project("untracked")).is_none());
    }

    #[test]
    fn status_and_line_marks() {
        let Some(f) = Fixture::new("status") else { return };
        f.write(".gitignore", b"*.log\n");
        f.write("a.do", b"one\ntwo\nthree\nfour\n");
        f.write("b.do", b"same\n");
        f.write("crlf.do", b"x\ny\n");
        f.commit("c1");
        let before = f.snapshot();
        // Changed, added, deleted lines; CRLF on disk is no change.
        f.write("a.do", b"one\nTWO\nthree\nfive\nsix\n");
        f.write("crlf.do", b"x\r\ny\r\n");
        f.write("new.do", b"new\n");
        f.write("run.log", b"ignored\n");
        let repos = Repos::default();
        let s = status(&repos, &f.folders(), &f.files());
        let get = |rel: &str| s.get(&key(&f.path(rel))).copied();
        assert_eq!(get("a.do"), Some(Status::Modified));
        assert_eq!(get("b.do"), None);
        assert_eq!(get("crlf.do"), None);
        assert_eq!(get("new.do"), Some(Status::Untracked));
        assert_eq!(get("run.log"), None);
        let repo = repos.for_path(&f.path("a.do"), &f.folders()).unwrap();
        let marks = line_changes(&repo, &f.path("a.do"));
        assert_eq!(
            marks,
            [LineChange { kind: LineKind::Changed, from: 2, to: 3 }, LineChange { kind: LineKind::Changed, from: 4, to: 6 }]
        );
        assert!(line_changes(&repo, &f.path("crlf.do")).is_empty());
        f.write("b.do", b"same\nmore\n");
        f.write("a.do", b"one\nthree\nfour\n");
        assert_eq!(line_changes(&repo, &f.path("b.do")), [LineChange { kind: LineKind::Added, from: 2, to: 3 }]);
        assert_eq!(line_changes(&repo, &f.path("a.do")), [LineChange { kind: LineKind::Deleted, from: 2, to: 2 }]);
        // Staged new file: added.
        f.write("staged.do", b"s\n");
        f.git(&["add", "staged.do"]);
        repos.forget();
        let s = status(&repos, &f.folders(), &f.files());
        assert_eq!(s.get(&key(&f.path("staged.do"))).copied(), Some(Status::Added));
        // A changed file only in the cloud is not read: no badge, no marks.
        CLOUD.with(|c| c.borrow_mut().insert(key(&f.path("b.do"))));
        repos.forget();
        let s = status(&repos, &f.folders(), &f.files());
        assert_eq!(s.get(&key(&f.path("b.do"))).copied(), None);
        assert!(line_changes(&repo, &f.path("b.do")).is_empty());
        CLOUD.with(|c| c.borrow_mut().clear());
        // `git add` above changed the index; compare .git now with after it.
        let _ = before;
        let after = f.snapshot();
        let _ = status(&repos, &f.folders(), &f.files());
        let _ = line_changes(&repo, &f.path("a.do"));
        assert_eq!(after, f.snapshot(), "nothing under .git changed");
    }

    #[test]
    fn changes_since_a_tag() {
        let Some(f) = Fixture::new("since") else { return };
        f.write("keep.do", b"same\n");
        f.write("mod.do", b"before\n");
        f.write("gone.do", b"bye\n");
        f.write("old_name.do", b"a long enough script\nwith several lines\nthat moves\n");
        f.commit("c1");
        f.git(&["tag", "submitted"]);
        f.write("mod.do", b"after\n");
        std::fs::remove_file(f.path("gone.do")).unwrap();
        std::fs::rename(f.path("old_name.do"), f.path("new_name.do")).unwrap();
        f.write("fresh.do", b"new\n");
        let before = f.snapshot();
        let repos = Repos::default();
        let repo = repos.for_path(&f.path("keep.do"), &f.folders()).unwrap();
        let got: Vec<(String, ChangeKind, Option<String>)> = changes_since(&repos, &repo, "submitted", &f.folders(), &f.files())
            .unwrap()
            .into_iter()
            .map(|c| (Path::new(&c.path).file_name().unwrap().to_string_lossy().into_owned(), c.kind, c.from.map(|p| Path::new(&p).file_name().unwrap().to_string_lossy().into_owned())))
            .collect();
        assert_eq!(
            got,
            [
                ("fresh.do".into(), ChangeKind::Added, None),
                ("gone.do".into(), ChangeKind::Deleted, None),
                ("mod.do".into(), ChangeKind::Modified, None),
                ("new_name.do".into(), ChangeKind::Renamed, Some("old_name.do".into())),
            ]
        );
        let r = refs(&repo).unwrap();
        assert_eq!(r.tags.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["submitted"]);
        assert_eq!(r.recent.len(), 1);
        assert_eq!(before, f.snapshot(), "nothing under .git changed");
    }

    #[test]
    fn repositories_inside_the_project() {
        let Some(outer) = Fixture::new("outer") else { return };
        outer.write("code/a.do", b"x
");
        outer.commit("outer c1");
        outer.git(&["tag", "t1"]);
        // A paper's own repository inside the project (an Overleaf clone), not a submodule.
        let paper = outer.path("paper");
        std::fs::create_dir_all(&paper).unwrap();
        let g = |args: &[&str]| {
            let out = Command::new("git").args(args).current_dir(&paper).output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        };
        g(&["init", "-q", "-b", "main"]);
        g(&["config", "user.name", "T"]);
        g(&["config", "user.email", "t@e"]);
        outer.write("paper/main.tex", b"Intro.
");
        g(&["add", "-A"]);
        g(&["commit", "-q", "-m", "paper c1"]);
        outer.write("paper/main.tex", b"Intro, revised.
");
        // A large untracked data file, which "changes since" must not read.
        std::fs::write(outer.path("code/big.dta"), vec![0u8; (RENAME_BYTES + 1) as usize]).unwrap();
        let repos = Repos::default();
        let s = status(&repos, &outer.folders(), &outer.files());
        assert_eq!(s.get(&key(&outer.path("paper/main.tex"))).copied(), Some(Status::Modified), "the paper's own repository tells");
        assert_eq!(s.get(&key(&outer.path("code/big.dta"))).copied(), Some(Status::Untracked));
        let repo = repos.for_path(&outer.path("code/a.do"), &outer.folders()).unwrap();
        let changes = changes_since(&repos, &repo, "t1", &outer.folders(), &outer.files()).unwrap();
        let names: Vec<String> = changes.iter().map(|c| Path::new(&c.path).file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["big.dta"], "the paper's files are its own repository's");
        // A project that is not a repository, holding one.
        let repos = Repos::default();
        let only_paper = vec![outer.path("paper").parent().unwrap().to_string_lossy().into_owned()];
        assert_eq!(repos.of_project(&only_paper, &outer.files()).len(), 2);
        assert_eq!(project_refs(&repos, &only_paper, &outer.files()).len(), 2);
    }

    #[test]
    fn notebooks_and_trailing_deletions() {
        let Some(f) = Fixture::new("nb") else { return };
        let nb = |code: &str| format!(r#"{{"cells":[{{"cell_type":"code","source":["{code}"]}}],"metadata":{{}},"nbformat":4,"nbformat_minor":5}}"#).into_bytes();
        f.write("a.ipynb", &nb("x = 1"));
        f.write("b.do", b"one
two
three
");
        f.commit("c1");
        f.write("a.ipynb", &nb("x = 2"));
        f.write("b.do", b"one
");
        let repos = Repos::default();
        let repo = repos.for_path(&f.path("a.ipynb"), &f.folders()).unwrap();
        let marks = line_changes(&repo, &f.path("a.ipynb"));
        let code = crate::links::notebook_code(&String::from_utf8_lossy(&nb("x = 2")));
        let line = code.lines().position(|l| l.contains("x = 2")).unwrap() + 1;
        assert_eq!(marks, [LineChange { kind: LineKind::Changed, from: line, to: line + 1 }], "marked on the code's line");
        assert_eq!(line_changes(&repo, &f.path("b.do")), [LineChange { kind: LineKind::Deleted, from: 1, to: 1 }], "deleted at the end: on the last line");
    }

    #[test]
    fn rel_part_by_part() {
        let Some(f) = Fixture::new("rel") else { return };
        let r = Repo { work: PathBuf::from("C:/Proj/İstanbul"), repo: gix::open(&f.dir).unwrap() };
        assert_eq!(r.rel(Path::new(r"c:\proj\i̇stanbul\Code\a.do")).as_deref(), Some("Code/a.do"));
        assert_eq!(r.rel(Path::new("C:/Proj/İstanbul/Code/a.do")).as_deref(), Some("Code/a.do"));
        assert_eq!(r.rel(Path::new("C:/Other/a.do")), None);
    }

    /// A real repository, read only (`FRDS_GIT_REAL=<work tree>`): timings, and nothing under `.git` changed in size or time.
    #[test]
    #[ignore]
    fn real_repository_read_only() {
        let Ok(root) = std::env::var("FRDS_GIT_REAL") else { return };
        let root = PathBuf::from(root);
        let stamp = || {
            let mut out = BTreeMap::new();
            fn walk(d: &Path, out: &mut BTreeMap<String, (u64, std::time::SystemTime)>) {
                for e in std::fs::read_dir(d).unwrap().flatten() {
                    let m = e.metadata().unwrap();
                    if m.is_dir() {
                        walk(&e.path(), out);
                    } else {
                        out.insert(e.path().to_string_lossy().into_owned(), (m.len(), m.modified().unwrap()));
                    }
                }
            }
            walk(&root.join(".git"), &mut out);
            out
        };
        let before = stamp();
        let mut files = Vec::new();
        fn list(d: &Path, out: &mut Vec<String>) {
            for e in std::fs::read_dir(d).unwrap().flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if [".git", "target", "node_modules"].contains(&n.as_str()) {
                    continue;
                }
                if e.path().is_dir() {
                    list(&e.path(), out);
                } else {
                    out.push(e.path().to_string_lossy().into_owned());
                }
            }
        }
        list(&root, &mut files);
        let folders = vec![root.to_string_lossy().into_owned()];
        let repos = Repos::default();
        let t = Instant::now();
        let s = status(&repos, &folders, &files);
        println!("status of {} files: {} changed, {:.3} s", files.len(), s.len(), t.elapsed().as_secs_f64());
        let repo = repos.for_path(&root, &folders).unwrap();
        for rel in ["README.md", "src-tauri/src/lib.rs", "src/App.tsx"] {
            let t = Instant::now();
            let h = history(&repo, rel, None, 50).unwrap();
            println!("history of {rel}: {} commits, more: {}, {:.3} s", h.commits.len(), h.next.is_some(), t.elapsed().as_secs_f64());
        }
        let t = Instant::now();
        let r = refs(&repo).unwrap();
        println!("refs: {} tags, {} recent, {:.3} s", r.tags.len(), r.recent.len(), t.elapsed().as_secs_f64());
        let since = r.tags.first().map(|t| t.commit.id.clone()).unwrap_or_else(|| r.recent.last().unwrap().id.clone());
        let t = Instant::now();
        let c = changes_since(&repos, &repo, &since, &folders, &files).unwrap();
        println!("changes since {}: {} files, {:.3} s", &since[..7], c.len(), t.elapsed().as_secs_f64());
        let t = Instant::now();
        let m = line_changes(&repo, &root.join("README.md"));
        println!("line changes of README.md: {} marks, {:.3} s", m.len(), t.elapsed().as_secs_f64());
        assert_eq!(before, stamp(), "nothing under .git changed");
    }

    /// A long history: the first page of a file's history in under a second (release).
    #[test]
    #[ignore]
    fn history_of_a_long_repository_is_quick() {
        let Some(f) = Fixture::new("long") else { return };
        f.write("a.do", b"0\n");
        f.commit("c0");
        // 5,000 commits made fast with fast-import.
        let mut stream = String::new();
        for i in 1..=5000 {
            let content = format!("{i}\n");
            let file = if i % 10 == 0 { "a.do" } else { "b.do" };
            stream.push_str(&format!(
                "commit refs/heads/main\ncommitter T <t@e> {} +0000\ndata 2\nc\n{}M 100644 inline {file}\ndata {}\n{content}\n",
                1_700_000_000 + i,
                // The first goes on from the branch as it is; the others follow on in the stream.
                if i == 1 { "from refs/heads/main^0\n" } else { "" },
                content.len()
            ));
        }
        let mut child = Command::new("git").args(["fast-import", "--quiet", "--force"]).current_dir(&f.dir).stdin(std::process::Stdio::piped()).spawn().unwrap();
        use std::io::Write;
        child.stdin.take().unwrap().write_all(stream.as_bytes()).unwrap();
        assert!(child.wait().unwrap().success());
        f.git(&["reset", "-q", "--hard"]);
        let count = |args: &[&str]| String::from_utf8_lossy(&Command::new("git").args(args).current_dir(&f.dir).output().unwrap().stdout).trim().to_string();
        println!("commits {}, touching a.do {}", count(&["rev-list", "--count", "HEAD"]), count(&["rev-list", "--count", "HEAD", "--", "a.do"]));
        let repos = Repos::default();
        let repo = repos.for_path(&f.path("a.do"), &f.folders()).unwrap();
        let t = Instant::now();
        let h = history(&repo, "a.do", None, 50).unwrap();
        println!("first page: {} commits in {:.3} s", h.commits.len(), t.elapsed().as_secs_f64());
        assert_eq!(h.commits.len(), 50);
        assert!(t.elapsed() < Duration::from_secs(1));
    }
}
