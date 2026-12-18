//! A project as it was at a moment (a mark), and what has changed since: the scripts, data and
//! outputs an AI agent (or anyone) changed, added or removed, and the outputs now out of date.
//!
//! A mark keeps each file's size and time, each dataset's rows and columns and a print of it without its values
//! (`prints`: each column's summary, and filters of its rows and keys), the outputs out of date then, and copies of
//! the smaller scripts and text files, so that a change can be shown and not only counted; copies of datasets only
//! when the person asked for them (Settings), to see a change beside its version from before. One mark per project, in frds's own folder (`marks/<project>`), replaced by the next;
//! a new mark is written beside the old one and put in its place only when complete.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::files::Kind;
use crate::engine::Engine;
use crate::own;
use crate::prints::{ColumnShift, Print, RowShift};
use crate::store::{Index, Scope};

/// Copies of scripts and other text files are kept up to this size each.
const TEXT_MOST: u64 = 2 << 20;
/// Copies of datasets are kept up to this size each.
const DATA_MOST: u64 = 256 << 20;
/// And copies take this much at most in all, smallest first.
const ALL_MOST: u64 = 1 << 30;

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
    /// Why no copy was kept of a script or dataset: `large`, `cloud`, `moving`, `room`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_kept: Option<String>,
    /// A dataset's print, without its values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub print: Option<Print>,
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
    /// Columns whose summary changed: missing values, distinct values, least, greatest, mean.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub columns_changed: Vec<ColumnShift>,
    /// Rows added, dropped and changed, about.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_shift: Option<RowShift>,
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
}

/// Every project's mark, in `dir`.
pub struct Marks {
    dir: PathBuf,
    /// Projects being marked now.
    busy: Mutex<HashSet<i64>>,
    /// What a changed dataset's print gave, by its path, size and time and the mark's: read once.
    seen: Mutex<HashMap<(String, u64, i64, i64), Seen>>,
}

type Seen = (Vec<ColumnShift>, Option<RowShift>, u64);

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

/// A dataset's rows and columns: from the index when it read the file as it is now, else from the file
/// (never one only in the cloud).
fn shape(index: &Index, path: &Path, indexed_mtime: Option<i64>, mtime: i64) -> (Option<u64>, Option<Vec<(String, String)>>) {
    let cols = |m: &crate::meta::DataMeta| m.variables.iter().map(|v| (v.name.clone(), v.dtype.clone())).collect::<Vec<_>>();
    if indexed_mtime == Some(mtime) {
        if let Ok(Some((m, None))) = index.dataset(path) {
            if m.rows.is_some() {
                return (m.rows, Some(cols(&m)));
            }
        }
    }
    if crate::cloud::is_online_only(path) {
        return (None, None);
    }
    let conn = crate::engine::offline_connection().ok();
    let (rows, columns) = match conn.as_ref().and_then(|c| crate::meta::read(path, c).ok()) {
        Some(m) => (m.rows, Some(cols(&m))),
        None => (None, None),
    };
    // A text file's header says nothing of its rows: they are counted, in files small enough to keep a copy of.
    let text = matches!(path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref(), Some("csv" | "tsv" | "txt"));
    let small = std::fs::metadata(path).is_ok_and(|m| m.len() <= DATA_MOST);
    let rows = rows.or_else(|| {
        let c = conn.as_ref().filter(|_| text && small)?;
        let sql = format!("SELECT count(*) FROM read_csv('{}', header = true)", path.to_string_lossy().replace('\'', "''"));
        c.query_row(&sql, [], |r| r.get::<_, i64>(0)).ok().map(|n| n as u64)
    });
    (rows, columns)
}

/// The project's files as the index lists them (none in bulk folders), with the time the index read each.
fn listed(index: &Index, scope: &Scope) -> Result<Vec<(String, i64)>> {
    Ok(index.role_files(scope)?.into_iter().filter(|f| !f.bulk && f.kind != "dir").map(|f| (f.path, f.mtime)).collect())
}

impl Marks {
    pub fn new(dir: PathBuf) -> Marks {
        Marks { dir, busy: Mutex::default(), seen: Mutex::default() }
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
        self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains(&project)
    }

    /// Forget a project's mark (the project was removed).
    pub fn forget(&self, project: i64) {
        let f = self.folder(project);
        if f.exists() {
            let _ = own::remove_dir_all(f);
        }
    }

    /// The mark kept, said to be taken now (for `why`): when nothing has changed since it, its copies are still the
    /// project as it is, and need not be made again.
    pub fn touch(&self, project: i64, why: &str) -> Result<()> {
        let (Some(at), Some(mut mark)) = (self.current(project), self.get(project)) else { return Ok(()) };
        mark.taken = now_ms();
        mark.why = why.to_string();
        own::write(at.join("mark.json"), serde_json::to_vec(&mark).map_err(|e| Error::Other(e.to_string()))?)?;
        Ok(())
    }

    /// Take a mark of the project now, replacing the last. Returns None when one is being taken already. `copies`:
    /// keep copies of datasets too (Settings), not only of scripts and text.
    #[allow(clippy::too_many_arguments)]
    pub fn take(&self, project: i64, index: &Index, engine: &Engine, scope: &Scope, folders: &[String], why: &str, copies: bool) -> Result<Option<Mark>> {
        if !self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(project) {
            return Ok(None);
        }
        let done = self.take_now(project, index, engine, scope, folders, why, copies);
        self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&project);
        done.map(Some)
    }

    #[allow(clippy::too_many_arguments)]
    fn take_now(&self, project: i64, index: &Index, engine: &Engine, scope: &Scope, folders: &[String], why: &str, copies: bool) -> Result<Mark> {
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
                files.push(Marked { mtime: mtime_ms(&m), size: m.len(), path, rows: None, columns: None, kept: None, not_kept: None, print: None });
                indexed.push(when);
            }
        }
        // Then each dataset's rows, columns and print, kept only if the file did not change while they were read.
        let prints = at.join("prints");
        for (i, (f, when)) in files.iter_mut().zip(indexed).enumerate() {
            let p = PathBuf::from(&f.path);
            if group(&p) != "data" {
                continue;
            }
            let (rows, columns) = shape(index, &p, Some(when), f.mtime);
            let print = if crate::cloud::is_online_only(&p) { None } else { crate::prints::take(engine, &p, &prints, &i.to_string()).ok() };
            match std::fs::metadata(&p) {
                Ok(m) if m.len() == f.size && mtime_ms(&m) == f.mtime => (f.rows, f.columns, f.print) = (rows.or(print.as_ref().map(|p| p.rows)), columns, print),
                _ => f.not_kept = Some("moving".into()),
            }
        }
        // Copies: scripts, text and datasets small enough, smallest first, until the room is used.
        let mut order: Vec<usize> = (0..files.len()).collect();
        order.sort_by_key(|&i| files[i].size);
        let mut used = 0u64;
        for i in order {
            let f = &mut files[i];
            let p = PathBuf::from(&f.path);
            let most = match crate::files::kind_of_name(&p) {
                Kind::Code | Kind::Text => TEXT_MOST,
                Kind::Data if copies => DATA_MOST,
                _ => continue,
            };
            if f.not_kept.is_some() {
                continue;
            }
            if f.size > most {
                f.not_kept = Some("large".into());
                continue;
            }
            if used + f.size > ALL_MOST {
                f.not_kept = Some("room".into());
                continue;
            }
            if crate::cloud::is_online_only(&p) {
                f.not_kept = Some("cloud".into());
                continue;
            }
            // Under its own name, so a comparison with it reads as the file's two versions.
            let Some(file_name) = p.file_name() else { continue };
            let name = format!("{i}/{}", file_name.to_string_lossy());
            let to = kept_dir.join(i.to_string()).join(file_name);
            if own::create_dir_all(kept_dir.join(i.to_string())).is_err() || own::copy_in_as_it_was(&p, &to).is_err() {
                continue;
            }
            // Changed while it was copied: the copy is not what was there, so it is not kept.
            match std::fs::metadata(&p) {
                Ok(m) if m.len() == f.size && mtime_ms(&m) == f.mtime => {
                    used += f.size;
                    f.kept = Some(name);
                }
                _ => {
                    let _ = own::remove_file(&to);
                    f.not_kept = Some("moving".into());
                }
            }
        }
        let stale = index.graph(scope)?.stale.into_iter().map(|s| s.path).collect();
        let mark = Mark { taken, why: why.to_string(), folders: folders.to_vec(), files, stale, kept_bytes: used };
        own::write(at.join("mark.json"), serde_json::to_vec(&mark).map_err(|e| Error::Other(e.to_string()))?)?;
        // In use only now that it is complete; the name is put in place whole.
        own::write(home.join("current.new"), taken.to_string())?;
        own::rename(home.join("current.new"), home.join("current"))?;
        // The marks before it go; one whose copy is open (in a Compare tab) goes the next time.
        if let Ok(all) = std::fs::read_dir(&home) {
            for e in all.flatten() {
                if e.path().is_dir() && e.path() != at {
                    let _ = own::remove_dir_all(e.path());
                }
            }
        }
        Ok(mark)
    }

    /// What has changed in the project since its mark; None without a mark. Without `engine`, a changed dataset's
    /// print is not read (enough to know whether anything changed).
    pub fn changes(&self, project: i64, index: &Index, engine: Option<&Engine>, scope: &Scope) -> Result<Option<Changes>> {
        let (Some(at), Some(mark)) = (self.current(project), self.get(project)) else { return Ok(None) };
        let mut ch = changes_since(&mark, &at.join("kept"), index, scope)?;
        if let Some(engine) = engine {
            for c in ch.changes.iter_mut().filter(|c| c.what == "changed" && c.group == "data") {
                let Some(print) = mark.files.iter().find(|f| f.path == c.path).and_then(|f| f.print.as_ref()) else { continue };
                let p = Path::new(&c.path);
                let Ok(m) = std::fs::metadata(p) else { continue };
                if crate::cloud::is_online_only(p) {
                    continue;
                }
                let at_key = (c.path.clone(), m.len(), mtime_ms(&m), mark.taken);
                let known = self.seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&at_key).cloned();
                let seen = match known {
                    Some(s) => s,
                    None => {
                        let Ok(s) = crate::prints::since(engine, p, print, &at.join("prints")) else { continue };
                        let mut all = self.seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        all.retain(|k, _| k.0 != c.path);
                        all.insert(at_key, s.clone());
                        s
                    }
                };
                (c.columns_changed, c.row_shift) = (seen.0, seen.1);
                c.rows = match c.rows {
                    Some((was, now)) => Some((was.or(Some(print.rows)), now.or(Some(seen.2)))),
                    None => Some((Some(print.rows), Some(seen.2))),
                };
            }
        }
        Ok(Some(ch))
    }
}

fn lines(before: &Path, now: &Path) -> Option<(usize, usize)> {
    let a = std::fs::read(before).ok()?;
    let b = std::fs::read(now).ok()?;
    let (a, b) = (String::from_utf8_lossy(&a), String::from_utf8_lossy(&b));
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

/// What changed between a mark and the files now.
pub fn changes_since(mark: &Mark, kept_dir: &Path, index: &Index, scope: &Scope) -> Result<Changes> {
    let now: HashMap<String, i64> = listed(index, scope)?.into_iter().collect();
    let mut out = Vec::new();
    let mut seen = HashSet::new();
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
    for s in index.graph(scope)?.stale {
        if !was_stale.contains(s.path.as_str()) {
            let time = std::fs::metadata(&s.because).map(|m| mtime_ms(&m)).unwrap_or(0);
            out.push(Change { path: s.path.clone(), group: "stale", what: "stale", time, because: Some(s.because), upstream: s.upstream, ..Default::default() });
        }
    }
    out.sort_by(|a, b| b.time.cmp(&a.time).then_with(|| a.path.cmp(&b.path)));
    Ok(Changes { taken: mark.taken, why: mark.why.clone(), kept_bytes: mark.kept_bytes, changes: out })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::{indexed, rescan, write};

    /// A made-up project: raw data, a script cleaning it, the clean data and a table made from it.
    fn engine(own: &Path) -> Engine {
        Engine::new(&own.join("spill")).unwrap()
    }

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

    /// Wait so that a file written next has a later time than the mark's.
    fn later() {
        std::thread::sleep(std::time::Duration::from_millis(30));
    }

    #[test]
    fn nothing_changed_right_after_a_mark() {
        let (_dir, own, index, scope, folders) = project();
        let marks = Marks::new(own.path().join("marks"));
        assert!(marks.changes(1, &index, None, &scope).unwrap().is_none(), "no mark yet");
        let mark = marks.take(1, &index, &engine(own.path()), &scope, &folders, "Claude Code", false).unwrap().unwrap();
        assert_eq!(mark.why, "Claude Code");
        assert_eq!(mark.files.len(), 5);
        let data = |f: &&Marked| f.path.ends_with(".csv");
        assert!(mark.files.iter().filter(|f| !data(f)).all(|f| f.kept.is_some()), "every small script kept: {:?}", mark.files);
        assert!(mark.files.iter().filter(data).all(|f| f.kept.is_none() && f.print.is_some()), "datasets only as prints: {:?}", mark.files);
        let ch = marks.changes(1, &index, None, &scope).unwrap().unwrap();
        assert!(ch.changes.is_empty(), "{:?}", ch.changes);
        assert!(ch.kept_bytes > 0);
    }

    #[test]
    fn a_script_and_its_data_changed_a_file_added_and_one_removed() {
        let (dir, own, index, scope, folders) = project();
        let root = dir.path();
        let marks = Marks::new(own.path().join("marks"));
        marks.take(7, &index, &engine(own.path()), &scope, &folders, "", false).unwrap();
        later();
        write(root, "code/clean.py", b"import pandas as pd\nd = pd.read_csv('data/raw.csv')\nd = d[d.x > 10]\nd.to_csv('data/clean.csv')\n");
        write(root, "data/clean.csv", b"id,x,y\n2,20,1\n3,30,1\n");
        write(root, "code/extra.do", b"use data/clean.csv\n");
        std::fs::remove_file(root.join("out/table.csv")).unwrap();
        rescan(&index, &scope);
        let ch = marks.changes(7, &index, Some(&engine(own.path())), &scope).unwrap().unwrap();
        let find = |end: &str| ch.changes.iter().find(|c| c.path.replace('\\', "/").ends_with(end) && c.group != "stale").unwrap_or_else(|| panic!("{end} in {:?}", ch.changes));
        let script = find("code/clean.py");
        assert_eq!((script.group, script.what, script.lines), ("scripts", "changed", Some((1, 0))));
        let kept = Path::new(script.kept.as_ref().expect("a copy to compare with"));
        assert_eq!(kept.file_name().unwrap(), "clean.py", "under its own name");
        assert!(std::fs::read_to_string(kept).unwrap().lines().count() == 3, "as it was at the mark");
        let data = find("data/clean.csv");
        assert_eq!((data.group, data.what), ("data", "changed"));
        assert_eq!(data.columns_added, vec!["y".to_string()]);
        assert_eq!(data.rows, Some((Some(3), Some(2))), "a CSV file's rows counted");
        assert_eq!(find("code/extra.do").what, "added");
        assert_eq!(find("out/table.csv").what, "removed");
        assert!(!ch.changes.iter().any(|c| c.path.ends_with("raw.csv")), "raw data did not change");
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
        let marks = Marks::new(own.path().join("marks"));
        marks.take(2, &index, &engine(own.path()), &scope, &folders, "", false).unwrap();
        later();
        write(dir.path(), "code/table.py", b"import pandas as pd\nd = pd.read_csv('data/clean.csv')\nd.head().to_csv('out/table.csv')\n");
        rescan(&index, &scope);
        let ch = marks.changes(2, &index, Some(&engine(own.path())), &scope).unwrap().unwrap();
        let stale = ch.changes.iter().find(|c| c.what == "stale").unwrap_or_else(|| panic!("{:?}", ch.changes));
        assert!(stale.path.replace('\\', "/").ends_with("out/table.csv"));
        assert!(stale.because.as_ref().unwrap().replace('\\', "/").ends_with("code/table.py"));
    }

    #[test]
    fn a_mark_said_again_keeps_its_copies_and_a_copy_held_open_does_not_stop_the_next() {
        let (_dir, own, index, scope, folders) = project();
        let marks = Marks::new(own.path().join("marks"));
        let first = marks.take(4, &index, &engine(own.path()), &scope, &folders, "Claude Code", false).unwrap().unwrap();
        later();
        marks.touch(4, "Codex").unwrap();
        let again = marks.get(4).unwrap();
        assert_eq!(again.why, "Codex");
        assert!(again.taken > first.taken);
        assert_eq!(again.files, first.files, "the same copies");
        // A copy open elsewhere (a Compare tab) while the next mark is taken.
        let ch = marks.changes(4, &index, Some(&engine(own.path())), &scope).unwrap().unwrap();
        assert!(ch.changes.is_empty());
        let kept = marks.current(4).unwrap().join("kept").join(first.files.iter().find_map(|f| f.kept.clone()).unwrap());
        let held = std::fs::File::open(&kept).unwrap();
        later();
        marks.take(4, &index, &engine(own.path()), &scope, &folders, "", false).unwrap().unwrap();
        assert_eq!(marks.get(4).unwrap().why, "", "the new mark is in use");
        drop(held);
    }

    #[test]
    fn a_new_mark_replaces_the_last_and_a_removed_project_forgets_it() {
        let (dir, own, index, scope, folders) = project();
        let marks = Marks::new(own.path().join("marks"));
        marks.take(3, &index, &engine(own.path()), &scope, &folders, "", false).unwrap();
        later();
        write(dir.path(), "code/table.py", b"# changed\n");
        rescan(&index, &scope);
        assert!(!marks.changes(3, &index, Some(&engine(own.path())), &scope).unwrap().unwrap().changes.is_empty());
        marks.take(3, &index, &engine(own.path()), &scope, &folders, "Codex", false).unwrap();
        let ch = marks.changes(3, &index, Some(&engine(own.path())), &scope).unwrap().unwrap();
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

    #[test]
    fn a_datasets_rows_added_dropped_and_changed_counted_without_a_copy() {
        let (dir, own, index, scope, folders) = project();
        let before: Vec<(u32, u32, String)> = (1..=100).flat_map(|id| [2020, 2021].map(|y| (id, y, format!("{}.5", id * 10 + y % 10)))).collect();
        write(dir.path(), "data/panel.csv", &panel(&before));
        rescan(&index, &scope);
        let marks = Marks::new(own.path().join("marks"));
        let e = engine(own.path());
        let mark = marks.take(5, &index, &e, &scope, &folders, "Codex", false).unwrap().unwrap();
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
        let ch = marks.changes(5, &index, Some(&e), &scope).unwrap().unwrap();
        let c = ch.changes.iter().find(|c| c.path.ends_with("panel.csv")).unwrap();
        assert_eq!(c.rows, Some((Some(200), Some(193))));
        let r = c.row_shift.as_ref().expect("rows counted");
        let near = |a: u64, b: u64| a.abs_diff(b) <= 2;
        assert!(near(r.added, 3) && near(r.dropped, 10) && r.changed.is_some_and(|n| near(n, 7)), "{r:?}");
        assert_eq!(r.key, vec!["id".to_string(), "year".to_string()]);
        let id = c.columns_changed.iter().find(|s| s.name == "id").expect("id's greatest changed");
        assert_eq!(id.max, Some((Some("100".into()), Some("102".into()))));
        assert!(c.columns_changed.iter().any(|s| s.name == "x" && s.mean.is_some()));
        assert!(c.kept.is_none());
    }

    #[test]
    fn copies_of_datasets_only_when_asked_for() {
        let (_dir, own, index, scope, folders) = project();
        let marks = Marks::new(own.path().join("marks"));
        let mark = marks.take(6, &index, &engine(own.path()), &scope, &folders, "", true).unwrap().unwrap();
        assert!(mark.files.iter().all(|f| f.kept.is_some()), "{:?}", mark.files);
    }
}
