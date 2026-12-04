//! frds Pro's Compare, run in the app on the engine in `pro/compare`: two
//! files of a kind read and compared, and a file's likely other versions
//! found among the project's files and in backup folders beside it.
//!
//! The page is sent the rows of changes and a few either side; the rest of a
//! comparison is kept here, a few comparisons at a time, until it asks for a
//! fold's rows, so a large file costs the page only what it draws.

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use frds_pro_compare::versions::{relation, Relation};
use frds_pro_compare::{compare, decode, family, read_code, read_docx, read_tex, read_tex_without_comments, view, view_range, Compared, Doc, Family, Options, View};
use serde::Serialize;

use crate::error::{Error, Result};
use crate::t;

fn ext_of(p: &Path) -> String {
    p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// The family of a file, if it can be compared. Word's lock files (`~$paper.docx`, left beside a document open in Word) are not documents.
pub fn family_of(p: &Path) -> Option<Family> {
    if p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("~$")) {
        return None;
    }
    family(&ext_of(p))
}

/// Bytes read at most from each side.
const MOST_BYTES: u64 = 64 * 1024 * 1024;
/// Unchanged rows shown either side of a change; the rest folded.
const CONTEXT: usize = 3;
/// Comparisons kept for their folds to be opened.
const KEPT: usize = 8;

/// A file read, and the encoding its text was in when not UTF-8.
fn read(p: &Path, fam: Family, o: &Options) -> Result<(Doc, Option<&'static str>)> {
    if std::fs::metadata(p)?.len() > MOST_BYTES {
        return Err(Error::Other(t!("compare.tooLarge", name = p.file_name().unwrap_or_default().to_string_lossy())));
    }
    let bytes = std::fs::read(p)?;
    if fam == Family::Docx {
        let doc = read_docx(&bytes).map_err(|_| Error::Other(t!("compare.notDocx", name = p.file_name().unwrap_or_default().to_string_lossy())))?;
        return Ok((doc, None));
    }
    let (text, encoding) = decode(&bytes);
    Ok((
        match fam {
            Family::Tex if o.hide_comments => read_tex_without_comments(&text),
            Family::Tex => read_tex(&text),
            _ if ext_of(p) == "ipynb" => read_code(&crate::links::notebook_code(&text)),
            _ => read_code(&text),
        },
        encoding,
    ))
}

/// Two files compared; they must be of one family. With the encodings each was read in.
pub fn run(a: &Path, b: &Path, o: &Options) -> Result<(Compared, [Option<&'static str>; 2])> {
    let (fa, fb) = (family_of(a), family_of(b));
    let fam = match (fa, fb) {
        (Some(x), Some(y)) if x == y => x,
        (None, _) | (_, None) => return Err(Error::Other(t!("compare.cannot"))),
        _ => return Err(Error::Other(t!("compare.notSameKind"))),
    };
    let ((da, ea), (db, eb)) = (read(a, fam, o)?, read(b, fam, o)?);
    Ok((compare(&da, &db, fam, o), [ea, eb]))
}

/// Comparisons kept for their folds, newest last.
#[derive(Default)]
pub struct Kept {
    next: u64,
    list: VecDeque<(u64, Arc<Compared>)>,
}

pub type Cache = Mutex<Kept>;

/// A comparison as the page first draws it, with which file is on which side.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Pair {
    #[serde(flatten)]
    pub view: View,
    /// The number to ask for its folds by.
    pub id: u64,
    pub left_path: String,
    pub right_path: String,
    pub left_modified: i64,
    pub right_modified: i64,
    /// The encoding each side's text was in, when not UTF-8.
    pub left_encoding: Option<&'static str>,
    pub right_encoding: Option<&'static str>,
}

fn modified(p: &Path) -> i64 {
    std::fs::metadata(p).ok().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_millis() as i64).unwrap_or(0)
}

/// Two files compared, the older on the left when `older_first`, else `a` on the left.
pub fn pair(a: &Path, b: &Path, o: &Options, older_first: bool, cache: &Cache) -> Result<Pair> {
    let (ma, mb) = (modified(a), modified(b));
    let (l, r, ml, mr) = if older_first && mb < ma { (b, a, mb, ma) } else { (a, b, ma, mb) };
    let (compared, [le, re]) = run(l, r, o)?;
    let v = view(&compared, CONTEXT);
    let mut k = cache.lock().unwrap();
    k.next += 1;
    let id = k.next;
    k.list.push_back((id, Arc::new(compared)));
    while k.list.len() > KEPT {
        k.list.pop_front();
    }
    Ok(Pair { view: v, id, left_path: l.to_string_lossy().into_owned(), right_path: r.to_string_lossy().into_owned(), left_modified: ml, right_modified: mr, left_encoding: le, right_encoding: re })
}

/// Rows `[from, to)` of a comparison kept, to open a fold; None once it is no longer kept.
pub fn rows(cache: &Cache, id: u64, from: usize, to: usize) -> Option<View> {
    let c = cache.lock().unwrap().list.iter().find(|(i, _)| *i == id).map(|(_, c)| c.clone())?;
    Some(view_range(&c, from, to))
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Version {
    pub path: String,
    pub modified: i64,
    pub size: u64,
    /// A version by its name.
    pub likely: bool,
    /// A name like it but for other tags (`reg_US`, `reg_UK`): perhaps a version.
    pub similar: bool,
    /// The same bytes as the file.
    pub same: bool,
}

/// Folders where people keep older copies.
const BACKUP_DIRS: &[&str] = &["backup", "backups", "old", "archive", "archives", "versions", "bak", "previous", "drafts", "_old", "_backup", "_archive", "old versions"];

fn files_in(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        out.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_file()));
    }
}

/// Backup folders under a folder, a level or two down (`old/2024-03/`).
fn backup_dirs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_lowercase();
        let p = e.path();
        if p.is_dir() && BACKUP_DIRS.contains(&name.as_str()) {
            files_in(&p, out);
            if let Ok(sub) = std::fs::read_dir(&p) {
                for s in sub.flatten().filter(|s| s.path().is_dir()) {
                    files_in(&s.path(), out);
                }
            }
        }
    }
}

fn same_bytes(a: &Path, b: &Path) -> bool {
    match (std::fs::read(a), std::fs::read(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// A file's likely other versions, newest first, then those of similar
/// names; then, with `query`, other files of its kind whose names hold it.
/// `project` is every file the project's index lists.
pub fn versions(path: &Path, query: Option<&str>, project: &[String]) -> Vec<Version> {
    let Some(fam) = family_of(path) else { return Vec::new() };
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut found: Vec<PathBuf> = project.iter().map(PathBuf::from).collect();
    if let Some(dir) = path.parent() {
        files_in(dir, &mut found);
        backup_dirs(dir, &mut found);
        if let Some(up) = dir.parent() {
            backup_dirs(up, &mut found);
        }
    }
    // Paths compared whatever their separators and case.
    let norm = |p: &Path| p.to_string_lossy().replace('\\', "/").to_lowercase();
    let me = norm(path);
    let mut seen = HashSet::new();
    let size = std::fs::metadata(path).map(|m| m.len()).ok();
    let q = query.map(|q| q.trim().to_lowercase()).filter(|q| !q.is_empty());
    let mut out: Vec<Version> = Vec::new();
    for p in found {
        let key = norm(&p);
        if key == me || !seen.insert(key) || family_of(&p) != Some(fam) {
            continue;
        }
        let n = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        // A version is a file of the same type: paper.css is not a version of paper.js.
        let rel = if ext_of(&p) == ext_of(path) { relation(&name, &n) } else { None };
        let (likely, similar) = (rel == Some(Relation::Version), rel == Some(Relation::Similar));
        if !likely && !similar && !q.as_ref().is_some_and(|q| n.to_lowercase().contains(q.as_str())) {
            continue;
        }
        let Ok(m) = std::fs::metadata(&p) else { continue };
        let modified = modified(&p);
        // Reading a cloud-only file would download it: such a copy is not checked for being the same.
        let same = (likely || similar) && Some(m.len()) == size && m.len() <= MOST_BYTES && !crate::cloud::is_online_only(&p) && !crate::cloud::is_online_only(path) && same_bytes(path, &p);
        out.push(Version { path: p.to_string_lossy().into_owned(), modified, size: m.len(), likely, similar, same });
    }
    let tier = |v: &Version| if v.likely { 0 } else if v.similar { 1 } else { 2 };
    out.sort_by(|a, b| tier(a).cmp(&tier(b)).then(b.modified.cmp(&a.modified)));
    // Versions and similar names all, others at most 50.
    let named = out.iter().filter(|v| v.likely || v.similar).count();
    out.truncate(named + 50);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_beside_and_in_backup_folders() {
        let d = std::env::temp_dir().join(format!("frds-compare-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("paper/old")).unwrap();
        let w = |rel: &str, s: &[u8]| std::fs::write(d.join(rel), s).unwrap();
        w("paper/main.tex", b"We study firms now.");
        w("paper/main_v2.tex", b"We study firms before.");
        w("paper/main (copy).tex", b"We study firms now.");
        w("paper/old/main_2024.tex", b"long ago");
        w("paper/main_US.tex", b"US");
        w("paper/other.tex", b"x");
        w("paper/main.docx", b"not the same kind");
        w("paper/main.bib", b"another type of the same family");
        w("paper/~$main.tex", b"a lock file");
        let v = versions(&d.join("paper/main.tex"), None, &[]);
        let names: Vec<(String, bool, bool)> = v.iter().map(|v| (Path::new(&v.path).file_name().unwrap().to_string_lossy().into_owned(), v.likely, v.same)).collect();
        assert_eq!(names.len(), 4);
        for n in ["main (copy).tex", "main_2024.tex", "main_v2.tex", "main_US.tex"] {
            assert!(names.iter().any(|x| x.0 == n && x.1), "{n}");
        }
        assert!(names.iter().any(|x| x.0 == "main (copy).tex" && x.2));
        // reg_US's versions: reg_US_v2; reg_UK only a similar name, listed after.
        w("paper/reg_US.do", b"a");
        w("paper/reg_US_v2.do", b"b");
        w("paper/reg_UK.do", b"c");
        let v = versions(&d.join("paper/reg_US.do"), None, &[]);
        let got: Vec<(String, bool, bool)> = v.iter().map(|v| (Path::new(&v.path).file_name().unwrap().to_string_lossy().into_owned(), v.likely, v.similar)).collect();
        assert_eq!(got, [("reg_US_v2.do".into(), true, false), ("reg_UK.do".into(), false, true)]);
        // A search adds other files of the kind.
        assert!(versions(&d.join("paper/main.tex"), Some("oth"), &[]).iter().any(|v| v.path.ends_with("other.tex") && !v.likely));
        // Two kinds are not compared.
        assert!(run(&d.join("paper/main.tex"), &d.join("paper/main.docx"), &Options::default()).is_err());
        let (c, _) = run(&d.join("paper/main.tex"), &d.join("paper/main_v2.tex"), &Options::default()).unwrap();
        assert_eq!(c.counts.changed, 1);
        // Folds are kept to be opened.
        let cache = Cache::default();
        let p = pair(&d.join("paper/main.tex"), &d.join("paper/main_v2.tex"), &Options::default(), true, &cache).unwrap();
        assert!(rows(&cache, p.id, 0, 1).is_some());
        assert!(rows(&cache, p.id + 1, 0, 1).is_none());
        // Text in other encodings: a BOM is not a change; GBK is read as GBK.
        w("paper/bom.do", b"\xEF\xBB\xBFuse data\n");
        w("paper/bom_v2.do", b"use data\n");
        let (c, enc) = run(&d.join("paper/bom.do"), &d.join("paper/bom_v2.do"), &Options::default()).unwrap();
        assert_eq!((c.counts.changed, c.counts.added, c.counts.deleted), (0, 0, 0));
        assert_eq!(enc, [None, None]);
        w("paper/gbk.do", b"* \xCA\xFD\xBE\xDD\n");
        w("paper/gbk_v2.do", "* 数据\n".as_bytes());
        let (c, enc) = run(&d.join("paper/gbk.do"), &d.join("paper/gbk_v2.do"), &Options::default()).unwrap();
        assert_eq!(c.counts.changed + c.counts.added, 0);
        assert_eq!(enc, [Some("GBK"), None]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
