//! frds Pro's Compare, run in the app on the engine in `pro/compare`: two
//! files of a kind read and compared, and a file's likely other versions
//! found among the project's files and in backup folders beside it.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use frds_pro_compare::{compare, family, read_code, read_docx, read_tex, Compared, Doc, Family, Options};
use serde::Serialize;

use crate::error::{Error, Result};
use crate::t;

fn ext_of(p: &Path) -> String {
    p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// The family of a file, if it can be compared.
pub fn family_of(p: &Path) -> Option<Family> {
    family(&ext_of(p))
}

/// Bytes read at most from each side: a Word file is mostly zipped markup and
/// pictures; a text file's every line is sent to the page.
const MOST_BYTES: u64 = 64 * 1024 * 1024;
const MOST_TEXT_BYTES: u64 = 10 * 1024 * 1024;

fn read(p: &Path, fam: Family) -> Result<Doc> {
    let most = if fam == Family::Docx { MOST_BYTES } else { MOST_TEXT_BYTES };
    if std::fs::metadata(p)?.len() > most {
        return Err(Error::Other(t!("compare.tooLarge", name = p.file_name().unwrap_or_default().to_string_lossy())));
    }
    let bytes = std::fs::read(p)?;
    Ok(match fam {
        Family::Docx => read_docx(&bytes).map_err(|_| Error::Other(t!("compare.notDocx", name = p.file_name().unwrap_or_default().to_string_lossy())))?,
        Family::Tex => read_tex(&String::from_utf8_lossy(&bytes)),
        Family::Code if ext_of(p) == "ipynb" => read_code(&crate::links::notebook_code(&String::from_utf8_lossy(&bytes))),
        Family::Code => read_code(&String::from_utf8_lossy(&bytes)),
    })
}

/// Two files compared; they must be of one family.
pub fn run(a: &Path, b: &Path, o: &Options) -> Result<Compared> {
    let (fa, fb) = (family_of(a), family_of(b));
    let fam = match (fa, fb) {
        (Some(x), Some(y)) if x == y => x,
        (None, _) | (_, None) => return Err(Error::Other(t!("compare.cannot"))),
        _ => return Err(Error::Other(t!("compare.notSameKind"))),
    };
    Ok(compare(&read(a, fam)?, &read(b, fam)?, fam, o))
}

/// A comparison, with which file is on which side.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Pair {
    #[serde(flatten)]
    pub compared: Compared,
    pub left_path: String,
    pub right_path: String,
    pub left_modified: i64,
    pub right_modified: i64,
}

fn modified(p: &Path) -> i64 {
    std::fs::metadata(p).ok().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_millis() as i64).unwrap_or(0)
}

/// Two files compared, the older on the left when `older_first`, else `a` on the left.
pub fn pair(a: &Path, b: &Path, o: &Options, older_first: bool) -> Result<Pair> {
    let (ma, mb) = (modified(a), modified(b));
    let (l, r, ml, mr) = if older_first && mb < ma { (b, a, mb, ma) } else { (a, b, ma, mb) };
    Ok(Pair { compared: run(l, r, o)?, left_path: l.to_string_lossy().into_owned(), right_path: r.to_string_lossy().into_owned(), left_modified: ml, right_modified: mr })
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Version {
    pub path: String,
    pub modified: i64,
    pub size: u64,
    /// A version by its name, not only a file of the same kind.
    pub likely: bool,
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

/// A file's likely other versions, newest first; then, with `query`, other
/// files of its kind whose names hold it. `project` is every file the
/// project's index lists.
pub fn versions(path: &Path, query: Option<&str>, project: &[String]) -> Vec<Version> {
    let Some(fam) = family_of(path) else { return Vec::new() };
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = frds_pro_compare::versions::stem(&name);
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
        let likely = frds_pro_compare::versions::stem(&n) == stem;
        if !likely && !q.as_ref().is_some_and(|q| n.to_lowercase().contains(q.as_str())) {
            continue;
        }
        let Ok(m) = std::fs::metadata(&p) else { continue };
        let modified = modified(&p);
        // Reading a cloud-only file would download it: such a copy is not checked for being the same.
        let same = likely && Some(m.len()) == size && m.len() <= MOST_BYTES && !crate::cloud::is_online_only(&p) && !crate::cloud::is_online_only(path) && same_bytes(path, &p);
        out.push(Version { path: p.to_string_lossy().into_owned(), modified, size: m.len(), likely, same });
    }
    out.sort_by(|a, b| b.likely.cmp(&a.likely).then(b.modified.cmp(&a.modified)));
    // Likely ones all, others at most 50.
    let likely = out.iter().filter(|v| v.likely).count();
    out.truncate(likely + 50);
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
        let w = |rel: &str, s: &str| std::fs::write(d.join(rel), s).unwrap();
        w("paper/main.tex", "We study firms now.");
        w("paper/main_v2.tex", "We study firms before.");
        w("paper/main (copy).tex", "We study firms now.");
        w("paper/old/main_2024.tex", "long ago");
        w("paper/other.tex", "x");
        w("paper/main.docx", "not the same kind");
        let v = versions(&d.join("paper/main.tex"), None, &[]);
        let mut names: Vec<(String, bool)> = v.iter().map(|v| (Path::new(&v.path).file_name().unwrap().to_string_lossy().into_owned(), v.same)).collect();
        names.sort();
        assert_eq!(names, [("main (copy).tex".into(), true), ("main_2024.tex".into(), false), ("main_v2.tex".into(), false)]);
        // A search adds other files of the kind.
        assert!(versions(&d.join("paper/main.tex"), Some("oth"), &[]).iter().any(|v| v.path.ends_with("other.tex") && !v.likely));
        // Two kinds are not compared.
        assert!(run(&d.join("paper/main.tex"), &d.join("paper/main.docx"), &Options::default()).is_err());
        let c = run(&d.join("paper/main.tex"), &d.join("paper/main_v2.tex"), &Options::default()).unwrap();
        assert_eq!(c.counts.changed, 1);
        let _ = std::fs::remove_dir_all(&d);
    }
}
