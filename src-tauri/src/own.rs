//! frds's own folders, and the only way frds writes, removes or renames a
//! file. frds reads a person's project and never changes it: everything it
//! keeps (its settings, its record of projects, notes and tags, the index,
//! temporary files of the data engine, plugins and models it is asked to
//! install) is in folders of its own, named here once when it starts.
//!
//! Every write goes through this module, and each function refuses a path
//! that is not inside one of those folders: a relative path, a path that
//! climbs out with `..`, a project's file. So a mistake elsewhere (a folder
//! that was never set, a name read from a file) fails with an error instead
//! of touching someone's work. `scripts/writes-check.mjs` fails the build if
//! code outside this module calls the standard library's writing functions.

use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::RwLock;

static FOLDERS: RwLock<Vec<PathBuf>> = RwLock::new(Vec::new());

/// A path with `.` and `..` worked out, without asking the disk. None for a
/// relative path, or one that climbs above its root.
fn plain(path: &Path) -> Option<PathBuf> {
    if !path.is_absolute() {
        return None;
    }
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            c => out.push(c),
        }
    }
    Some(out)
}

/// Name a folder as frds's own. Called as frds starts, for its data folders
/// and the data engine's temporary folder; tests name their scratch folders.
pub fn claim(folder: &Path) {
    if let Some(f) = plain(folder) {
        let mut all = FOLDERS.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !all.contains(&f) {
            all.push(f);
        }
    }
}

/// Whether a path is inside one of frds's own folders (and is not the folder itself's parent).
pub fn is_own(path: &Path) -> bool {
    let Some(p) = plain(path) else { return false };
    if FOLDERS.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().any(|f| p.starts_with(f)) {
        return true;
    }
    // Unit tests work in the system's temporary folder, which no project is in.
    cfg!(test) && plain(&std::env::temp_dir()).is_some_and(|t| p.starts_with(t))
}

/// The path, if frds may write there; else an error that names it.
pub fn check(path: &Path) -> io::Result<&Path> {
    if is_own(path) {
        Ok(path)
    } else {
        Err(io::Error::new(io::ErrorKind::PermissionDenied, format!("frds does not write outside its own folders: {}", path.display())))
    }
}

/// Write a whole file at once: to a file beside it first, then put in its place, so a crash or a
/// full disk partway leaves the old file whole rather than a cut one.
pub fn write(path: impl AsRef<Path>, contents: impl AsRef<[u8]>) -> io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = check(path.as_ref())?;
    let name = path.file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("not a file: {}", path.display())))?;
    // Named for this process and this write, so two writes of the same file never share it.
    let temp = path.with_file_name(format!(".{}.{}-{}.tmp", name.to_string_lossy(), std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let wrote = (|| {
        let mut f = std::fs::File::create(check(&temp)?)?;
        f.write_all(contents.as_ref())?;
        f.sync_all()?;
        drop(f);
        // Windows can deny concurrent replacements of the same destination.
        // Keep the writes and flushes parallel; serialize only the final rename.
        #[cfg(windows)]
        let _guard = {
            static REPLACE: std::sync::Mutex<()> = std::sync::Mutex::new(());
            REPLACE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        std::fs::rename(check(&temp)?, path)
    })();
    if wrote.is_err() {
        let _ = check(&temp).and_then(std::fs::remove_file);
    }
    wrote
}

/// A new, empty file (or an existing one emptied) to write to.
pub fn create(path: impl AsRef<Path>) -> io::Result<std::fs::File> {
    std::fs::File::create(check(path.as_ref())?)
}

/// A file to add to at its end, made if missing.
pub fn append(path: impl AsRef<Path>) -> io::Result<std::fs::File> {
    std::fs::OpenOptions::new().create(true).append(true).open(check(path.as_ref())?)
}

pub fn create_dir_all(path: impl AsRef<Path>) -> io::Result<()> {
    std::fs::create_dir_all(check(path.as_ref())?)
}

pub fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
    std::fs::remove_file(check(path.as_ref())?)
}

pub fn remove_dir_all(path: impl AsRef<Path>) -> io::Result<()> {
    std::fs::remove_dir_all(check(path.as_ref())?)
}

/// Rename within frds's folders: both ends are its own.
pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
    std::fs::rename(check(from.as_ref())?, check(to.as_ref())?)
}

/// A store frds makes from other things, opened; if it cannot be, it is set aside (renamed
/// `<name>.damaged-<time>`, with its journal files, for whatever it held that cost something, such
/// as a model's answers) and made anew.
pub fn anew<T, E>(file: &Path, open: impl Fn(&Path) -> Result<T, E>) -> Result<T, E>
where
    E: std::fmt::Display + From<io::Error>,
{
    open(file).or_else(|e| {
        eprintln!("{} made anew: {e}", file.display());
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        for end in ["", "-wal", "-shm", "-journal"] {
            let f = std::path::PathBuf::from(format!("{}{end}", file.display()));
            if f.exists() {
                rename(&f, format!("{}.damaged-{stamp}{end}", file.display()))?;
            }
        }
        open(file)
    })
}

/// A file of frds's own that could not all be read, copied beside itself as `<name>.unread` before what
/// was read of it is saved over it: as when a newer frds wrote it.
pub fn keep_unread(file: &Path) {
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    if let Err(e) = copy_in(file, file.with_file_name(format!("{name}.unread"))) {
        eprintln!("{} not copied aside: {e}", file.display());
    }
}

/// Copy a file into frds's folders. The source is only read, and may be anywhere.
pub fn copy_in(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<u64> {
    std::fs::copy(from, check(to.as_ref())?)
}

/// Copy a file into frds's folders keeping the time it was last changed, as a copy of it as it was.
pub fn copy_in_as_it_was(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<u64> {
    let modified = from.as_ref().metadata()?.modified()?;
    let n = std::fs::copy(from.as_ref(), check(to.as_ref())?)?;
    // A file kept read-only (raw data often is) gives its copy the same mark: the copy is frds's own, and its time is still to be set.
    let copy = check(to.as_ref())?;
    let mut rights = copy.metadata()?.permissions();
    if rights.readonly() {
        #[allow(clippy::permissions_set_readonly_false)]
        rights.set_readonly(false);
        std::fs::set_permissions(check(to.as_ref())?, rights)?;
    }
    std::fs::File::options().write(true).open(copy)?.set_modified(modified)?;
    Ok(n)
}

/// A folder the person picked, just now, in frds's own folder dialog, to
/// save something new in. The one way frds writes outside its own folders:
/// only there, only new files, never one that exists.
pub struct Picked(PathBuf);

/// Asks the person for a folder to save new files in; None if they cancel.
pub fn pick_folder(app: &tauri::AppHandle, title: &str) -> Option<Picked> {
    use tauri_plugin_dialog::DialogExt;
    // End-to-end tests cannot click a dialog; a debug build takes the folder from them.
    #[cfg(debug_assertions)]
    if let Ok(f) = std::env::var("FRDS_E2E_PICK_FOLDER") {
        return Some(Picked(PathBuf::from(f)));
    }
    let picked = app.dialog().file().set_title(title).blocking_pick_folder()?;
    picked.into_path().ok().map(Picked)
}

/// Writes a new file named `name` in a folder the person picked. A file of
/// that name already there is left alone: the new one is named `stem (2).ext`,
/// `stem (3).ext` and so on. Returns where it went.
pub fn write_new(folder: &Picked, name: &str, contents: impl AsRef<[u8]>) -> io::Result<PathBuf> {
    use std::io::Write;
    let (mut f, path) = new_file(folder, name)?;
    f.write_all(contents.as_ref())?;
    Ok(path)
}

/// Copies a file into a folder the person picked, as a new file named as
/// `write_new` names it. The source is only read.
pub fn copy_new(folder: &Picked, name: &str, from: &Path) -> io::Result<PathBuf> {
    let mut source = std::fs::File::open(from)?;
    let (mut f, path) = new_file(folder, name)?;
    std::io::copy(&mut source, &mut f)?;
    Ok(path)
}

fn new_file(folder: &Picked, name: &str) -> io::Result<(std::fs::File, PathBuf)> {
    if name.is_empty() || name.contains(['/', '\\']) || name == "." || name == ".." || name.contains(':') {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("not a file name: {name}")));
    }
    let (stem, ext) = match name.rfind('.') {
        Some(i) if i > 0 => (&name[..i], &name[i..]),
        _ => (name, ""),
    };
    for n in 1..1000 {
        let path = folder.0.join(if n == 1 { name.to_string() } else { format!("{stem} ({n}){ext}") });
        match std::fs::File::create_new(&path) {
            Ok(f) => return Ok((f, path)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("too many files named like {name}")))
}

/// Let a file be run (a downloaded program of frds's own). Unix only; elsewhere there is nothing to set.
#[cfg(unix)]
pub fn make_runnable(path: impl AsRef<Path>) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(check(path.as_ref())?, std::fs::Permissions::from_mode(0o755))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A folder taken as picked, for tests.
    pub(crate) fn picked_for_test(folder: &Path) -> Picked {
        Picked(folder.to_path_buf())
    }

    /// A read-only file (raw data often is) is copied with its time, the copy left writable.
    #[test]
    fn a_read_only_file_is_copied_as_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let from = dir.path().join("raw.csv");
        std::fs::write(&from, "a\n1\n").unwrap();
        let mut rights = from.metadata().unwrap().permissions();
        rights.set_readonly(true);
        std::fs::set_permissions(&from, rights).unwrap();
        let to = dir.path().join("kept.csv");
        assert_eq!(copy_in_as_it_was(&from, &to).unwrap(), 4);
        assert_eq!(to.metadata().unwrap().modified().unwrap(), from.metadata().unwrap().modified().unwrap());
        assert!(!to.metadata().unwrap().permissions().readonly());
        // So the folder can be removed.
        let mut rights = from.metadata().unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        rights.set_readonly(false);
        std::fs::set_permissions(&from, rights).unwrap();
    }

    #[test]
    fn a_picked_folder_gets_new_files_and_keeps_old_ones() {
        let dir = tempfile::tempdir().unwrap();
        let old = dir.path().join("links.csv");
        std::fs::write(&old, "mine").unwrap();
        let f = picked_for_test(dir.path());
        let p = write_new(&f, "links.csv", "new").unwrap();
        assert_eq!(p, dir.path().join("links (2).csv"));
        assert_eq!(std::fs::read_to_string(&old).unwrap(), "mine");
        assert_eq!(write_new(&f, "links.csv", "x").unwrap(), dir.path().join("links (3).csv"));
        assert!(write_new(&f, "../up.csv", "x").is_err());
        assert!(write_new(&f, "a\\b.csv", "x").is_err());
    }

    #[test]
    fn a_file_is_written_whole_and_put_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("settings.json");
        write(&f, "old").unwrap();
        write(&f, "new and longer").unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "new and longer");
        // Many at once: each write whole, and nothing left beside it.
        std::thread::scope(|s| {
            for i in 0..8 {
                let f = &f;
                s.spawn(move || {
                    for _ in 0..20 {
                        write(f, format!("{i}").repeat(1000)).unwrap();
                    }
                });
            }
        });
        let text = std::fs::read_to_string(&f).unwrap();
        assert!(text.len() == 1000 && text.chars().all(|c| c == text.chars().next().unwrap()), "one write, whole");
        let names: Vec<_> = std::fs::read_dir(dir.path()).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        assert_eq!(names, ["settings.json"]);
        // A write that cannot be put in place (a folder there) leaves nothing beside it.
        std::fs::create_dir(dir.path().join("taken")).unwrap();
        assert!(write(dir.path().join("taken"), "x").is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn only_frds_own_folders_are_written_to() {
        let dir = tempfile::tempdir().unwrap();
        let mine = dir.path().join("frds-data");
        claim(&mine);
        assert!(is_own(&mine.join("settings.json")));
        assert!(is_own(&mine.join("a").join("..").join("b.txt")));
        // Not a path that climbs out, a relative path, or nothing at all.
        for no in [Path::new("models/x.gguf"), Path::new(""), Path::new("settings.json"), Path::new("..")] {
            assert!(check(no).is_err(), "{}", no.display());
        }
        #[cfg(windows)]
        let elsewhere = [PathBuf::from(r"C:\Users\someone\Dropbox\paper\data\crsp.dta"), PathBuf::from(r"D:\data\raw\funda.sas7bdat"), PathBuf::from(r"\\server\share\project\x.csv")];
        #[cfg(not(windows))]
        let elsewhere = [PathBuf::from("/home/someone/Dropbox/paper/data/crsp.dta"), PathBuf::from("/data/raw/funda.sas7bdat"), PathBuf::from("/")];
        // (In tests the system's temporary folder is allowed, so these are checked with the rule itself.)
        let own = |p: &Path| plain(p).is_some_and(|p| FOLDERS.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().any(|f| p.starts_with(f)));
        for p in &elsewhere {
            assert!(!own(p), "{}", p.display());
        }
        let climbs = mine.join("..").join("..").join("project").join("data.csv");
        assert!(!own(&climbs), "{}", climbs.display());
        // A file in a project is refused by every function.
        let project = dir.path().join("project");
        std::fs::create_dir_all(&project).unwrap();
        let file = project.join("data.csv");
        std::fs::write(&file, "x\n1\n").unwrap();
        assert!(!own(&file));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "x\n1\n");
    }

    #[test]
    fn a_store_that_cannot_be_opened_is_set_aside_and_made_anew() {
        let dir = std::env::temp_dir().join(format!("frds-anew-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("literature.sqlite");
        std::fs::write(&file, b"not a database").unwrap();
        let opened = crate::own::anew(&file, crate::literature::Kept::open);
        assert!(opened.is_ok());
        let aside: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).filter(|n| n.starts_with("literature.sqlite.damaged-")).collect();
        assert_eq!(aside.len(), 1, "{aside:?}");
        assert_eq!(std::fs::read(dir.join(&aside[0])).unwrap(), b"not a database", "kept as it was");
        drop(opened);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
