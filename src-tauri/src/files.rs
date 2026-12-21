//! Directory listing and plain-text previews.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::Serialize;

use crate::engine::Format;
use crate::error::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Dir,
    Data,
    Code,
    Paper,
    Text,
    Other,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Entry {
    pub name: String,
    pub path: String,
    pub kind: Kind,
    /// Whether rows can be previewed, not just variables.
    pub previewable: bool,
    pub size: u64,
    /// Seconds since the Unix epoch.
    pub modified: Option<u64>,
    /// Lower-case extension without the dot.
    pub ext: String,
    /// The contents are only in the cloud (OneDrive, Dropbox, iCloud...).
    pub cloud: bool,
}

const CODE_EXTS: &[&str] = &["do", "tex", "ado", "py", "r", "sql", "ipynb", "qmd", "rmd", "jl", "sas", "m", "sh", "ps1"];
const TEXT_EXTS: &[&str] = &["txt", "json", "geojson", "md", "log", "smcl", "bib", "yaml", "yml", "toml", "ini", "cfg", "xml", "html"];

/// A file's kind from its name alone, without touching the disk.
pub fn kind_of_name(path: &Path) -> Kind {
    if crate::meta::is_dataset(path) {
        return Kind::Data;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "pdf" {
        Kind::Paper
    } else if CODE_EXTS.contains(&ext.as_str()) {
        Kind::Code
    } else if TEXT_EXTS.contains(&ext.as_str()) {
        Kind::Text
    } else {
        Kind::Other
    }
}

fn is_hidden(name: &str, show_hidden: bool) -> bool {
    if show_hidden {
        return name == ".git" || name == "node_modules" || name == "__pycache__";
    }
    name.starts_with('.') || name == "__pycache__" || name == "node_modules"
}

/// The entries of one directory: folders first, then files, each sorted by name.
pub fn list_dir(dir: &Path, show_hidden: bool) -> Result<Vec<Entry>> {
    let mut entries = Vec::new();
    for item in crate::cloud::read_dir(dir)? {
        let Ok(item) = item else { continue };
        let raw = item.file_name().to_string_lossy().into_owned();
        // iCloud shows a file that is not downloaded as `.name.icloud`.
        let (name, path, stub) = match crate::cloud::icloud_stub(&item.path()) {
            Some(real) => (real.clone(), item.path().with_file_name(real), true),
            None => (raw, item.path(), false),
        };
        if !stub && is_hidden(&name, show_hidden) {
            continue;
        }
        // Metadata from the directory listing; the file is not opened.
        let meta = item.metadata().ok();
        let is_dir = item.file_type().is_ok_and(|t| t.is_dir());
        entries.push(Entry {
            kind: if is_dir { Kind::Dir } else { kind_of_name(&path) },
            ext: if is_dir { String::new() } else { path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase() },
            cloud: stub || meta.as_ref().is_some_and(|m| crate::cloud::entry_online_only(&path, m)),
            previewable: Format::from_path(&path).is_some() || crate::rows::loadable(&path).is_some(),
            size: meta.as_ref().map(|m| m.len()).unwrap_or(0),
            modified: meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs()),
            path: path.to_string_lossy().into_owned(),
            name,
        });
    }
    entries.sort_by(|a, b| {
        (a.kind != Kind::Dir)
            .cmp(&(b.kind != Kind::Dir))
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    Ok(entries)
}

/// The nearest folder at or above `dir` that marks a project root: a git
/// repository, an RStudio project, or a `.here` file. The home folder and
/// anything above it never count, so a dotfiles repository is not mistaken
/// for a project.
pub fn project_root(dir: &Path) -> Option<&Path> {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from);
    let stop = |d: &Path| d.parent().is_none() || home.as_deref().is_some_and(|h| h.starts_with(d));
    dir.ancestors().take_while(|d| !stop(d)).find(|d| {
        d.join(".git").exists()
            || d.join(".here").exists()
            || crate::cloud::read_dir(d).is_ok_and(|mut it| {
                it.any(|e| e.is_ok_and(|e| e.path().extension().is_some_and(|x| x.eq_ignore_ascii_case("Rproj"))))
            })
    })
}

/// Remove the `\\?\` prefix that `canonicalize` adds on Windows.
pub fn strip_verbatim(path: PathBuf) -> PathBuf {
    let s = path.to_string_lossy();
    match s.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with(r"UNC\") => PathBuf::from(rest),
        _ => path,
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TextPreview {
    pub text: String,
    pub truncated: bool,
}

/// The first `max_bytes` of a file as text.
pub fn read_text(path: &Path, max_bytes: usize) -> Result<TextPreview> {
    // Notebooks are shown as their code, the text that links point into; one that cannot be read
    // as a notebook (cut short, or with a merge's conflict marks) is shown as the text it is.
    let notebook = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("ipynb"))
        .then(|| std::fs::read(path).ok().and_then(|b| crate::links::notebook_cells(&String::from_utf8_lossy(&b))))
        .flatten();
    if let Some(mut code) = notebook {
        let truncated = code.len() > max_bytes;
        if truncated {
            let mut end = max_bytes;
            while !code.is_char_boundary(end) {
                end -= 1;
            }
            code.truncate(end);
        }
        return Ok(TextPreview { text: code, truncated });
    }
    let mut buf = Vec::with_capacity(max_bytes.min(1 << 20));
    let file = std::fs::File::open(path)?;
    file.take(max_bytes as u64 + 1).read_to_end(&mut buf)?;
    let truncated = buf.len() > max_bytes;
    buf.truncate(max_bytes);
    Ok(TextPreview { text: String::from_utf8_lossy(&buf).into_owned(), truncated })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The files frds offers to open (under "Open with"): the same in the Windows installers (per user and for every
    /// user) and in the list macOS and Linux take, each a file frds opens as data, code or text, none made frds's by
    /// default on Windows.
    #[test]
    fn open_with_lists_agree_and_name_files_frds_opens() {
        use std::collections::BTreeSet;
        let nsis = include_str!("../installer/hooks.nsh");
        let line = nsis.lines().find_map(|l| l.strip_prefix("; FRDS_OPEN_WITH_EXTS: ")).expect("the list in hooks.nsh");
        let per_user: BTreeSet<String> = line.split_whitespace().map(str::to_string).collect();
        let used: BTreeSet<String> = nsis.lines().filter_map(|l| l.trim().strip_prefix("!insertmacro FRDS_OPEN_WITH \"")).map(|e| e.trim_end_matches('"').to_string()).collect();
        assert_eq!(used, per_user, "every extension listed is registered");
        let wix = include_str!("../installer/context-menu.wxs");
        let every_user: BTreeSet<String> =
            wix.lines().filter_map(|l| l.split("Software\\Classes\\.").nth(1)).filter_map(|r| r.split("\\OpenWithProgids").next()).map(str::to_string).collect();
        assert_eq!(every_user, per_user, "the MSI offers the same files");
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let elsewhere: BTreeSet<String> = conf["bundle"]["fileAssociations"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|a| a["ext"].as_array().unwrap().iter().map(|e| e.as_str().unwrap().to_string()))
            .collect();
        assert_eq!(elsewhere, per_user, "macOS and Linux offer the same files");
        assert!(conf["bundle"]["fileAssociations"].as_array().unwrap().iter().all(|a| a["rank"] == "Alternate"), "never frds's by default");
        let windows: serde_json::Value = serde_json::from_str(include_str!("../tauri.windows.conf.json")).unwrap();
        assert!(windows["bundle"]["fileAssociations"].is_null(), "on Windows the installers' own hooks register, never as the default");
        for ext in &per_user {
            let kind = kind_of_name(Path::new(&format!("x.{ext}")));
            assert!(matches!(kind, Kind::Data | Kind::Code | Kind::Text), ".{ext} is a file frds opens");
        }
        // Made frds's only when the person ticks the box, and only data: never a workbook, a notebook, a script.
        let line = nsis.lines().find_map(|l| l.strip_prefix("; FRDS_DEFAULT_EXTS: ")).expect("the defaults in hooks.nsh");
        let defaults: BTreeSet<String> = line.split_whitespace().map(str::to_string).collect();
        let made: BTreeSet<String> = nsis.lines().filter_map(|l| l.trim().strip_prefix("!insertmacro FRDS_MAKE_DEFAULT \"")).map(|e| e.trim_end_matches('"').to_string()).collect();
        assert_eq!(made, defaults);
        for ext in &defaults {
            assert!(per_user.contains(ext), ".{ext} is offered under Open with too");
            assert_eq!(kind_of_name(Path::new(&format!("x.{ext}"))), Kind::Data, ".{ext} is data");
            assert!(!["xlsx", "xls", "xlsm", "xlsb", "ods"].contains(&ext.as_str()), "workbooks stay with their program");
        }
        assert!(nsis.contains("${If} $FrdsDefault == ${BST_CHECKED}"), "only when asked");
        assert!(nsis.contains("${NSD_SetState} $FrdsDefaultBox ${BST_UNCHECKED}"), "the box starts unticked");
    }

    #[test]
    fn lists_folders_first_and_skips_hidden() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("b.csv"), "x\n1\n").unwrap();
        std::fs::write(dir.path().join("a.do"), "use b.dta").unwrap();
        std::fs::write(dir.path().join(".hidden"), "").unwrap();
        std::fs::create_dir(dir.path().join("z_raw")).unwrap();
        let entries = list_dir(dir.path(), false).unwrap();
        let names: Vec<_> = entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["z_raw", "a.do", "b.csv"]);
        assert_eq!(entries[0].kind, Kind::Dir);
        assert_eq!(entries[1].kind, Kind::Code);
        assert_eq!(entries[2].kind, Kind::Data);
    }

    #[test]
    fn truncates_long_text() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log.txt");
        std::fs::write(&path, "abcdef").unwrap();
        let p = read_text(&path, 4).unwrap();
        assert_eq!(p.text, "abcd");
        assert!(p.truncated);
        assert!(!read_text(&path, 10).unwrap().truncated);
    }
}

/// File types frds hands to the program the system uses for them: data,
/// documents and images, whose default program shows them. Anything else
/// may be a program, a script, or a type whose program runs code or reaches
/// the network when it opens one (`.msc`, `.chm`, `.RData`, `.html`...), so
/// it is refused. Mirrored in `src/shell/menus.ts`.
const OPENS: &[&str] = &[
    // Data
    "csv", "tsv", "tab", "txt", "dat", "parquet", "feather", "arrow", "arrows", "json", "dta", "sav", "por", "sas7bdat", "xpt",
    "xlsx", "xls", "ods",
    // Documents
    "pdf", "docx", "doc", "pptx", "ppt", "odt", "rtf", "md", "tex", "bib", "log",
    // Images
    "png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff", "webp", "eps",
];

/// Whether frds may hand a file to the system's default program for it.
pub fn may_open(path: &Path) -> bool {
    path.is_file()
        && path.extension().and_then(|e| e.to_str()).is_some_and(|e| OPENS.contains(&e.to_ascii_lowercase().as_str()))
}

/// In the background (tests, crate::background), what would go to another program is written to
/// `handoffs.jsonl` in the data folder instead, and nothing is opened. True when so.
fn noted(kind: &str, target: &std::ffi::OsStr) -> bool {
    if !crate::background() {
        return false;
    }
    if let Some(dir) = std::env::var_os("FRDS_DATA_DIR").and_then(|d| std::path::absolute(PathBuf::from(d)).ok()) {
        use std::io::Write;
        let line = serde_json::json!({"kind": kind, "target": target.to_string_lossy()}).to_string() + "\n";
        let _ = crate::own::append(dir.join("handoffs.jsonl")).and_then(|mut f| f.write_all(line.as_bytes()));
    }
    true
}

/// Show a file selected in the system's file manager.
pub fn reveal(path: &Path) -> Result<()> {
    if noted("reveal", path.as_os_str()) {
        return Ok(());
    }
    #[cfg(windows)]
    if !select_in_folder(path) {
        // Its folder opened, when the file cannot be picked out in it.
        shell_open(path.parent().unwrap_or(path).as_os_str())?;
    }
    #[cfg(target_os = "macos")]
    std::process::Command::new("open").arg("-R").arg(path).spawn()?;
    #[cfg(all(unix, not(target_os = "macos")))]
    std::process::Command::new("xdg-open").arg(path.parent().unwrap_or(path)).spawn()?;
    Ok(())
}

/// Opens a file's folder with the file selected, by asking the Windows shell to (SHOpenFolderAndSelectItems), as
/// any program's "Show in folder" does: no explorer.exe started by hand, which Windows Security can take for
/// malware. False when the shell cannot.
#[cfg(windows)]
fn select_in_folder(path: &Path) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED};
    use windows_sys::Win32::UI::Shell::{ILFree, SHOpenFolderAndSelectItems, SHParseDisplayName};
    // The shell wants a plain path: no `\\?\` prefix, backslashes only.
    let plain = strip_verbatim(path.to_path_buf());
    let wide: Vec<u16> = plain.as_os_str().encode_wide().map(|c| if c == b'/' as u16 { b'\\' as u16 } else { c }).chain(std::iter::once(0)).collect();
    // SAFETY: the path is NUL-terminated and outlives the calls; the item list the shell gives is freed with
    // ILFree; COM is left as this thread had it (uninitialised again only if this call initialised it).
    unsafe {
        let com = CoInitializeEx(std::ptr::null(), COINIT_APARTMENTTHREADED as u32);
        let mut item = std::ptr::null_mut();
        let mut shown = false;
        if SHParseDisplayName(wide.as_ptr(), std::ptr::null_mut(), &mut item, 0, std::ptr::null_mut()) >= 0 && !item.is_null() {
            shown = SHOpenFolderAndSelectItems(item, 0, std::ptr::null(), 0) >= 0;
            ILFree(item);
        }
        if com >= 0 {
            CoUninitialize();
        }
        shown
    }
}

/// Open a document in the program the system uses for its type.
pub fn open_default(path: &Path) -> Result<()> {
    if noted("open", path.as_os_str()) {
        return Ok(());
    }
    #[cfg(windows)]
    shell_open(path.as_os_str())?;
    #[cfg(target_os = "macos")]
    std::process::Command::new("open").arg(path).spawn()?;
    #[cfg(all(unix, not(target_os = "macos")))]
    std::process::Command::new("xdg-open").arg(path).spawn()?;
    Ok(())
}

/// Opens a document or a web address the way Windows does for any program:
/// ShellExecute's "open", not a second process started by hand. (Starting
/// explorer.exe with a web address looks like malware to Windows Security.)
#[cfg(windows)]
fn shell_open(target: &std::ffi::OsStr) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
    let wide = |s: &std::ffi::OsStr| s.encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let (verb, file) = (wide(std::ffi::OsStr::new("open")), wide(target));
    // SAFETY: both strings are NUL-terminated and outlive the call; the
    // other arguments may be null.
    let r = unsafe { ShellExecuteW(std::ptr::null_mut(), verb.as_ptr(), file.as_ptr(), std::ptr::null(), std::ptr::null(), SW_SHOWNORMAL) };
    // Values above 32 mean success.
    if r as usize > 32 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().into())
    }
}

/// Hand a web address to the system's browser. Only for addresses frds makes itself
/// (its own download page): never one read from a file or the network.
pub fn open_web(url: &str) -> Result<()> {
    if noted("web", std::ffi::OsStr::new(url)) {
        return Ok(());
    }
    #[cfg(windows)]
    shell_open(std::ffi::OsStr::new(url))?;
    #[cfg(target_os = "macos")]
    std::process::Command::new("open").arg(url).spawn()?;
    #[cfg(all(unix, not(target_os = "macos")))]
    std::process::Command::new("xdg-open").arg(url).spawn()?;
    Ok(())
}

#[cfg(test)]
mod run_tests {
    use super::*;

    #[test]
    fn only_documents_are_opened() {
        let dir = tempfile::tempdir().unwrap();
        let ok = |f: &str| {
            let p = dir.path().join(f);
            std::fs::write(&p, "x").unwrap();
            may_open(&p)
        };
        for f in ["a.exe", "b.PY", "c.bat", "d.ps1", "e.lnk", "f.sh", "Makefile", "g.do", "h.R", "i.msc", "j.chm", "k.RData", "l.html", "m.svg", "n.settingcontent-ms", "o.frdsprobe"] {
            assert!(!ok(f), "{f}");
        }
        for f in ["a.csv", "b.dta", "c.pdf", "d.XLSX", "e.md", "f.tex", "g.png"] {
            assert!(ok(f), "{f}");
        }
        assert!(!may_open(dir.path()));
    }
}
