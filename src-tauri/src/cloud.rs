//! Files that are only in the cloud.
//!
//! OneDrive, Dropbox, iCloud and Google Drive can leave a placeholder on disk
//! and download the contents when a program reads the file. frds decides from
//! metadata alone, which never triggers a download, and reads the contents of
//! such files only when the user allows it.

use std::fs::Metadata;
use std::path::Path;

use crate::error::{Error, Result};
use crate::settings::CloudFiles;

// Windows file attributes set on cloud placeholders.
const FILE_ATTRIBUTE_OFFLINE: u32 = 0x0000_1000;
const FILE_ATTRIBUTE_RECALL_ON_OPEN: u32 = 0x0004_0000;
const FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS: u32 = 0x0040_0000;

/// Whether Windows file attributes mark a file whose contents are not on disk.
pub fn attributes_online_only(attrs: u32) -> bool {
    attrs & (FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_OFFLINE) != 0
}

/// macOS marks files whose contents have been evicted as "dataless".
#[cfg(target_os = "macos")]
const SF_DATALESS: u32 = 0x4000_0000;

/// From metadata already read, e.g. while listing a directory.
pub fn metadata_online_only(meta: &Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        attributes_online_only(meta.file_attributes())
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::macos::fs::MetadataExt;
        meta.st_flags() & SF_DATALESS != 0
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = meta;
        false
    }
}

/// Whether a file's contents are only in the cloud, without opening it.
pub fn is_online_only(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        // GetFileAttributesW reads the directory entry; it does not open the file.
        let attrs = unsafe { windows_sys::Win32::Storage::FileSystem::GetFileAttributesW(wide.as_ptr()) };
        attrs != u32::MAX && attributes_online_only(attrs)
    }
    #[cfg(not(windows))]
    {
        icloud_stub(path).is_some() || std::fs::symlink_metadata(path).is_ok_and(|m| metadata_online_only(&m))
    }
}

/// iCloud keeps a stub named `.report.pdf.icloud` for `report.pdf` until it
/// is downloaded. Returns the real file name.
pub fn icloud_stub(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let inner = name.strip_prefix('.')?.strip_suffix(".icloud")?;
    (!inner.is_empty()).then(|| inner.to_string())
}

/// The one gate every read of file contents goes through.
///
/// `allow` is true when the user has just agreed to download this file.
pub fn check_read(path: &Path, policy: CloudFiles, allow: bool) -> Result<()> {
    if !is_online_only(path) {
        return Ok(());
    }
    match policy {
        CloudFiles::Open => Ok(()),
        CloudFiles::Ask if allow => Ok(()),
        _ => Err(Error::CloudOnly(path.display().to_string())),
    }
}

/// The files a SQL query names in quoted strings, such as `'raw/x.csv'` or
/// `'clean/*.parquet'`, matched against `files` (every file the index knows)
/// and, for plain paths, the disk. Relative names are tried in each folder.
pub fn files_named_in_query(sql: &str, folders: &[String], files: &[String]) -> Vec<String> {
    let norm = |p: &str| p.replace('\\', "/").to_lowercase();
    let literal = regex::Regex::new(r"'((?:[^']|'')*)'").unwrap();
    let indexed: Vec<(String, &String)> = files.iter().map(|f| (norm(f), f)).collect();
    let mut out = Vec::new();
    for m in literal.captures_iter(sql) {
        let lit = m[1].replace("''", "'");
        if lit.is_empty() {
            continue;
        }
        let rel = lit.replace('\\', "/");
        let rel = rel.trim_start_matches("./");
        let absolute = rel.starts_with('/') || rel.as_bytes().get(1) == Some(&b':');
        let candidates: Vec<String> = if absolute {
            vec![rel.to_string()]
        } else {
            folders.iter().map(|f| format!("{}/{}", f.replace('\\', "/").trim_end_matches('/'), rel)).collect()
        };
        for c in candidates {
            if c.contains(['*', '?', '[']) {
                let Ok(re) = regex::Regex::new(&format!("^{}$", glob_to_regex(&c.to_lowercase()))) else { continue };
                out.extend(indexed.iter().filter(|(n, _)| re.is_match(n)).map(|(_, f)| (*f).clone()));
            } else {
                let key = norm(&c);
                match indexed.iter().find(|(n, _)| *n == key) {
                    Some((_, f)) => out.push((*f).clone()),
                    None if Path::new(&c).is_file() => out.push(c),
                    None => {}
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

fn glob_to_regex(glob: &str) -> String {
    let mut re = String::new();
    let mut chars = glob.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            // `**/` is any number of folders, including none, as in DuckDB.
            '*' if chars.peek() == Some(&'*') => {
                chars.next();
                if chars.peek() == Some(&'/') {
                    chars.next();
                    re.push_str("(?:.*/)?");
                } else {
                    re.push_str(".*");
                }
            }
            '*' => re.push_str("[^/]*"),
            '?' => re.push_str("[^/]"),
            '[' | ']' => re.push(c),
            c => re.push_str(&regex::escape(&c.to_string())),
        }
    }
    re
}

/// Refuse a query that would read a file that is only in the cloud, unless
/// downloading such files is allowed outright.
pub fn check_query(sql: &str, folders: &[String], files: &[String], policy: CloudFiles) -> Result<()> {
    if policy == CloudFiles::Open {
        return Ok(());
    }
    match files_named_in_query(sql, folders, files).into_iter().find(|f| is_online_only(Path::new(f))) {
        Some(f) => Err(Error::CloudOnly(f)),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attribute_bits() {
        assert!(attributes_online_only(0x0040_0000 | 0x20)); // OneDrive "online-only"
        assert!(attributes_online_only(0x0004_0000));
        assert!(attributes_online_only(0x1000));
        assert!(!attributes_online_only(0x20 | 0x0008_0000)); // archive, pinned (always keep on device)
    }

    #[test]
    fn icloud_stub_names() {
        assert_eq!(icloud_stub(Path::new("/x/.report.pdf.icloud")).as_deref(), Some("report.pdf"));
        assert_eq!(icloud_stub(Path::new("/x/report.pdf")), None);
        assert_eq!(icloud_stub(Path::new("/x/.icloud")), None);
    }

    /// A file marked OFFLINE behaves like a cloud placeholder.
    #[cfg(windows)]
    #[test]
    fn offline_files_are_gated() {
        use std::os::windows::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("a.csv");
        std::fs::write(&f, "x\n1\n").unwrap();
        assert!(!is_online_only(&f));
        assert!(check_read(&f, CloudFiles::Ask, false).is_ok());
        let wide: Vec<u16> = f.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        unsafe { windows_sys::Win32::Storage::FileSystem::SetFileAttributesW(wide.as_ptr(), 0x20 | FILE_ATTRIBUTE_OFFLINE) };
        assert!(is_online_only(&f));
        assert!(metadata_online_only(&std::fs::symlink_metadata(&f).unwrap()));
        assert!(matches!(check_read(&f, CloudFiles::Ask, false), Err(Error::CloudOnly(_))));
        assert!(check_read(&f, CloudFiles::Ask, true).is_ok());
        assert!(check_read(&f, CloudFiles::Never, true).is_err());
        assert!(check_read(&f, CloudFiles::Open, false).is_ok());
        unsafe { windows_sys::Win32::Storage::FileSystem::SetFileAttributesW(wide.as_ptr(), 0x20) };
    }

    #[test]
    fn finds_the_files_a_query_names() {
        let folders = vec!["C:/p/a".to_string(), r"D:\q".to_string()];
        let files: Vec<String> = ["C:/p/a/raw/x.csv", "C:/p/a/raw/y.parquet", "C:/p/a/clean/z.parquet", r"D:\q\lookup.csv"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let got = |sql: &str| files_named_in_query(sql, &folders, &files);
        assert_eq!(got("SELECT * FROM 'raw/x.csv'"), ["C:/p/a/raw/x.csv"]);
        assert_eq!(got(r"SELECT * FROM 'RAW\X.CSV'"), ["C:/p/a/raw/x.csv"]);
        assert_eq!(got("SELECT * FROM '**/*.parquet'"), ["C:/p/a/clean/z.parquet", "C:/p/a/raw/y.parquet"]);
        assert_eq!(got("SELECT * FROM '**/lookup.csv'"), [r"D:\q\lookup.csv"], "** also matches no folder");
        assert_eq!(got("SELECT * FROM read_csv('lookup.csv') WHERE s = 'it''s'"), [r"D:\q\lookup.csv"]);
        assert!(got("SELECT 'hello' AS x").is_empty());
    }

    #[test]
    fn a_query_may_not_read_a_cloud_file() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("c.csv");
        std::fs::write(&f, "x\n1\n").unwrap();
        let folders = vec![dir.path().to_string_lossy().into_owned()];
        let files = vec![f.to_string_lossy().into_owned()];
        assert!(check_query("SELECT * FROM 'c.csv'", &folders, &files, CloudFiles::Ask).is_ok());
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = f.as_os_str().encode_wide().chain([0]).collect();
            unsafe { windows_sys::Win32::Storage::FileSystem::SetFileAttributesW(wide.as_ptr(), FILE_ATTRIBUTE_OFFLINE) };
            for policy in [CloudFiles::Ask, CloudFiles::Never] {
                let e = check_query("SELECT * FROM '*.csv'", &folders, &files, policy).unwrap_err();
                assert!(e.to_string().starts_with("cloud-only:"));
            }
            assert!(check_query("SELECT * FROM 'c.csv'", &folders, &files, CloudFiles::Open).is_ok());
            unsafe { windows_sys::Win32::Storage::FileSystem::SetFileAttributesW(wide.as_ptr(), 0x80) };
        }
    }
}
