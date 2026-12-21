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
#[cfg(any(windows, test))]
const FILE_ATTRIBUTE_OFFLINE: u32 = 0x0000_1000;
#[cfg(any(windows, test))]
const FILE_ATTRIBUTE_RECALL_ON_OPEN: u32 = 0x0004_0000;
#[cfg(any(windows, test))]
const FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS: u32 = 0x0040_0000;

/// Whether Windows file attributes mark a file whose contents are not on disk.
#[cfg(any(windows, test))]
pub fn attributes_online_only(attrs: u32) -> bool {
    attrs & (FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_OFFLINE) != 0
}

/// macOS marks files whose contents have been evicted as "dataless" (File Provider: Dropbox and OneDrive in
/// ~/Library/CloudStorage, iCloud Drive).
#[cfg(target_os = "macos")]
const SF_DATALESS: u32 = 0x4000_0000;
/// macOS's transparently compressed files keep their data out of the file's blocks; they are on disk.
#[cfg(target_os = "macos")]
const UF_COMPRESSED: u32 = 0x0000_0020;

/// A placeholder: a size, but no blocks on disk. Dropbox's online-only files outside File Provider (a
/// ~/Dropbox folder) are such, as are the files of cloud drives mounted with FUSE.
#[cfg(any(unix, test))]
pub fn placeholder(size: u64, blocks: u64) -> bool {
    size > 0 && blocks == 0
}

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
        let flags = meta.st_flags();
        meta.is_file() && (flags & SF_DATALESS != 0 || (flags & UF_COMPRESSED == 0 && placeholder(meta.st_size(), meta.st_blocks())))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        use std::os::unix::fs::MetadataExt;
        meta.is_file() && placeholder(meta.size(), meta.blocks())
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = meta;
        false
    }
}

/// Dropbox's own online-only files, where its older sync keeps them (a ~/Dropbox folder, not File Provider's
/// ~/Library/CloudStorage): an empty file with the extended attribute `com.dropbox.placeholder`, its contents
/// only in Dropbox. The attribute is read from the file's entry; the file is not opened, so nothing is fetched.
#[cfg(target_os = "macos")]
pub fn dropbox_placeholder(path: &Path) -> bool {
    use std::os::raw::{c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        fn getxattr(path: *const c_char, name: *const c_char, value: *mut c_void, size: usize, position: u32, options: c_int) -> isize;
    }
    const XATTR_NOFOLLOW: c_int = 0x0001;
    let Ok(file) = std::ffi::CString::new(path.as_os_str().as_bytes()) else { return false };
    // SAFETY: two NUL-terminated strings that outlive the call; a null buffer of size 0 asks only whether the
    // attribute is there (and its size), writing nothing.
    unsafe { getxattr(file.as_ptr(), c"com.dropbox.placeholder".as_ptr(), std::ptr::null_mut(), 0, 0, XATTR_NOFOLLOW) >= 0 }
}

/// A file listed in a folder (its path and the metadata the listing gave) is only in the cloud. Dropbox's own
/// placeholders are empty files, so only an empty file's attributes are read.
pub fn entry_online_only(path: &Path, meta: &Metadata) -> bool {
    if metadata_online_only(meta) {
        return true;
    }
    #[cfg(target_os = "macos")]
    {
        meta.is_file() && meta.len() == 0 && dropbox_placeholder(path)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        false
    }
}

/// macOS fetches a cloud-only ("dataless") file whenever a program reads it, so a read that missed the gate
/// would download the file quietly, after which it looks like any other. Apple's way out (TN3150) is an I/O
/// policy: with it off, such a read fails with EDEADLK instead. frds turns it off for the whole process at start,
/// and on again only on the thread doing what the user agreed to (see `fetching`). A thread's setting overrides
/// the process's.
#[cfg(target_os = "macos")]
mod policy {
    use std::os::raw::c_int;
    const IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES: c_int = 3;
    pub const SCOPE_PROCESS: c_int = 0;
    pub const SCOPE_THREAD: c_int = 1;
    pub const OFF: c_int = 1;
    pub const ON: c_int = 2;
    extern "C" {
        fn setiopolicy_np(iotype: c_int, scope: c_int, policy: c_int) -> c_int;
        fn getiopolicy_np(iotype: c_int, scope: c_int) -> c_int;
    }
    pub fn set(scope: c_int, policy: c_int) -> bool {
        // SAFETY: a system call taking three integers; it reads and writes no memory of ours.
        unsafe { setiopolicy_np(IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES, scope, policy) == 0 }
    }
    pub fn get(scope: c_int) -> c_int {
        // SAFETY: as above.
        unsafe { getiopolicy_np(IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES, scope) }
    }
}

/// At start: no read anywhere in frds downloads a cloud-only file unless the user agreed to it.
pub fn hold_downloads() {
    #[cfg(target_os = "macos")]
    policy::set(policy::SCOPE_PROCESS, policy::OFF);
}

/// Runs `f` with downloading by reading allowed on this thread: for a file the user agreed to download, and for
/// listing a folder (which fetches its names, not the contents of its files).
pub fn fetching<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(target_os = "macos")]
    {
        let was = policy::get(policy::SCOPE_THREAD);
        policy::set(policy::SCOPE_THREAD, policy::ON);
        let out = f();
        // A thread's earlier setting (usually "as the process") comes back.
        if was >= 0 {
            policy::set(policy::SCOPE_THREAD, was);
        }
        out
    }
    #[cfg(not(target_os = "macos"))]
    f()
}

/// A folder's entries, listed even where the cloud keeps only the folder's name (macOS lists such a folder by
/// fetching its names).
/// Used as `std::fs::read_dir` is.
pub fn read_dir(dir: impl AsRef<Path>) -> std::io::Result<std::vec::IntoIter<std::io::Result<std::fs::DirEntry>>> {
    fetching(|| std::fs::read_dir(dir).map(|r| r.collect::<Vec<_>>().into_iter()))
}

/// Whether an error is a read held back because the file is only in the cloud (see `policy`).
pub fn is_held_back(e: &std::io::Error) -> bool {
    #[cfg(target_os = "macos")]
    {
        e.raw_os_error() == Some(11) // EDEADLK on macOS
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = e;
        false
    }
}

/// Reads a file through to its end, so that every part of it is on disk.
fn read_through(path: &Path) -> std::io::Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    while f.read(&mut buf)? > 0 {}
    Ok(())
}

/// macOS: the file read inside a coordinated read (NSFileCoordinator), which is how a program asks the app
/// keeping a file for it. Dropbox's older sync (a ~/Dropbox folder) downloads an online-only file only when asked
/// so, a plain read finding the empty placeholder; File Provider apps (OneDrive, Dropbox in
/// ~/Library/CloudStorage, iCloud Drive) bring the whole file down before the read too.
#[cfg(target_os = "macos")]
fn coordinated_read(path: &Path) -> std::io::Result<()> {
    // frds's worker threads have no autorelease pool of their own: Foundation's passing objects are let go here.
    objc2::rc::autoreleasepool(|_| coordinated_read_in_pool(path))
}

#[cfg(target_os = "macos")]
fn coordinated_read_in_pool(path: &Path) -> std::io::Result<()> {
    use objc2::AllocAnyThread;
    use objc2_foundation::{NSError, NSFileCoordinator, NSFileCoordinatorReadingOptions, NSURL};
    let url = NSURL::from_file_path(path).ok_or_else(|| std::io::Error::other(path.display().to_string()))?;
    let coordinator = NSFileCoordinator::initWithFilePresenter(NSFileCoordinator::alloc(), None);
    let result = std::cell::RefCell::new(None);
    let block = block2::RcBlock::new(|given: std::ptr::NonNull<NSURL>| {
        // SAFETY: the URL Foundation hands the accessor is valid while the block runs.
        let at = unsafe { given.as_ref() }.to_file_path().unwrap_or_else(|| path.to_path_buf());
        *result.borrow_mut() = Some(read_through(&at));
    });
    let mut error: Option<objc2::rc::Retained<NSError>> = None;
    coordinator.coordinateReadingItemAtURL_options_error_byAccessor(&url, NSFileCoordinatorReadingOptions::empty(), Some(&mut error), &block);
    drop(block);
    if let Some(e) = error {
        return Err(std::io::Error::other(e.localizedDescription().to_string()));
    }
    result.into_inner().unwrap_or_else(|| Err(std::io::Error::other(path.display().to_string())))
}

/// Downloads a cloud-only file the user agreed to, so what reads it next (DuckDB's threads among them) finds it
/// on disk. The whole file is read through once, with downloading allowed on this thread: a sync app that
/// fetches only the part a program reads (File Provider's partial fetching, on macOS 14 and later) would
/// otherwise leave the rest in the cloud, and the next read, on a thread where downloading is held back, would
/// fail as if nothing had been fetched. On macOS the read is a coordinated one (see `coordinated_read`); on
/// Windows reading fetches the file by itself.
pub fn download(path: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    let read = fetching(|| coordinated_read(path));
    #[cfg(not(target_os = "macos"))]
    let read = read_through(path);
    if let Err(e) = read {
        // Offline, signed out of the sync app, or the file gone from the cloud: said as the system says it.
        return Err(Error::Other(format!("{}: {e}", crate::t!("cloud.downloadFailed"))));
    }
    // Dropbox's older sync, not running or not fetching: its placeholder is still there, empty or, on APFS, a
    // size with no blocks, which reads as zeros. frds says so rather than show either.
    #[cfg(target_os = "macos")]
    if dropbox_placeholder(path) && std::fs::metadata(path).is_ok_and(|m| m.len() == 0 || placeholder(m.len(), std::os::unix::fs::MetadataExt::blocks(&m))) {
        return Err(Error::Other(crate::t!("cloud.dropboxNotFetched")));
    }
    Ok(())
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
        icloud_stub(path).is_some() || std::fs::symlink_metadata(path).is_ok_and(|m| entry_online_only(path, &m))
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
pub fn check_read(path: &Path, files: CloudFiles, allow: bool) -> Result<()> {
    if !is_online_only(path) {
        return Ok(());
    }
    match files {
        CloudFiles::Open => download(path),
        CloudFiles::Ask if allow => download(path),
        _ => Err(Error::CloudOnly(path.display().to_string())),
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
    fn placeholders_have_a_size_but_no_blocks() {
        assert!(placeholder(1_000_000, 0));
        assert!(!placeholder(1_000_000, 1960));
        assert!(!placeholder(0, 0), "an empty file is on disk");
    }

    /// A file written here has blocks: it is on disk, not a placeholder.
    #[cfg(unix)]
    #[test]
    fn a_file_on_disk_is_not_online_only() {
        let p = std::env::temp_dir().join(format!("frds-cloud-{}.txt", std::process::id()));
        std::fs::write(&p, vec![b'x'; 100_000]).unwrap();
        assert!(!is_online_only(&p));
        let _ = std::fs::remove_file(&p);
    }

    /// macOS: what the user agreed to is fetched on its own thread, and the thread is put back after.
    #[cfg(target_os = "macos")]
    #[test]
    fn fetching_allows_downloads_on_its_thread_alone() {
        std::thread::spawn(|| {
            assert!(policy::set(policy::SCOPE_THREAD, policy::OFF));
            assert_eq!(fetching(|| policy::get(policy::SCOPE_THREAD)), policy::ON);
            assert_eq!(policy::get(policy::SCOPE_THREAD), policy::OFF);
        })
        .join()
        .unwrap();
    }

    /// macOS: Dropbox's own placeholder, an empty file marked with its attribute, is only in the cloud; an empty
    /// file without the mark, or a file with contents, is on disk.
    #[cfg(target_os = "macos")]
    #[test]
    fn dropbox_placeholders_are_online_only() {
        use std::os::raw::{c_char, c_int, c_void};
        use std::os::unix::ffi::OsStrExt;
        extern "C" {
            fn setxattr(path: *const c_char, name: *const c_char, value: *const c_void, size: usize, position: u32, options: c_int) -> c_int;
        }
        let dir = tempfile::tempdir().unwrap();
        let (empty, marked) = (dir.path().join("empty.docx"), dir.path().join("Discussion notes.docx"));
        std::fs::write(&empty, "").unwrap();
        std::fs::write(&marked, "").unwrap();
        let c = std::ffi::CString::new(marked.as_os_str().as_bytes()).unwrap();
        let value = b"made-up placeholder";
        // SAFETY: NUL-terminated strings and a buffer of the size given, all alive for the call.
        assert_eq!(unsafe { setxattr(c.as_ptr(), c"com.dropbox.placeholder".as_ptr(), value.as_ptr().cast(), value.len(), 0, 0) }, 0);
        assert!(!is_online_only(&empty));
        assert!(is_online_only(&marked));
        assert!(entry_online_only(&marked, &std::fs::symlink_metadata(&marked).unwrap()));
        assert!(matches!(check_read(&marked, CloudFiles::Ask, false), Err(Error::CloudOnly(_))));
        assert!(check_read(&marked, CloudFiles::Ask, true).is_err(), "not read as an empty file when Dropbox leaves it in the cloud");
        let listed = crate::files::list_dir(dir.path(), false).unwrap();
        assert!(listed.iter().any(|e| e.name == "Discussion notes.docx" && e.cloud));
        assert!(listed.iter().any(|e| e.name == "empty.docx" && !e.cloud));
    }

    /// macOS: a read held back says the file is in the cloud, calmly.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_read_held_back_says_why() {
        let e = std::io::Error::from_raw_os_error(11);
        assert!(is_held_back(&e));
        assert!(Error::Io(e).to_string().contains("cloud"));
    }

    /// A download reads the file through; one the sync app cannot fetch says so, rather than opening nothing.
    #[test]
    fn a_download_reads_the_whole_file_or_says_why_not() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("big.csv");
        std::fs::write(&f, vec![b'x'; 3 << 20]).unwrap();
        assert!(download(&f).is_ok());
        let err = download(&dir.path().join("gone.csv")).unwrap_err().to_string();
        assert!(err.contains("could not download"), "{err}");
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
}
