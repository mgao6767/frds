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
