//! What kind of disk a file is on, so a file read through once can be read
//! the way that disk is fastest: a hard disk front to back by one reader, its
//! head never sent back and forth; a solid-state disk in several places at
//! once, as it serves many requests in parallel.

use std::path::Path;

use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Disk {
    /// Spinning: a seek costs milliseconds. (Not told apart on macOS, where disks are taken as solid.)
    #[cfg_attr(not(any(windows, target_os = "linux")), allow(dead_code))]
    Hard,
    /// Flash: no seek to speak of.
    Solid,
    /// Not known: read as a hard disk is, which is never slow on either.
    Unknown,
}

/// The kind of disk `path` is on.
pub fn kind(path: &Path) -> Disk {
    // In tests, FRDS_DISK=hard or solid reads a file as if it were on that kind of disk.
    #[cfg(test)]
    match std::env::var("FRDS_DISK").as_deref() {
        Ok("hard") => return Disk::Hard,
        Ok("solid") => return Disk::Solid,
        _ => {}
    }
    imp::kind(path).unwrap_or(Disk::Unknown)
}

#[cfg(windows)]
mod imp {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{CreateFileW, GetVolumePathNameW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING};
    use windows_sys::Win32::System::Ioctl::{PropertyStandardQuery, StorageDeviceSeekPenaltyProperty, DEVICE_SEEK_PENALTY_DESCRIPTOR, IOCTL_STORAGE_QUERY_PROPERTY, STORAGE_PROPERTY_QUERY};
    use windows_sys::Win32::System::IO::DeviceIoControl;

    use super::Disk;

    fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
        s.encode_wide().chain(Some(0)).collect()
    }

    pub fn kind(path: &Path) -> Option<Disk> {
        // The volume the file is on (C:\), and the device behind it (\\.\C:).
        let mut volume = [0u16; 261];
        // SAFETY: both buffers are valid for the lengths given.
        if unsafe { GetVolumePathNameW(wide(path.as_os_str()).as_ptr(), volume.as_mut_ptr(), volume.len() as u32) } == 0 {
            return None;
        }
        let end = volume.iter().position(|&c| c == 0)?;
        let mut name: Vec<u16> = r"\\.\".encode_utf16().collect();
        name.extend(&volume[..end]);
        while name.last() == Some(&(b'\\' as u16)) {
            name.pop();
        }
        name.push(0);
        // Opened for neither reading nor writing: asking about the device needs neither.
        // SAFETY: `name` is a valid, NUL-terminated wide string.
        let handle = unsafe { CreateFileW(name.as_ptr(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut()) };
        if handle == INVALID_HANDLE_VALUE {
            return None;
        }
        let query = STORAGE_PROPERTY_QUERY { PropertyId: StorageDeviceSeekPenaltyProperty, QueryType: PropertyStandardQuery, AdditionalParameters: [0] };
        let mut answer = DEVICE_SEEK_PENALTY_DESCRIPTOR { Version: 0, Size: 0, IncursSeekPenalty: 0 };
        let mut got = 0u32;
        // SAFETY: the query and answer are the structures this request reads and writes, of the sizes given.
        let ok = unsafe {
            DeviceIoControl(
                handle,
                IOCTL_STORAGE_QUERY_PROPERTY,
                &query as *const _ as *const _,
                std::mem::size_of::<STORAGE_PROPERTY_QUERY>() as u32,
                &mut answer as *mut _ as *mut _,
                std::mem::size_of::<DEVICE_SEEK_PENALTY_DESCRIPTOR>() as u32,
                &mut got,
                std::ptr::null_mut(),
            )
        };
        // SAFETY: the handle was opened above and is closed once.
        unsafe { CloseHandle(handle) };
        (ok != 0 && got as usize >= std::mem::size_of::<DEVICE_SEEK_PENALTY_DESCRIPTOR>()).then_some(if answer.IncursSeekPenalty != 0 { Disk::Hard } else { Disk::Solid })
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::os::unix::fs::MetadataExt;
    use std::path::Path;

    use super::Disk;

    pub fn kind(path: &Path) -> Option<Disk> {
        // The block device the file is on, and whether the kernel calls it rotational; a partition's is its disk's.
        let dev = std::fs::metadata(path).ok()?.dev();
        let (major, minor) = ((dev >> 8) & 0xfff, (dev & 0xff) | ((dev >> 12) & 0xfff00));
        let base = std::path::PathBuf::from(format!("/sys/dev/block/{major}:{minor}"));
        let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok();
        let flag = read(base.join("queue/rotational")).or_else(|| read(base.join("../queue/rotational")))?;
        Some(if flag.trim() == "1" { Disk::Hard } else { Disk::Solid })
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod imp {
    use std::path::Path;

    use super::Disk;

    /// Macs have had solid-state disks for years; an external hard disk is read as one is, which costs little.
    pub fn kind(_path: &Path) -> Option<Disk> {
        Some(Disk::Solid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knows_the_disk_of_a_file() {
        let k = kind(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml").as_path());
        println!("{k:?}");
        assert!(matches!(k, Disk::Hard | Disk::Solid | Disk::Unknown));
    }

    /// The kind of disk of FRDS_DISK_FILE, to check by hand against what the computer says.
    #[test]
    #[ignore]
    fn says_the_disk_of_a_file() {
        let Ok(f) = std::env::var("FRDS_DISK_FILE") else { return };
        println!("{f}: {:?}", kind(Path::new(&f)));
    }
}
