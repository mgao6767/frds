//! llama.cpp's server for this platform, fetched only when the user asks for
//! a model on this computer (frds Pro's Literature, stage 2): the release
//! pinned in `runtime.toml`, checked against its published SHA-256 before it
//! is unpacked, kept under the app's local data, removable.

use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{Error, Result};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Asset {
    pub os: String,
    pub arch: String,
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

#[derive(Deserialize)]
struct Pinned {
    release: String,
    asset: Vec<Asset>,
}

fn pinned() -> Pinned {
    toml::from_str(include_str!("../runtime.toml")).expect("runtime.toml")
}

/// The build for this platform, if there is one.
pub fn asset() -> Option<Asset> {
    pinned().asset.into_iter().find(|a| a.os == std::env::consts::OS && a.arch == std::env::consts::ARCH)
}

fn binary() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/// Where the pinned release is kept.
pub fn dir(local: &Path) -> PathBuf {
    local.join("llama").join(pinned().release)
}

fn find(dir: &Path) -> Option<PathBuf> {
    walkdir::WalkDir::new(dir).into_iter().flatten().find(|e| e.file_name() == binary()).map(|e| e.into_path())
}

/// The server, if it has been fetched.
pub fn installed(local: &Path) -> Option<PathBuf> {
    find(&dir(local))
}

pub fn remove(local: &Path) {
    let _ = crate::own::remove_dir_all(local.join("llama"));
}

fn sha256_hex(bytes: &[u8]) -> String {
    ring::digest::digest(&ring::digest::SHA256, bytes).as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

/// Fetch the pinned build, check it and unpack it; `progress(read, total)` hears how far the download is.
pub fn fetch(local: &Path, progress: impl Fn(u64, u64)) -> Result<PathBuf> {
    let a = asset().ok_or_else(|| Error::Other(format!("there is no llama.cpp build for {} {}", std::env::consts::OS, std::env::consts::ARCH)))?;
    fetch_asset(local, &a, progress)
}

fn fetch_asset(local: &Path, a: &Asset, progress: impl Fn(u64, u64)) -> Result<PathBuf> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(1800))).build().into();
    let mut res = agent.get(&a.url).call().map_err(|e| Error::Other(format!("the runtime could not be downloaded: {e}")))?;
    let mut reader = res.body_mut().with_config().limit(a.size + 1).reader();
    let mut bytes = Vec::with_capacity(a.size as usize);
    let mut buf = vec![0; 1 << 16];
    loop {
        let n = reader.read(&mut buf).map_err(|e| Error::Other(format!("the runtime could not be downloaded: {e}")))?;
        if n == 0 {
            break;
        }
        bytes.extend_from_slice(&buf[..n]);
        progress(bytes.len() as u64, a.size);
    }
    install(local, a, &bytes)
}

/// Check what was downloaded and unpack it, replacing any earlier copy.
fn install(local: &Path, a: &Asset, bytes: &[u8]) -> Result<PathBuf> {
    if sha256_hex(bytes) != a.sha256.to_lowercase() {
        return Err(Error::Other("the downloaded runtime did not match its published checksum, so it was not used".into()));
    }
    let to = dir(local);
    let _ = crate::own::remove_dir_all(&to);
    crate::own::create_dir_all(&to)?;
    if a.url.ends_with(".zip") {
        let mut z = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|e| Error::Other(e.to_string()))?;
        z.extract(crate::own::check(&to)?).map_err(|e| Error::Other(e.to_string()))?;
    } else {
        tar::Archive::new(flate2::read::GzDecoder::new(bytes)).unpack(crate::own::check(&to)?)?;
    }
    let server = find(&to).ok_or_else(|| Error::Other("the runtime has no llama-server".into()))?;
    #[cfg(unix)]
    let _ = crate::own::make_runnable(&server);
    Ok(server)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn zipped() -> Vec<u8> {
        let mut out = std::io::Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut out);
            z.start_file(format!("build/bin/{}", binary()), zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(b"server").unwrap();
            z.finish().unwrap();
        }
        out.into_inner()
    }

    fn local() -> PathBuf {
        let d = std::env::temp_dir().join(format!("frds-runtime-{}-{}", std::process::id(), rand_suffix()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn rand_suffix() -> u128 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    }

    #[test]
    fn every_platform_has_a_pinned_build() {
        let p = pinned();
        for (os, arch) in [("windows", "x86_64"), ("windows", "aarch64"), ("linux", "x86_64"), ("linux", "aarch64"), ("macos", "aarch64"), ("macos", "x86_64")] {
            let a = p.asset.iter().find(|a| a.os == os && a.arch == arch).unwrap_or_else(|| panic!("{os} {arch}"));
            assert!(a.url.contains(&p.release) && a.sha256.len() == 64 && a.size > 1_000_000, "{a:?}");
        }
    }

    #[test]
    fn a_wrong_checksum_is_refused_and_nothing_is_kept() {
        let l = local();
        let bytes = zipped();
        let a = Asset { os: "x".into(), arch: "x".into(), url: "https://example.invalid/a.zip".into(), sha256: "0".repeat(64), size: bytes.len() as u64 };
        assert!(install(&l, &a, &bytes).unwrap_err().to_string().contains("checksum"));
        assert!(installed(&l).is_none());
        let _ = std::fs::remove_dir_all(&l);
    }

    #[test]
    fn unpacks_and_finds_the_server_then_removes_it() {
        let l = local();
        let bytes = zipped();
        let a = Asset { os: "x".into(), arch: "x".into(), url: "https://example.invalid/a.zip".into(), sha256: sha256_hex(&bytes), size: bytes.len() as u64 };
        let server = install(&l, &a, &bytes).unwrap();
        assert_eq!(installed(&l), Some(server));
        remove(&l);
        assert!(installed(&l).is_none());
        let _ = std::fs::remove_dir_all(&l);
    }

    #[test]
    fn downloads_through_http_and_checks() {
        let l = local();
        let bytes = zipped();
        // The fake server sends text bodies; a zip's bytes as Latin-1 would not survive, so serve a body that is checked and refused.
        let (port, _) = crate::model::tests::fake(vec![(200, "not the runtime".into())]);
        let a = Asset { os: "x".into(), arch: "x".into(), url: format!("http://127.0.0.1:{port}/a.zip"), sha256: sha256_hex(&bytes), size: 100 };
        let seen = std::sync::Mutex::new(0);
        let e = fetch_asset(&l, &a, |n, _| *seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = n).unwrap_err().to_string();
        assert!(e.contains("checksum"), "{e}");
        assert_eq!(*seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner), "not the runtime".len() as u64);
        let _ = std::fs::remove_dir_all(&l);
    }
}
