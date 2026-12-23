//! llama.cpp's server for this platform, fetched only when the user asks for
//! a model on this computer (frds Pro's Literature, stage 2): the release
//! pinned in `runtime.toml`, checked against its published SHA-256 before it
//! is unpacked, kept under the app's local data, removable.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{Error, Result};

/// Another file of a build, unpacked beside it (CUDA's runtime libraries).
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Part {
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Asset {
    pub os: String,
    pub arch: String,
    pub url: String,
    pub sha256: String,
    pub size: u64,
    /// `cuda`: built for NVIDIA's GPUs, used where NVIDIA's driver is installed.
    #[serde(default)]
    pub gpu: Option<String>,
    #[serde(default)]
    pub parts: Vec<Part>,
}

impl Asset {
    /// What is downloaded for it, in all.
    pub fn bytes(&self) -> u64 {
        self.size + self.parts.iter().map(|p| p.size).sum::<u64>()
    }
}

#[derive(Deserialize)]
struct Pinned {
    release: String,
    asset: Vec<Asset>,
}

fn pinned() -> Pinned {
    toml::from_str(include_str!("../runtime.toml")).expect("runtime.toml")
}

/// NVIDIA's driver is installed: its CUDA library is there.
pub fn nvidia() -> bool {
    if cfg!(windows) {
        let root = std::env::var_os("SystemRoot").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        root.join("System32").join("nvcuda.dll").exists()
    } else if cfg!(target_os = "linux") {
        Path::new("/proc/driver/nvidia/version").exists()
    } else {
        false
    }
}

/// The build for a platform: with NVIDIA's driver, the CUDA build where there is one (on an
/// RTX 3080 it read a paper three times as fast as the Vulkan build and wrote 40% faster);
/// otherwise the one for any GPU.
fn pick(assets: Vec<Asset>, os: &str, arch: &str, nvidia: bool) -> Option<Asset> {
    let (cuda, any): (Vec<Asset>, Vec<Asset>) = assets.into_iter().filter(|a| a.os == os && a.arch == arch).partition(|a| a.gpu.as_deref() == Some("cuda"));
    cuda.into_iter().find(|_| nvidia).or_else(|| any.into_iter().next())
}

/// The build for this computer, if there is one.
pub fn asset() -> Option<Asset> {
    pick(pinned().asset, std::env::consts::OS, std::env::consts::ARCH, nvidia())
}

fn binary() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

fn dir_for(local: &Path, gpu: Option<&str>) -> PathBuf {
    let release = pinned().release;
    local.join("llama").join(match gpu {
        Some(g) => format!("{release}-{g}"),
        None => release,
    })
}

/// Where the build for this computer is kept.
pub fn dir(local: &Path) -> PathBuf {
    dir_for(local, asset().and_then(|a| a.gpu).as_deref())
}

fn find(dir: &Path) -> Option<PathBuf> {
    walkdir::WalkDir::new(dir).into_iter().flatten().find(|e| e.file_name() == binary()).map(|e| e.into_path())
}

/// The server of the build for this computer, if it has been fetched.
pub fn ready(local: &Path) -> Option<PathBuf> {
    find(&dir(local))
}

/// A server to run: the build for this computer, or the one for any GPU fetched before it.
pub fn installed(local: &Path) -> Option<PathBuf> {
    ready(local).or_else(|| find(&dir_for(local, None)))
}

pub fn remove(local: &Path) -> Result<()> {
    let dir = local.join("llama");
    if dir.exists() {
        crate::own::remove_dir_all(dir)?;
    }
    Ok(())
}

/// Fetch the build for this computer, check it and unpack it; `progress(read, total)` hears how
/// far the download is.
pub fn fetch(local: &Path, progress: impl Fn(u64, u64)) -> Result<PathBuf> {
    let a = asset().ok_or_else(|| Error::Other(format!("there is no llama.cpp build for {} {}", std::env::consts::OS, std::env::consts::ARCH)))?;
    fetch_asset(local, &a, progress)
}

fn fetch_asset(local: &Path, a: &Asset, progress: impl Fn(u64, u64)) -> Result<PathBuf> {
    let total = a.bytes();
    let got = local.join("llama").join("download");
    let mut files = Vec::new();
    let mut before = 0;
    for p in std::iter::once(Part { url: a.url.clone(), sha256: a.sha256.clone(), size: a.size }).chain(a.parts.iter().cloned()) {
        let name = p.url.rsplit('/').next().unwrap_or("llama").to_string();
        let to = got.join(&name);
        crate::fetch::download(&p.url, p.size, &p.sha256, &to, |d, _| progress(before + d, total)).map_err(|e| Error::Other(format!("llama.cpp: {e}")))?;
        before += p.size;
        files.push(to);
    }
    let server = install(&dir_for(local, a.gpu.as_deref()), &files);
    let _ = crate::own::remove_dir_all(&got);
    server
}

/// Unpack what was downloaded and checked into `to`, replacing any earlier copy.
fn install(to: &Path, files: &[PathBuf]) -> Result<PathBuf> {
    let _ = crate::own::remove_dir_all(to);
    crate::own::create_dir_all(to)?;
    for f in files {
        let file = std::fs::File::open(f)?;
        if f.extension().is_some_and(|e| e == "zip") {
            let mut z = zip::ZipArchive::new(std::io::BufReader::new(file)).map_err(|e| Error::Other(e.to_string()))?;
            z.extract(crate::own::check(to)?).map_err(|e| Error::Other(e.to_string()))?;
        } else {
            tar::Archive::new(flate2::read::GzDecoder::new(std::io::BufReader::new(file))).unpack(crate::own::check(to)?)?;
        }
    }
    let server = find(to).ok_or_else(|| Error::Other("the runtime has no llama-server".into()))?;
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

    fn an_asset(url: String, sha256: String, size: u64) -> Asset {
        Asset { os: "x".into(), arch: "x".into(), url, sha256, size, gpu: None, parts: vec![] }
    }

    #[test]
    fn every_platform_has_a_pinned_build() {
        let p = pinned();
        for (os, arch) in [("windows", "x86_64"), ("windows", "aarch64"), ("linux", "x86_64"), ("linux", "aarch64"), ("macos", "aarch64"), ("macos", "x86_64")] {
            let a = pick(p.asset.clone(), os, arch, false).unwrap_or_else(|| panic!("{os} {arch}"));
            assert!(a.gpu.is_none() && a.url.contains(&p.release) && a.sha256.len() == 64 && a.size > 1_000_000, "{a:?}");
        }
    }

    #[test]
    fn nvidia_s_driver_gets_the_cuda_build_with_its_libraries_where_there_is_one() {
        let p = pinned();
        for (os, arch) in [("windows", "x86_64"), ("linux", "x86_64")] {
            let a = pick(p.asset.clone(), os, arch, true).unwrap();
            assert_eq!(a.gpu.as_deref(), Some("cuda"), "{os}");
            assert!(a.url.contains(&p.release) && a.url.contains("cuda") && a.parts.len() == 1 && a.parts.iter().all(|x| x.url.contains("cudart") && x.sha256.len() == 64), "{a:?}");
        }
        assert!(pick(p.asset.clone(), "windows", "aarch64", true).unwrap().gpu.is_none(), "none for Windows on Arm: the build for any GPU");
        assert!(pick(p.asset, "macos", "aarch64", true).unwrap().gpu.is_none());
    }

    #[test]
    fn unpacks_and_finds_the_server_then_removes_it() {
        let l = local();
        let f = l.join("a.zip");
        std::fs::write(&f, zipped()).unwrap();
        let server = install(&dir_for(&l, None), &[f]).unwrap();
        assert_eq!(installed(&l), Some(server));
        remove(&l).unwrap();
        assert!(installed(&l).is_none());
        let _ = std::fs::remove_dir_all(&l);
    }

    #[test]
    fn a_build_fetched_before_for_any_gpu_runs_until_the_cuda_build_is_here() {
        let l = local();
        let f = l.join("a.zip");
        std::fs::write(&f, zipped()).unwrap();
        let any = install(&dir_for(&l, None), std::slice::from_ref(&f)).unwrap();
        assert_eq!(installed(&l), Some(any.clone()));
        if asset().and_then(|a| a.gpu).is_some() {
            assert!(ready(&l).is_none(), "the CUDA build is still to be fetched");
            let cuda = install(&dir_for(&l, Some("cuda")), &[f]).unwrap();
            assert_eq!(installed(&l), Some(cuda));
        }
        let _ = std::fs::remove_dir_all(&l);
    }

    #[test]
    fn downloads_through_http_checks_and_keeps_nothing_wrong() {
        let l = local();
        let bytes = zipped();
        // The fake server sends text bodies; a zip's bytes as Latin-1 would not survive, so serve a body that is checked and refused.
        let body = "not the runtime";
        let (port, _) = crate::model::tests::fake(vec![(200, body.into())]);
        let a = an_asset(format!("http://127.0.0.1:{port}/a.zip"), sha256_hex(&bytes), body.len() as u64);
        let seen = std::sync::Mutex::new(0);
        let e = fetch_asset(&l, &a, |n, _| *seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = n).unwrap_err().to_string();
        assert!(e.contains("checksum"), "{e}");
        assert_eq!(*seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner), body.len() as u64);
        assert!(installed(&l).is_none());
        let _ = std::fs::remove_dir_all(&l);
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        ring::digest::digest(&ring::digest::SHA256, bytes).as_ref().iter().map(|b| format!("{b:02x}")).collect()
    }
}
