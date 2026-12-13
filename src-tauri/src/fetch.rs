//! A large file downloaded from where it is published, checked against its SHA-256: a model or
//! llama.cpp's build. It comes a piece at a time, each piece in a request of its own that must end
//! in `PIECE_WAIT` (at least about 50 KB a second), so a connection that stalls is noticed and the
//! piece asked again, rather than the download waiting for hours; a download cut short goes on
//! from where it stopped, the next time.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

const PIECE: u64 = 32 << 20;
const PIECE_WAIT: std::time::Duration = std::time::Duration::from_secs(600);
const PIECE_TRIES: usize = 4;

/// Download `url` to `to` (in frds's own folders), `size` bytes with the SHA-256 `sha256`;
/// `progress(read, size)` hears how far it is. A file already at `to` and whole is kept.
pub fn download(url: &str, size: u64, sha256: &str, to: &Path, progress: impl Fn(u64, u64)) -> Result<()> {
    if std::fs::metadata(to).is_ok_and(|x| x.len() == size) {
        return Ok(());
    }
    if let Some(dir) = to.parent() {
        crate::own::create_dir_all(dir)?;
    }
    let part = PathBuf::from(format!("{}.part", to.display()));
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0; 1 << 20];
    // What an earlier download got: kept, and counted in the checksum.
    let mut done = std::fs::metadata(&part).map(|x| x.len()).unwrap_or(0);
    if done > size {
        crate::own::remove_file(&part)?;
        done = 0;
    }
    if done > 0 {
        let mut f = std::fs::File::open(&part)?;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
    }
    let mut out = crate::own::append(&part)?;
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(PIECE_WAIT)).build().into();
    let mut tries = 0;
    while done < size {
        let end = (done + PIECE).min(size);
        let got = (|| -> std::result::Result<u64, String> {
            let mut res = agent.get(url).header("Range", &format!("bytes={done}-{}", end - 1)).call().map_err(|e| e.to_string())?;
            // A server that sends the whole file for a range: what is already here is skipped.
            let mut skip = if res.status() == 200 { done } else { 0 };
            let mut reader = res.body_mut().with_config().limit(size + 1).reader();
            let mut got = 0u64;
            while done + got < end {
                let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                let s = skip.min(n as u64) as usize;
                skip -= s as u64;
                let b = &buf[s..n];
                let b = &b[..b.len().min((end - done - got) as usize)];
                out.write_all(b).map_err(|e| e.to_string())?;
                hash.update(b);
                got += b.len() as u64;
                progress(done + got, size);
            }
            Ok(got)
        })();
        match got {
            Ok(n) if n > 0 => {
                done += n;
                tries = 0;
            }
            other => {
                tries += 1;
                if tries >= PIECE_TRIES {
                    out.flush()?;
                    let why = other.err().unwrap_or_else(|| "the server sent nothing".into());
                    return Err(Error::Other(format!("it could not be downloaded ({why}); downloading it again goes on from where it stopped")));
                }
            }
        }
    }
    out.flush()?;
    drop(out);
    let sum: String = hash.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect();
    if done != size || sum != sha256.to_lowercase() {
        let _ = crate::own::remove_file(&part);
        return Err(Error::Other("the download did not match its published checksum, so it was not used".into()));
    }
    crate::own::rename(&part, to)?;
    Ok(())
}
