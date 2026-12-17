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
        // What came of this piece is kept even when it stops partway: it is already in the file and the hash,
        // so the next try asks for the rest rather than the piece again.
        let mut got = 0u64;
        let tried = (|| -> std::result::Result<(), String> {
            let mut res = agent.get(url).header("Range", &format!("bytes={done}-{}", end - 1)).call().map_err(|e| e.to_string())?;
            // A server that sends the whole file for a range: what is already here is skipped.
            let mut skip = if res.status() == 200 { done } else { 0 };
            let mut reader = res.body_mut().with_config().limit(size + 1).reader();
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
            Ok(())
        })();
        done += got;
        // A try that brought something is progress, even if it then stopped.
        if got > 0 {
            tries = 0;
        } else {
            tries += 1;
            if tries >= PIECE_TRIES {
                out.flush()?;
                let why = tried.err().unwrap_or_else(|| "the server sent nothing".into());
                return Err(Error::Other(format!("it could not be downloaded ({why}); downloading it again goes on from where it stopped")));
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;
    use std::sync::{Arc, Mutex};

    /// A stand-in for where a file is published, on this computer: answers each range asked for,
    /// but the first time sends only part of it and drops the connection. Records the ranges.
    fn cut_once(data: Vec<u8>) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        std::thread::spawn(move || {
            for (n, stream) in listener.incoming().enumerate() {
                let Ok(mut s) = stream else { break };
                // The whole request is read before answering, so closing early drops nothing sent.
                let mut r = std::io::BufReader::new(s.try_clone().unwrap());
                let mut range = String::new();
                loop {
                    let mut h = String::new();
                    if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = h.to_ascii_lowercase().strip_prefix("range:") {
                        range = v.trim().to_string();
                    }
                }
                log.lock().unwrap().push(range.clone());
                let (from, to) = range.trim_start_matches("bytes=").split_once('-').unwrap();
                let (from, to): (usize, usize) = (from.parse().unwrap(), to.parse().unwrap());
                let body = &data[from..=to];
                let _ = write!(s, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {from}-{to}/{}\r\nConnection: close\r\n\r\n", body.len(), data.len());
                let sent = if n == 0 { &body[..body.len() / 3] } else { body };
                let _ = s.write_all(sent);
                let _ = s.flush();
            }
        });
        (url, seen)
    }

    #[test]
    fn a_piece_cut_short_goes_on_from_where_it_stopped() {
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let sum: String = ring::digest::digest(&ring::digest::SHA256, &data).as_ref().iter().map(|b| format!("{b:02x}")).collect();
        let (url, seen) = cut_once(data.clone());
        let dir = tempfile::tempdir().unwrap();
        let to = dir.path().join("model.gguf");
        download(&url, data.len() as u64, &sum, &to, |_, _| {}).unwrap();
        assert_eq!(std::fs::read(&to).unwrap(), data, "each byte once, in order");
        let ranges = seen.lock().unwrap().clone();
        assert_eq!(ranges.len(), 2, "{ranges:?}");
        assert_eq!(ranges[0], format!("bytes=0-{}", data.len() - 1));
        let from: usize = ranges[1].trim_start_matches("bytes=").split('-').next().unwrap().parse().unwrap();
        assert!(from > 0 && ranges[1].ends_with(&format!("-{}", data.len() - 1)), "the rest asked for, not the piece again: {ranges:?}");
    }
}
